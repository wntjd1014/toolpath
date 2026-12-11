"""Serve the machining preview and predict run time for uploaded NC files."""

import argparse
import csv
import json
import math
import os
import pickle
import re
import sys
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import unquote

import numpy as np


HOST = "127.0.0.1"
PORT = 8002
WORK_ROOT = Path(os.environ.get(
    "TOOLPATH_WORK_ROOT", Path(__file__).resolve().parents[2]
)).expanduser().resolve()
HTML_PATH = Path(__file__).with_name("machining-time-preview.html")
MODEL_PATH = (WORK_ROOT / "analysis/model2/models/linear_residual_262/run_4"
              / "linear_residual_extra_trees_with_process.pkl")
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
UPLOAD_LOCK = Lock()
INVALID_PATH_CHARS = re.compile(r'[\x00-\x1f:*?"<>|]')
WINDOWS_DEVICE_NAME = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])", re.I)

for directory in ("code", "code/01_nc", "code/03_build", "code/05_model/model2"):
    sys.path.insert(0, str(WORK_ROOT / directory))

from build_program_features import build_program_features
from common.model2_training import TIME_FEATURE, aggregate_feed_time, cached_feed_time_minutes
from common.nc_block_rows import to_float
from nc_parse_structured import parse_folder
from train_model1 import UNKNOWN_PROCESS, normalize_process_name
from train_model2_linear_residual import predict_model
from actual_runtime import ACTUAL_FILES, actual_paths, build_actual_target


def nc_path(encoded_path):
    """Validate an encoded relative path and preserve its process folders."""
    parts = unquote(encoded_path, errors="strict").replace("\\", "/").split("/")
    if any(
        not part or part.endswith((".", " ")) or INVALID_PATH_CHARS.search(part)
        or WINDOWS_DEVICE_NAME.fullmatch(part.partition(".")[0].rstrip(" "))
        for part in parts
    ):
        raise ValueError("유효한 공정 상대 경로를 입력해 주세요.")
    path = Path(*parts)
    if path.suffix.casefold() != ".h":
        raise ValueError(".H 파일만 지원합니다.")
    return path


def save_upload(stream, length, destination):
    """Copy exactly one declared file body to disk in bounded chunks."""
    with destination.open("wb") as file:
        while length:
            chunk = stream.read(min(length, 1024 * 1024))
            if not chunk:
                raise ValueError("파일 전송이 중간에 끊겼습니다.")
            file.write(chunk)
            length -= len(chunk)


def preprocess_upload(stream, length, path):
    """Save one upload temporarily, then compute the existing Model 2 inputs."""
    with TemporaryDirectory(prefix="machining-preview-") as temporary:
        root = Path(temporary)
        source_root, parsed_root = root / "input", root / "parsed"
        source = source_root / path
        source.parent.mkdir(parents=True)
        save_upload(stream, length, source)

        if parse_folder(source_root, parsed_root):
            raise ValueError("NC 파일을 파싱하지 못했습니다.")

        basic_csv = root / "features.csv"
        engineered_csv = root / "engineered.csv"
        build_program_features(parsed_root, basic_csv, engineered_output=engineered_csv)
        with basic_csv.open(encoding="utf-8-sig", newline="") as file:
            basic = next(csv.DictReader(file))
        if int(basic["motion_block_count"]) == 0:
            raise ValueError("NC 파일에서 해석 가능한 이동 블록을 찾지 못했습니다.")

        with engineered_csv.open(encoding="utf-8-sig", newline="") as file:
            engineered = next(csv.DictReader(file))
        blocks = parsed_root / path.parent / path.stem / f"{path.name}_nc_blocks.csv"
        feed_time = aggregate_feed_time(blocks)
        feed_time[TIME_FEATURE] = cached_feed_time_minutes(feed_time)
        return {"status": "preprocessed", "relative_path": path.as_posix(),
                "basic_features": basic, "engineered_features": engineered, "feed_time": feed_time}


@lru_cache(maxsize=1)
def load_model():
    """Load the fixed local Model 2 artifact once per server process."""
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


def encode_process(fields, feature_names):
    """Encode the upload's process with the training normalization and categories."""
    columns = {
        name: name.removeprefix("process_folder=")
        for name in feature_names if name.startswith("process_folder=")
    }
    process = normalize_process_name(fields.get("process_folder"))
    if process not in columns.values():
        process = UNKNOWN_PROCESS
    return {name: "1" if label == process else "0" for name, label in columns.items()}


def model_kfold_wape(model):
    """Read the general K-fold WAPE for the loaded model's process mode."""
    mode = "with_process" if any(name.startswith("process_folder=") for name in model["features"]) else "without_process"
    try:
        with MODEL_PATH.with_name("metrics.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = [row for row in csv.DictReader(source)
                    if row.get("process_mode") == mode and row.get("validation") == "kfold"
                    and row.get("model") == "linear_residual_extra_trees"
                    and row.get("rows") == str(model["rows"])
                    and row.get("features") == str(len(model["features"]))]
        return to_float(rows[0].get("wape_percent")) if len(rows) == 1 else None
    except (OSError, UnicodeError, csv.Error):
        return None


def predict_upload(stream, length, path):
    """Build Model 2 inputs in training order and return predicted seconds."""
    model = load_model()
    result = preprocess_upload(stream, length, path)
    feed = result["feed_time"][TIME_FEATURE]
    fields = {**result["basic_features"], **result["engineered_features"], TIME_FEATURE: str(feed)}
    fields.update(encode_process(fields, model["features"]))
    matrix = [[to_float(fields[name]) for name in model["features"]]]
    rapid = to_float(fields["rapid_distance"])
    if rapid is None or rapid < 0:
        raise ValueError("급속 이동거리를 계산할 수 없습니다.")
    _, _, _, minutes = predict_model(model, matrix, np.array([feed]), np.array([rapid]))
    seconds = float(minutes[0]) * 60
    if not math.isfinite(seconds):
        raise ValueError("유효한 예측 시간을 계산하지 못했습니다.")
    return {**result, "status": "predicted", "predicted_seconds": seconds}


class PreviewHandler(BaseHTTPRequestHandler):
    """Serve the preview and predict one upload per request."""

    def do_GET(self):
        """Serve the preview page or report the model used for prediction."""
        route = self.path.partition("?")[0]
        if route == "/api/model":
            try:
                model = load_model()
                info = {
                    "model_name": "Model 2",
                    "version": MODEL_PATH.parent.name,
                    "algorithm": "선형 보정 + ExtraTrees",
                    "include_process": any(name.startswith("process_folder=") for name in model["features"]),
                    "target": model["target_column"],
                    "training_rows": model["rows"],
                    "kfold_wape_percent": model_kfold_wape(model),
                }
            except Exception as exc:
                self.log_error("Model metadata unavailable: %r", exc)
                self.send_json(503, {"error": "예측 모델을 불러오지 못했습니다."})
                return
            self.send_json(200, info)
            return
        if route != "/":
            self.send_error(404)
            return

        try:
            page = HTML_PATH.read_bytes()
        except OSError:
            self.send_error(500, "Could not read the preview HTML")
            return

        self.send_body(200, "text/html; charset=utf-8", page)

    def do_POST(self):
        """Read an NC file body and return the Model 2 prediction as JSON."""
        route = self.path.partition("?")[0]
        if route == "/api/actual":
            self.receive_actual()
            return
        if route != "/api/predict":
            self.send_error(404)
            return

        if self.headers.get_content_type() != "application/octet-stream":
            self.send_json(415, {"error": "요청 본문에 .H 파일을 바이너리로 보내 주세요."})
            return
        try:
            path = nc_path(self.headers.get("X-NC-Path", ""))
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("비어 있는 파일은 처리할 수 없습니다.")
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
            return
        if length > MAX_UPLOAD_BYTES:
            self.send_json(413, {"error": "파일 크기 제한은 256 MiB입니다."})
            return

        # The existing parser changes module-level source and output paths.
        if not UPLOAD_LOCK.acquire(blocking=False):
            self.send_json(503, {"error": "다른 파일을 처리 중입니다. 완료 후 다시 시도해 주세요."})
            return
        try:
            self.connection.settimeout(30)
            result = predict_upload(self.rfile, length, path)
        except TimeoutError:
            self.send_json(408, {"error": "파일 전송 시간이 초과됐습니다."})
        except ValueError as exc:
            self.send_json(422, {"error": str(exc)})
        except Exception as exc:
            self.log_error("NC prediction failed: %r", exc)
            self.send_json(500, {"error": "NC 전처리 또는 모델 예측 중 오류가 발생했습니다."})
        else:
            self.send_json(200, result)
        finally:
            UPLOAD_LOCK.release()

    def receive_actual(self):
        """Receive the three logs in fixed order and return the reviewed target."""
        if self.headers.get_content_type() != "application/octet-stream":
            self.send_json(415, {"error": "실측 로그 세 파일을 바이너리로 보내 주세요."})
            return
        try:
            work_order = self.headers.get("X-Work-Order", "").strip()
            actual_paths(WORK_ROOT, work_order)
            lengths = [int(value) for value in self.headers.get("X-Actual-Sizes", "").split(",")]
            if len(lengths) != len(ACTUAL_FILES) or any(size <= 0 for size in lengths):
                raise ValueError("비어 있지 않은 필수 CSV 세 파일이 필요합니다.")
            if sum(lengths) != int(self.headers.get("Content-Length", "0")):
                raise ValueError("CSV 파일 크기와 요청 크기가 일치하지 않습니다.")
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
            return
        if any(size > MAX_UPLOAD_BYTES for size in lengths):
            self.send_json(413, {"error": "실측 CSV는 파일당 최대 256 MiB입니다."})
            return
        if not UPLOAD_LOCK.acquire(blocking=False):
            self.send_json(503, {"error": "다른 작업을 처리 중입니다. 완료 후 다시 시도해 주세요."})
            return
        try:
            self.connection.settimeout(30)
            with TemporaryDirectory(prefix="machining-actual-") as temporary:
                root = Path(temporary)
                for name, size in zip(ACTUAL_FILES, lengths):
                    save_upload(self.rfile, size, root / name)
                result = build_actual_target(WORK_ROOT, work_order, root)
        except TimeoutError:
            self.send_json(408, {"error": "파일 전송 시간이 초과됐습니다."})
        except ValueError as exc:
            self.log_error("Actual preprocessing rejected: %s", exc)
            self.send_json(422, {"error": str(exc)})
        except Exception as exc:
            self.log_error("Actual preprocessing failed: %r", exc)
            self.send_json(500, {"error": "실측 로그 전처리에 실패했습니다. 서버 로그를 확인해 주세요."})
        else:
            self.send_json(200, result)
        finally:
            UPLOAD_LOCK.release()

    def send_json(self, status, payload):
        """Send a UTF-8 JSON response to the caller."""
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_body(status, "application/json; charset=utf-8", body)

    def send_body(self, status, content_type, body):
        """Send a response with its content type and byte length."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    """Start the preview server on this computer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT, help="Loopback HTTP port (default: %(default)s)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not HTML_PATH.is_file():
        raise SystemExit(f"HTML 파일을 찾을 수 없습니다: {HTML_PATH}")

    with ThreadingHTTPServer((HOST, args.port), PreviewHandler) as server:
        print(f"http://{HOST}:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
