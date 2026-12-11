# Model 2 가동시간 예측 웹

`code/07_web` 폴더를 GPU 서버의 기존 프로젝트에서 같은 위치에 배치합니다. Python 3.10 환경에서 다음 명령을 실행합니다.

```bash
python3 -B code/07_web/machining_preview_server.py --port 8002
```

스크립트는 배치 위치에서 프로젝트 루트를 찾습니다. 코드와 모델이 다른 프로젝트 루트에 있으면 실행할 때 `TOOLPATH_WORK_ROOT`를 지정합니다. 화면 파일은 스크립트와 같은 폴더에서 읽습니다. 예측에 사용하는 모델은 `analysis/model2/models/linear_residual_262/run_4/linear_residual_extra_trees_with_process.pkl`입니다.

## 사내 웹 접속

관리자가 사내 전용 HTTPS 주소에 인증과 접근 제한을 설정하고, 아래 예를 해당 주소의 기존 웹 서버 설정에 적용합니다. 이 예는 웹 서버와 예측 프로그램이 같은 장비에서 실행되는 경우입니다.

```nginx
location / {
    client_max_body_size 256m;
    proxy_read_timeout 600s;
    proxy_pass http://127.0.0.1:8002;
}
```

사내 주소의 첫 화면과 `/api/predict`가 같은 예측 서버로 전달됩니다. 접속이 허용된 사용자는 발급된 주소를 브라우저에서 엽니다.
