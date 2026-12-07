"""Shared numeric and Q-parameter parsing for NC readers."""

import re


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
TOKEN_RE = re.compile(r"(?<![A-Z])([A-Z]+)(" + NUMBER + r")", re.I)
F_MAX_RE = re.compile(r"\bF\s*MAX\b", re.I)
F_Q_RE = re.compile(r"\bF\s*Q(\d+)\b", re.I)
AXIS_Q_RE = re.compile(r"\b([XYZAC])\s*([+-]?)\s*Q(\d+)\b", re.I)
Q_ASSIGN_RE = re.compile(r"^(?:FN\s+(\d+)\s*:\s*)?Q(\d+)\s*=\s*(.+)$", re.I)
Q_VALUE_RE = re.compile(r"([+-]?)\s*Q(\d+)", re.I)
NUMBER_RE = re.compile(NUMBER)


def parse_tokens(text):
    """Extract numeric NC tokens such as X, Y, Z, F and S."""
    if re.match(r"^(?:BEGIN\s+PGM|END\s+PGM|CALL\s+PGM)\b", text, re.I):
        return {}
    values = {}
    for key, value in TOKEN_RE.findall(text):
        values.setdefault(key.upper(), []).append(float(value))
    return values


def update_q_parameters(text, parameters):
    """Set local Q variables from literal or directly referenced values."""
    match = Q_ASSIGN_RE.match(text)
    if not match:
        return False
    operation, key, expression = match.groups()
    key = int(key)
    # shortcut: support direct assignments only; resolve controller-dependent or calculated values when their inputs are available.
    if operation in (None, "0") and NUMBER_RE.fullmatch(expression.strip()):
        parameters[key] = float(expression)
    elif operation in (None, "0") and (reference := Q_VALUE_RE.fullmatch(expression.strip())):
        value = parameters.get(int(reference[2]))
        if value is not None:
            parameters[key] = -value if reference[1] == "-" else value
        else:
            parameters.pop(key, None)
    else:
        parameters.pop(key, None)
    return True


def parse_feed_token(text, tokens):
    """Return a numeric feed, F MAX, or an explicit FQ variable reference."""
    if not re.match(r"^(?:L(?:\s|$)|TOOL\s+CALL\b|F\s*(?:MAX|Q\d+|[-+]?\d))", text, re.I):
        return ""
    if F_MAX_RE.search(text):
        return "F MAX"
    if reference := F_Q_RE.search(text):
        return f"FQ{reference[1]}"
    return tokens.get("F", [""])[-1]


def resolve_feed_token(command, parameters):
    """Resolve the feed at its command line, leaving unavailable values blank."""
    if isinstance(command, str) and command.startswith("FQ"):
        return parameters.get(int(command[2:]), "")
    return command


class FeedState:
    """Keep the modal numeric feed while treating F MAX as block-local."""

    def __init__(self):
        self.numeric_feed = ""
        self.source_line = ""

    def apply(self, command, parameters, line_no):
        """Return effective feed and source line for the current NC block."""
        if command == "F MAX":
            return command, line_no
        if command != "":
            self.numeric_feed = resolve_feed_token(command, parameters)
            self.source_line = line_no
        return self.numeric_feed, self.source_line


def motion_axes(text, tokens):
    """Return the axes explicitly commanded by an L positioning block."""
    if not re.match(r"^L(?:\s|$)", text, re.I):
        return set()
    axes = {axis for axis in "XYZAC" if axis in tokens}
    axes.update(axis.upper() for axis, _, _ in AXIS_Q_RE.findall(text))
    return axes


def update_coordinates(text, tokens, coordinates, parameters):
    """Update literal or Q-referenced axes and return unavailable explicit references."""
    for axis in coordinates:
        if axis in tokens:
            coordinates[axis] = tokens[axis][-1]

    errors = []
    for axis, sign, key in AXIS_Q_RE.findall(text):
        axis = axis.upper()
        if axis not in coordinates:
            continue
        value = parameters.get(int(key))
        if value is None:
            coordinates[axis] = None
            errors.append(f"unresolved_axis_parameter: {axis}{sign}Q{key}")
        else:
            coordinates[axis] = -value if sign == "-" else value
    return errors
