import os
from pathlib import Path

_WINDOWS_DEVICES = {
    "AUX",
    "CON",
    "CONIN$",
    "CONOUT$",
    "NUL",
    "PRN",
    *(f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "123456789¹²³"),
}


def _validate_relative_path(value: object, field: str, *, single_component: bool = False) -> str:
    """Validate an index path using the same rules on every supported OS."""
    if not isinstance(value, str) or any(char in value for char in ("\\", ":", "\0")):
        raise ValueError(f"Invalid {field}: expected a safe relative path, got {value!r}.")

    parts = value.split("/")
    if (single_component and len(parts) != 1) or any(
        not part or part.endswith((".", " ")) or part.split(".", 1)[0].rstrip().upper() in _WINDOWS_DEVICES
        for part in parts
    ):
        raise ValueError(f"Invalid {field}: expected a safe relative path, got {value!r}.")
    return value


def _join_within_root(root: str, value: object, field: str, *, single_component: bool = False) -> str:
    relative_path = _validate_relative_path(value, field, single_component=single_component)
    path = os.path.join(root, relative_path)
    resolved_root = Path(root).resolve()
    resolved_path = Path(path).resolve()
    if resolved_path == resolved_root or not resolved_path.is_relative_to(resolved_root):
        raise ValueError(f"Invalid {field}: {value!r} resolves outside the dataset directory.")
    return path
