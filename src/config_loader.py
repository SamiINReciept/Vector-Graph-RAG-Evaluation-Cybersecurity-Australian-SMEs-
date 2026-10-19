import os
import re
import yaml
from pathlib import Path
from datetime import datetime
from typing import Any, Dict

_ENV_VAR_RE = re.compile(r"\$\{(\w+)\}")


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Populate os.environ from a .env file, without overriding real env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def _substitute_env_vars(value: Any) -> Any:
    """Recursively replace ${VAR_NAME} in strings with os.environ values."""
    if isinstance(value, str):
        def _replace(match: re.Match) -> str:
            var_name = match.group(1)
            if var_name not in os.environ:
                raise KeyError(
                    f"Config references ${{{var_name}}}, but it's not set in the "
                    f"environment or .env"
                )
            return os.environ[var_name]

        return _ENV_VAR_RE.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _substitute_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_env_vars(v) for v in value]
    return value


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    _load_dotenv()
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = _substitute_env_vars(cfg)

    # Add run metadata
    now = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    cfg["run_id"] = f"{cfg.get('experiment_name', 'exp')}_{now}"
    cfg["timestamp_utc"] = now

    # Ensure some paths are Path objects
    data_cfg = cfg.get("data", {})
    if "pdf_dir" in data_cfg:
        data_cfg["pdf_dir"] = str(Path(data_cfg["pdf_dir"]))
    if "corpus_cache" in data_cfg:
        data_cfg["corpus_cache"] = str(Path(data_cfg["corpus_cache"]))

    vector_cfg = cfg.get("vector_store", {})
    if "persist_dir" in vector_cfg:
        vector_cfg["persist_dir"] = str(Path(vector_cfg["persist_dir"]))

    return cfg


if __name__ == "__main__":
    # quick manual test
    c = load_config("config/base.yaml")
    print(c)
