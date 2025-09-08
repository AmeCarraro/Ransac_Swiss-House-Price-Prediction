from pathlib import Path
import pandas as pd

def project_root() -> Path:
    #(src/ -> root)
    return Path(__file__).resolve().parent.parent

def default_paths():
    root = project_root()
    return {
        "data_raw": root / "data" / "raw",
        "data_processed": root / "data" / "processed",
        "outputs": root / "outputs",
    }

def ensure_dirs():
    paths = default_paths()
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths

def find_csv(data_dir: Path) -> Path | None:
    # Search CSV in data/raw
    cands = sorted(data_dir.glob("*.csv"))
    return cands[0] if cands else None

def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)
