from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
IMAGE_SIZE = (180, 180)
BATCH_SIZE = 32
SEED = 42

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
