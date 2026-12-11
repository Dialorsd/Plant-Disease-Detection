from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "plantvillage dataset" / "color"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.keras"
CLASSES_PATH = MODEL_DIR / "classes.json"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VAL_SPLIT = 0.2
EPOCHS_HEAD = 5
EPOCHS_FINE = 5
LR_HEAD = 1e-3
LR_FINE = 1e-5
