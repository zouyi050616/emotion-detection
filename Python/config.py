from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "Python"
OUTPUTS_DIR = PROJECT_ROOT / "Outputs"

DATASET_DIR = OUTPUTS_DIR / "dataset"
MODEL_DIR = OUTPUTS_DIR / "models"
YUNET_DIR = OUTPUTS_DIR / "yunet"
PREDICTION_DIR = OUTPUTS_DIR / "predictions"
CAPTURE_DIR = OUTPUTS_DIR / "captured_images"
REALTIME_CAPTURE_DIR = OUTPUTS_DIR / "realtime_captures"
REPORT_DIR = OUTPUTS_DIR / "training_reports"
TEST_IMAGE_DIR = OUTPUTS_DIR / "test_images"

MODEL_INPUT_SIZE = 224
DEFAULT_STRONG_MODEL_PATH = MODEL_DIR / "convnext_small_val_acc_wsqrt_light.pth"
DEFAULT_MACRO_MODEL_PATH = MODEL_DIR / "convnext_small_rafdb_macro_f1.pth"
LEGACY_TINY_MODEL_PATH = MODEL_DIR / "convnext_tiny_rafdb.pth"
DEFAULT_MODEL_PATH = DEFAULT_STRONG_MODEL_PATH
YUNET_MODEL_PATH = YUNET_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

EMOTION_LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]

FER2013_LABELS = EMOTION_LABELS

RAFDB_LABEL_MAP = {
    1: "surprise",
    2: "fear",
    3: "disgust",
    4: "happy",
    5: "sad",
    6: "angry",
    7: "neutral",
}

EMOTION_CN = {
    "angry": "愤怒",
    "disgust": "厌恶",
    "fear": "恐惧",
    "happy": "高兴",
    "sad": "悲伤",
    "surprise": "惊讶",
    "neutral": "自然",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_output_dirs() -> None:
    for path in [
        OUTPUTS_DIR,
        DATASET_DIR,
        MODEL_DIR,
        YUNET_DIR,
        PREDICTION_DIR,
        CAPTURE_DIR,
        REALTIME_CAPTURE_DIR,
        REPORT_DIR,
        TEST_IMAGE_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
