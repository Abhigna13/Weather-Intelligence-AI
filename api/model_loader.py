
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "small_weather_model.pkl"
FEATURE_PATH = BASE_DIR / "api" / "feature_columns.pkl"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    try:
        model = joblib.load(MODEL_PATH)

        if model is None:
            raise ValueError("Model loaded as None")

        print("Weather AI small model loaded successfully")
        print(f"Model path: {MODEL_PATH}")

        return model

    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}") from e


def load_features():
    if not FEATURE_PATH.exists():
        raise FileNotFoundError(f"Features not found: {FEATURE_PATH}")

    features = joblib.load(FEATURE_PATH)

    if not features:
        raise ValueError("Feature columns are empty")

    print(f"Feature columns loaded: {len(features)}")
    return list(features)


def get_model_status():
    return {
        "model_exists": MODEL_PATH.exists(),
        "features_exists": FEATURE_PATH.exists(),
        "model_path": str(MODEL_PATH),
        "feature_path": str(FEATURE_PATH)
    }
