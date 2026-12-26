
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets" / "processed"
OUTPUT_DIR = BASE_DIR / "models"

print("Loading original 13-feature datasets...")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

# Restore the same feature order used by the existing model.
feature_columns = joblib.load(BASE_DIR / "api" / "feature_columns.pkl")
X_train = X_train[feature_columns]
X_test = X_test[feature_columns]

print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print("Features:", len(feature_columns))

# Smaller model designed to reduce memory usage.
model = RandomForestRegressor(
    n_estimators=30,
    max_depth=18,
    min_samples_leaf=2,
    max_features=0.8,
    random_state=42,
    n_jobs=1
)

print("Training smaller Random Forest...")
model.fit(X_train, y_train)

print("Evaluating model...")
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\nSMALL MODEL RESULTS")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.5f}")
print(f"R2 percentage: {r2 * 100:.2f}%")

output_path = OUTPUT_DIR / "small_weather_model.pkl"
joblib.dump(model, output_path, compress=3)

print("\nSaved:", output_path)
print("Model size (MB):", round(output_path.stat().st_size / (1024 * 1024), 2))
print("\nOriginal model was not modified.")
