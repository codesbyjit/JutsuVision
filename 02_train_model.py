import json
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
from datetime import datetime

DATA_DIR = "jutsu_data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def load_dataset(filepath):
    with open(filepath, "r") as f:
        dataset = json.load(f)

    X, y = [], []
    for sign_idx, sign in enumerate(dataset["labels"]):
        for sample in dataset["data"][sign]:
            X.append(sample)
            y.append(sign_idx)

    return np.array(X), np.array(y), dataset["labels"]


def train_model(dataset_path=None):
    if dataset_path is None:
        files = [
            f
            for f in os.listdir(DATA_DIR)
            if f.startswith("jutsu_dataset_") and f.endswith(".json")
        ]
        if not files:
            print("No dataset found! Run 01_collect_data.py first.")
            return
        dataset_path = os.path.join(DATA_DIR, sorted(files)[-1])

    print(f"Loading dataset: {dataset_path}")
    X, y, labels = load_dataset(dataset_path)
    print(f"Total samples: {len(X)}, Features: {X.shape[1]}")
    print(f"Labels: {labels}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)}, Test: {len(X_test)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nTraining Random Forest classifier...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n{'=' * 50}")
    print(f"MODEL ACCURACY: {accuracy * 100:.2f}%")
    print(f"{'=' * 50}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=labels))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(MODEL_DIR, f"jutsu_model_{timestamp}.pkl")
    scaler_path = os.path.join(MODEL_DIR, f"jutsu_scaler_{timestamp}.pkl")
    labels_path = os.path.join(MODEL_DIR, "labels.json")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    with open(labels_path, "w") as f:
        json.dump(labels, f)

    print(f"\nModel saved: {model_path}")
    print(f"Scaler saved: {scaler_path}")
    print(f"Labels saved: {labels_path}")

    return accuracy * 100


def generate_synthetic_data():
    print("Generating synthetic training data...")
    np.random.seed(42)

    base_landmarks = {
        "Tiger": [0.5, 0.5, 0.0] * 21,
        "Snake": [0.4, 0.6, 0.0] * 21,
        "Ram": [0.6, 0.4, 0.0] * 21,
        "Dragon": [0.5, 0.55, 0.0] * 21,
        "Bird": [0.45, 0.45, 0.0] * 21,
        "Ox": [0.55, 0.5, 0.0] * 21,
        "Horse": [0.5, 0.45, 0.0] * 21,
        "Monkey": [0.4, 0.5, 0.0] * 21,
    }

    data = {
        "labels": ["Tiger", "Snake", "Ram", "Dragon", "Bird", "Ox", "Horse", "Monkey"],
        "data": {sign: [] for sign in base_landmarks},
    }

    samples_per_sign = 200
    for sign, base in base_landmarks.items():
        for _ in range(samples_per_sign):
            noise = np.random.normal(0, 0.05, len(base))
            sample = [b + n for b, n in zip(base, noise)]
            data["data"][sign].append(sample)

    filepath = os.path.join(DATA_DIR, "jutsu_dataset_synthetic.json")
    with open(filepath, "w") as f:
        json.dump(data, f)

    print(f"Synthetic dataset saved: {filepath}")
    print(f"Total samples: {samples_per_sign * 8}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--synthetic":
        generate_synthetic_data()
        train_model(os.path.join(DATA_DIR, "jutsu_dataset_synthetic.json"))
    else:
        train_model()
