from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

DATA_PATH = Path("data/processed/cctv_features.csv")
MODEL_PATH = Path("models/risk_model.pkl")

FEATURES = [
    "lat",
    "lon",
    "hour",
    "is_rush",
    "is_weekend",
    "is_busy_gu"
]

def main():
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df["risk_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
