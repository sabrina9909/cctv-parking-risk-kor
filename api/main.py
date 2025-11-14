from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path 

app = FastAPI(title="CCTV parking risk API")
@app.get("/health")
def health():
    return {"status": "ok"}



MODEL_PATH = Path("models/risk_model.pkl")

model = joblib.load(MODEL_PATH)
FEATURES = ["lat", "lon", "hour", "is_rush", "is_weekend", "is_busy_gu"]
BUSY_GU = ["강남구", "서초구", "송파구", "영등포구", "마포구"]
RUSH_HOURS = [8, 9, 17, 18]

class CCTVPoint(BaseModel):
    gu: str
    lat: float
    lon: float
    hour: int = 9
    is_weekend: int=0

def build_features(point: CCTVPoint) -> pd.DataFrame:
    is_rush = 1 if point.hour in RUSH_HOURS else 0
    is_busy_gu = 1 if point.gu in BUSY_GU else 0
    row = {
        "lat": point.lat,
        "lon": point.lon, 
        "hour": point.hour,
        "is_rush": is_rush,
        "is_weekend": point.is_weekend,
        "is_busy_gu": is_busy_gu
    }
    return pd.DataFrame([row], columns=FEATURES)

from fastapi import HTTPException
import traceback

@app.post("/predict")
def predict(point: CCTVPoint):
    try:
        X = build_features(point)
        
        print("[/predict] features:", X.to_dict(orient="records")[0])

        
        missing = [c for c in FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        if X.isnull().any().any():
            raise ValueError(f"Found NaN in features: {X.isnull().sum().to_dict()}")

        proba = model.predict_proba(X)[0, 1]
        label = int(proba >= 0.5)
        return {"risk_score": float(proba), "risk_label": label}

    except Exception as e:
        
        print("ERROR during /predict:", e)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
