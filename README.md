# Seoul Illegal Parking Risk Intelligence System

Predicts a parking-violation **risk score** for a CCTV location and exposes it via **FastAPI**.

## Project structure
data/raw/ # original CSV (CP949)
data/processed/ # cleaned & features CSVs
models/ # risk_model.pkl
src/ # data_prep, features, training
api/ # FastAPI app
notebooks/ # EDA and map


## How to run
```bash
# 1) prepare data
python src/data_prep.py

# 2) generate features + synthetic label
python src/features.py

# 3) train model
python src/train_model.py

# 4) start API
uvicorn api.main:app --reload
# open http://127.0.0.1:8000/docs


###Example request
{
  "gu": "강남구",
  "lat": 37.5,
  "lon": 127.0,
  "hour": 9,
  "is_weekend": 0
}
###Response
{ "risk_score": 0.13, "risk_label": 0 }
