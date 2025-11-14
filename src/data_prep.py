from pathlib import Path
import pandas as pd
RAW_PATH=Path("data/raw/CCTV.csv")
OUT_PATH= Path("data/processed/cctv_clean.csv")
def main():
    df =pd.read_csv(RAW_PATH, encoding="cp949")
    df = df[[
        "자치구",
        "위도",
        "경도",
        "고정형CCTV지번주소",
        "단속지점명",
        "현장구분"
    ]].copy()

    # rename to simpler names
    df = df.rename(columns={
        "자치구": "gu",
        "위도": "lat",
        "경도": "lon",
        "고정형CCTV지번주소": "address",
        "단속지점명": "spot_name",
        "현장구분": "site_type"
    })

    df = df.dropna(subset=["lat", "lon"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index= False, encoding='utf-8')
    print(f"saved cleaned file to {OUT_PATH}")

if __name__=="__main__":
    main()