from pathlib import Path
import pandas as pd
IN_PATH =Path("data/processed/cctv_clean.csv")
OUT_PATH = Path("data/processed/cctv_features.csv")

BUSY_GU = ["강남구", "서초구", "송파구", "영등포구", "마포구"]
RUSH_HOURS= [8, 9, 17, 18]

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    # default hour =9am
    df["hour"] = 9
    df["is_rush"] = df["hour"].isin(RUSH_HOURS).astype(int)
    # default weekend - 0
    df["is_weekend"]= 0
    return df

def add_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    df["is_busy_gu"] = df["gu"].isin(BUSY_GU).astype(int)
    return df

def create_target(df:pd.DataFrame) -> pd.DataFrame:
    df["risk_label"] = 0
    df.loc[(df["is_busy_gu"] == 1 ) & (df["is_rush"] ==1), "risk_label"] = 1
    return df

def main():
    df = pd.read_csv(IN_PATH)
    df = add_time_features(df)
    df = add_geo_features(df)
    df = create_target(df)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"saved features to {OUT_PATH}")


if __name__ == "__main__":
    main()


