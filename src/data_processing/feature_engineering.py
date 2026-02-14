import pandas as pd
from src.config import PROCESSED_PATH

def feature_engineering(df):

    # Basic numeric features
    numeric_cols = [
        "region",
        "city",
        "adexchange",
        "adslotwidth",
        "adslotheight",
        "adslotfloorprice",
        "bidprice",
        "payprice"
    ]

    df = df[numeric_cols + ["click", "conversion"]]

    df.to_csv(PROCESSED_PATH, index=False)

    print("Feature engineering done.")
    print("Saved at:", PROCESSED_PATH)

    return df




