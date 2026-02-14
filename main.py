import pandas as pd
import joblib
import numpy as np
import os

# ================= CONFIG =================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "final_dataset.csv")
CTR_MODEL_PATH = os.path.join(BASE_DIR, "src", "models", "ctr_model_xgb.pkl")
CVR_MODEL_PATH = os.path.join(BASE_DIR, "src", "models", "cvr_model_xgb.pkl")

TOTAL_BUDGET = 6_250_000

# ==========================================


def prepare_features(df, model):

    booster = model.get_booster()
    model_features = booster.feature_names

    # Convert all to numeric safely
    for col in model_features:
        if col not in df.columns:
            df[col] = 0

        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Reorder exactly as model expects
    X = df[model_features]

    return X


def run_simulation():

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH, low_memory=False)

    print("Loading models...")
    ctr_model = joblib.load(CTR_MODEL_PATH)
    cvr_model = joblib.load(CVR_MODEL_PATH)

    if isinstance(ctr_model, dict):
        ctr_model = ctr_model["model"]

    if isinstance(cvr_model, dict):
        cvr_model = cvr_model["model"]

    print("Preparing features...")

    # Ensure payprice numeric
    df["payprice"] = pd.to_numeric(df["payprice"], errors="coerce").fillna(0)

    X_ctr = prepare_features(df.copy(), ctr_model)
    X_cvr = prepare_features(df.copy(), cvr_model)

    print("Predicting probabilities...")

    df["pCTR"] = ctr_model.predict_proba(X_ctr)[:, 1]
    df["pCVR"] = cvr_model.predict_proba(X_cvr)[:, 1]

    # ================= SMART BIDDING =================

    market_avg = df["payprice"].mean()

    df["bid"] = market_avg * (1 + df["pCTR"] * 10 + df["pCVR"] * 25)
    df["bid"] = df["bid"].clip(upper=market_avg * 5)

    print("Running auction simulation...")

    budget = TOTAL_BUDGET
    total_spend = 0
    total_clicks = 0
    total_conversions = 0
    wins = 0

    df = df.sort_values(by=["pCTR", "pCVR"], ascending=False)

    for _, row in df.iterrows():

        if budget <= 0:
            break

        if row["bid"] >= row["payprice"]:

            if budget >= row["payprice"]:

                wins += 1
                budget -= row["payprice"]
                total_spend += row["payprice"]

                total_clicks += row.get("click", 0)
                total_conversions += row.get("conversion", 0)

    print("\n========= RESULTS =========")
    print(f"Wins: {wins}")
    print(f"Spend: {total_spend}")
    print(f"Remaining Budget: {budget}")
    print(f"Clicks: {total_clicks}")
    print(f"Conversions: {total_conversions}")

    if wins > 0:
        print(f"Win Rate: {wins / len(df):.6f}")

    if total_clicks > 0:
        print(f"CTR: {total_clicks / wins:.6f}")

    if total_conversions > 0:
        print(f"CVR: {total_conversions / total_clicks:.6f}")

    print("Simulation DONE ✅")


if __name__ == "__main__":
    run_simulation()
