import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "bid.06.txt")
PROCESSED_PATH = os.path.join(BASE_DIR, "feature_engineered.csv")

CTR_MODEL_PATH = os.path.join(BASE_DIR, "models", "ctr_model.pkl")
CVR_MODEL_PATH = os.path.join(BASE_DIR, "models", "cvr_model.pkl")

TOTAL_BUDGET = 100000
N_VALUE = 1

CLICK_COL = "click"
CONVERSION_COL = "conversion"




