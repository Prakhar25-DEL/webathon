import joblib
import numpy as np
from src.config import CTR_MODEL_PATH, CVR_MODEL_PATH


class Bid:

    def __init__(self, total_budget, N, scaling=100):

        self.total_budget = total_budget
        self.remaining_budget = total_budget
        self.N = N
        self.scaling = scaling

        # Load models ONCE (important for 5ms constraint)
        self.ctr_model = joblib.load(CTR_MODEL_PATH)
        self.cvr_model = joblib.load(CVR_MODEL_PATH)


    def get_bid(self, features, progress_ratio=0.0):

        if self.remaining_budget <= 0:
            return 0.0

        features = np.array(features).reshape(1, -1)

        pCTR = self.ctr_model.predict_proba(features)[0][1]
        pCVR = self.cvr_model.predict_proba(features)[0][1]

        ev = (pCTR * 1.0) + (self.N * pCVR * 1.5)


        # 🔥 Adaptive scaling based on budget usage
        budget_ratio = self.remaining_budget / self.total_budget

        if budget_ratio > 0.7:
            dynamic_scaling = 120
        elif budget_ratio > 0.4:
            dynamic_scaling = 100
        else:
            dynamic_scaling = 70  # Conservative mode

        bid_price = ev * dynamic_scaling

        return bid_price



    def update_budget(self, cost):
        self.remaining_budget -= cost