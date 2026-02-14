import os
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "final_dataset.csv")

MODEL_DIR = os.path.join(BASE_DIR, "src", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "cvr_model_xgb.pkl")



def main():

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH, low_memory=False)

    print("Original shape:", df.shape)


    df = df[df["click"] == 1].copy()

    print("After filtering clicks:", df.shape)

    
    df_numeric = df.select_dtypes(include=["int64", "float64"]).copy()

    df_numeric = df_numeric.fillna(0)

    
    y = df_numeric["conversion"]

    
    X = df_numeric.drop(columns=["click", "conversion"], errors="ignore")

    feature_names = X.columns.tolist()

    print("Feature count:", len(feature_names))
    print("Conversion distribution:")
    print(y.value_counts())

   
    negatives = (y == 0).sum()
    positives = (y == 1).sum()

    if positives == 0:
        print("❌ No positive conversions found. Cannot train CVR model.")
        return

    scale_pos_weight = negatives / positives
    print("scale_pos_weight:", scale_pos_weight)

    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training CVR model...")

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))

    
    joblib.dump(
        {
            "model": model,
            "features": feature_names
        },
        MODEL_SAVE_PATH
    )

    print("\nModel saved as:", MODEL_SAVE_PATH)
    print("DONE ✅")


if __name__ == "__main__":
    main()
