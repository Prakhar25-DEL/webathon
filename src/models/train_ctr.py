import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier


DATA_PATH = "final_dataset.csv"
MODEL_SAVE_PATH = Path("src/models/ctr_model_xgb.pkl")
MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)


print("Loading dataset...")
df = pd.read_csv(DATA_PATH, low_memory=False)

print("Original dataset shape:", df.shape)


df_numeric = df.select_dtypes(include=["int64", "float64"]).copy()

print("After numeric filter:", df_numeric.shape)


y = df_numeric["click"]

# Features
X = df_numeric.drop(["click", "conversion"], axis=1, errors="ignore")


X = X.dropna(axis=1, how="all")


imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

feature_columns = X.columns.tolist()
X = pd.DataFrame(X_imputed, columns=feature_columns)

print("Final feature count:", len(feature_columns))


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training CTR XGBoost model...")

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))


bundle = {
    "model": model,
    "imputer": imputer,
    "features": feature_columns
}

joblib.dump(bundle, MODEL_SAVE_PATH)

print(f"Model saved to {MODEL_SAVE_PATH}")
print("DONE ✅")
