import joblib
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

DATA_PATH = Path("fraud_dataset.csv")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "fraud_model.pkl"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
FEATURES_PATH = MODEL_DIR / "features.pkl"

NUMERIC_FEATURES = ["Amount_USD", "IP_First_Octet", "User_Txn_Count"]
CATEGORICAL_FEATURES = [
    "Transaction_Type",
    "Location",
    "Device_Type",
    "Time_of_Day",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Is_Fraud"

# NOTE: The following features are intentionally excluded from training as raw inputs.
# Transaction_ID is unique per row and does not contain predictive transaction patterns.
# User_ID and IP_Address are high-cardinality identifiers; using them directly risks
# overfitting. We include derived features instead:
#   - IP_First_Octet: first octet of the IP address
#   - User_Txn_Count: number of transactions for the same user
EXCLUDED_FEATURES = ["Transaction_ID", "User_ID", "IP_Address"]


def build_pipeline(scale_pos_weight: float = 1.0) -> Pipeline:
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="passthrough",
    )

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )
    return pipeline


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_csv(path)
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["IP_First_Octet"] = df["IP_Address"].astype(str).str.split(".").str[0].astype(int)
    user_txn_counts = df["User_ID"].value_counts()
    df["User_Txn_Count"] = df["User_ID"].map(user_txn_counts).astype(int)
    return df


def train() -> None:
    df = load_data(DATA_PATH)
    df = add_derived_features(df)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    if any(col in df.columns for col in EXCLUDED_FEATURES):
        missing = [col for col in EXCLUDED_FEATURES if col not in df.columns]
        if missing:
            raise ValueError(f"Expected excluded features missing from dataset: {missing}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Use class weighting for imbalanced fraud labels.
    # A good initial value is the ratio of negative to positive examples.
    pos_ratio = y_train.sum() / len(y_train)
    neg_ratio = 1.0 - pos_ratio
    scale_pos_weight = neg_ratio / pos_ratio

    pipeline = build_pipeline(scale_pos_weight=scale_pos_weight)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print("Training complete")
    print("Test set shape:", X_test.shape)
    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))
    print("ROC AUC:", f"{roc_auc_score(y_test, y_prob):.4f}")

    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(pipeline.named_steps["preprocessor"].named_transformers_["cat"], LABEL_ENCODER_PATH)
    joblib.dump(FEATURE_COLUMNS, FEATURES_PATH)
    print(f"Saved trained pipeline to {MODEL_PATH}")
    print(f"Saved label encoder to {LABEL_ENCODER_PATH}")
    print(f"Saved feature list to {FEATURES_PATH}")


if __name__ == "__main__":
    train()
