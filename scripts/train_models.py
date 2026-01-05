"""
Train:
1) Response propensity model (classification): responded_7d
2) Uplift proxy (two-model): treat = is_targeted_segment; estimate uplift = p1 - p0

Writes:
- data/models/propensity_model.pkl
- data/models/uplift_models.pkl
- data/outputs/feature_importance.csv
- data/outputs/scored_sample.csv
"""

import os
import yaml
import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import HistGradientBoostingClassifier

# Try to use LightGBM / XGBoost if available (optional)
LGBM_OK = False
XGB_OK = False
try:
    from lightgbm import LGBMClassifier
    LGBM_OK = True
except Exception:
    pass
try:
    from xgboost import XGBClassifier
    XGB_OK = True
except Exception:
    pass

CONFIG_PATH = os.path.join("config", "config.yaml")

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_features(path="data/features/customer_campaign_features.parquet"):
    return pd.read_parquet(path)

def build_model():
    # Prefer LightGBM if installed, else XGBoost, else sklearn HGB
    if LGBM_OK:
        clf = LGBMClassifier(
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42
        )
        model_name = "LightGBM"
    elif XGB_OK:
        clf = XGBClassifier(
            n_estimators=450,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=42
        )
        model_name = "XGBoost"
    else:
        clf = HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.06,
            max_iter=350,
            random_state=42
        )
        model_name = "sklearn-HGB"
    return clf, model_name

def main():
    cfg = load_config()
    feat_path = os.path.join(cfg["paths"]["features"], "customer_campaign_features.parquet")
    model_dir = cfg["paths"]["models"]
    out_dir = cfg["paths"]["outputs"]
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    df = load_features(feat_path)

    target = cfg["modeling"]["target"]
    y = df[target].astype(int)

    # Drop IDs for modeling (keep for joining later)
    id_cols = ["customer_id","campaign_id","first_impression_date","last_impression_date","start_date","end_date"]
    X = df.drop(columns=[target], errors="ignore")

    # Identify columns
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
        ]), num_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])

    clf, model_name = build_model()
    pipe = Pipeline([("pre", pre), ("clf", clf)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["modeling"]["test_size"], random_state=cfg["modeling"]["random_state"], stratify=y
    )

    pipe.fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else pipe.decision_function(X_test)

    auc = roc_auc_score(y_test, p)
    ap = average_precision_score(y_test, p)

    # Cross-val (fast)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = []
    for tr, te in cv.split(X, y):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        pipe_cv = Pipeline([("pre", pre), ("clf", build_model()[0])])
        pipe_cv.fit(Xtr, ytr)
        pp = pipe_cv.predict_proba(Xte)[:,1] if hasattr(pipe_cv, "predict_proba") else pipe_cv.decision_function(Xte)
        cv_aucs.append(roc_auc_score(yte, pp))

    # Feature importance (best effort)
    feature_importance = None
    try:
        # get feature names
        oh = pipe.named_steps["pre"].named_transformers_["cat"].named_steps["oh"]
        cat_names = list(oh.get_feature_names_out(cat_cols))
        feat_names = num_cols + cat_names

        if hasattr(pipe.named_steps["clf"], "feature_importances_"):
            importances = pipe.named_steps["clf"].feature_importances_
            feature_importance = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=False)
            feature_importance.to_csv(os.path.join(out_dir, "feature_importance.csv"), index=False)
    except Exception:
        pass

    # Save propensity model
    with open(os.path.join(model_dir, "propensity_model.pkl"), "wb") as f:
        pickle.dump({"model": pipe, "model_name": model_name, "auc": auc, "ap": ap, "cv_auc_mean": float(np.mean(cv_aucs))}, f)

    # --- Uplift proxy: two-model approach ---
    # Train separate models for treated and control; treat is "is_targeted_segment"
    treat_col = "is_targeted_segment"
    if treat_col in df.columns:
        treated = df[df[treat_col] == 1].copy()
        control = df[df[treat_col] == 0].copy()

        def train_group(group_df):
            y_g = group_df[target].astype(int)
            X_g = group_df.drop(columns=[target], errors="ignore")
            cat_cols_g = [c for c in X_g.columns if X_g[c].dtype == "object"]
            num_cols_g = [c for c in X_g.columns if c not in cat_cols_g]
            pre_g = ColumnTransformer([
                ("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), num_cols_g),
                ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                 ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols_g),
            ])
            clf_g, _ = build_model()
            pipe_g = Pipeline([("pre", pre_g), ("clf", clf_g)])
            pipe_g.fit(X_g, y_g)
            return pipe_g

        m1 = train_group(treated) if len(treated) > 1000 else None
        m0 = train_group(control) if len(control) > 1000 else None

        with open(os.path.join(model_dir, "uplift_models.pkl"), "wb") as f:
            pickle.dump({"treated_model": m1, "control_model": m0, "method": "two-model uplift proxy"}, f)

    # Produce a scored sample for dashboards
    # Score top 150k rows max for speed
    sample = df.sample(n=min(150000, len(df)), random_state=42).copy()
    Xs = sample.drop(columns=[target], errors="ignore")
    try:
        sample["propensity_score"] = pipe.predict_proba(Xs)[:,1]
    except Exception:
        sample["propensity_score"] = pipe.decision_function(Xs)

    # Uplift score if available
    uplift_path = os.path.join(model_dir, "uplift_models.pkl")
    if os.path.exists(uplift_path):
        with open(uplift_path, "rb") as f:
            up = pickle.load(f)
        m1 = up.get("treated_model")
        m0 = up.get("control_model")
        if m1 is not None and m0 is not None:
            try:
                p1 = m1.predict_proba(Xs)[:,1]
                p0 = m0.predict_proba(Xs)[:,1]
                sample["uplift_score"] = (p1 - p0)
            except Exception:
                pass

    # Save
    sample.to_csv(os.path.join(out_dir, "scored_sample.csv"), index=False)

    # Print summary
    metrics = {
        "model_name": model_name,
        "test_auc": float(auc),
        "test_avg_precision": float(ap),
        "cv_auc_mean": float(np.mean(cv_aucs)),
        "rows_features": int(len(df))
    }
    with open(os.path.join(out_dir, "training_metrics.json"), "w", encoding="utf-8") as f:
        import json
        json.dump(metrics, f, indent=2)

    print("✅ Trained model:", model_name)
    print("AUC:", round(auc, 4), "AP:", round(ap, 4), "CV AUC mean:", round(np.mean(cv_aucs), 4))
    print("Outputs in:", out_dir)

if __name__ == "__main__":
    main()
