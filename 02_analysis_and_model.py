"""
Predictive Maintenance: analysis + failure prediction model
Dataset: AI4I 2020 Predictive Maintenance (UCI), 10,000 machine runs, 3.4% failures.

Run:  python 02_analysis_and_model.py
Needs: pandas, numpy, scikit-learn, matplotlib
"""
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_score, recall_score, f1_score,
                             confusion_matrix, precision_recall_curve)

SEED = 42

# ---------- 1. Load and clean ----------
df = pd.read_csv("ai4i2020.csv", encoding="utf-8-sig")
df.columns = ["udi", "product_id", "type", "air_temp_k", "process_temp_k", "rpm",
              "torque_nm", "tool_wear_min", "machine_failure",
              "twf", "hdf", "pwf", "osf", "rnf"]
assert df.isna().sum().sum() == 0 and df.udi.is_unique

# Load into SQLite so the SQL file runs against the same data
con = sqlite3.connect("machines.db")
df.to_sql("machines", con, if_exists="replace", index=False)
con.close()

# ---------- 2. Engineering features (process knowledge) ----------
df["delta_t_k"] = df.process_temp_k - df.air_temp_k            # heat dissipation
df["power_w"] = df.torque_nm * df.rpm * 2 * np.pi / 60          # mechanical power
df["strain"] = df.tool_wear_min * df.torque_nm                  # overstrain proxy
df["type_code"] = df.type.map({"L": 0, "M": 1, "H": 2})

base_features = ["type_code", "air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"]
eng_features = base_features + ["delta_t_k", "power_w", "strain"]
y = df.machine_failure

# ---------- 3. Train / test split (stratified: failures are rare) ----------
X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.25, stratify=y, random_state=SEED)

def evaluate(name, model, feats):
    model.fit(X_tr[feats], y_tr)
    p = model.predict_proba(X_te[feats])[:, 1]
    # choose the threshold that maximises F1 on the training set via CV-free simple rule:
    # use the PR curve on training probabilities to avoid peeking at test data
    p_tr = model.predict_proba(X_tr[feats])[:, 1]
    pr, rc, th = precision_recall_curve(y_tr, p_tr)
    f1 = 2 * pr * rc / (pr + rc + 1e-9)
    thr = th[np.argmax(f1[:-1])]
    pred = (p >= thr).astype(int)
    res = dict(model=name, pr_auc=average_precision_score(y_te, p), roc_auc=roc_auc_score(y_te, p),
               precision=precision_score(y_te, pred), recall=recall_score(y_te, pred),
               f1=f1_score(y_te, pred), threshold=thr)
    return res, model, p, pred

results = []
r, _, _, _ = evaluate("Logistic regression (raw sensors)",
                      make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
                      base_features)
results.append(r)
r, _, _, _ = evaluate("Random forest (raw sensors)",
                      RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                             min_samples_leaf=3, random_state=SEED, n_jobs=-1),
                      base_features)
results.append(r)
r, rf, p_best, pred_best = evaluate("Random forest + engineered features",
                      RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                             min_samples_leaf=3, random_state=SEED, n_jobs=-1),
                      eng_features)
results.append(r)

res = pd.DataFrame(results).round(3)
print(res.to_string(index=False))
res.to_csv("model_results.csv", index=False)

tn, fp, fn, tp = confusion_matrix(y_te, pred_best).ravel()
print(f"\nBest model on {len(y_te)} unseen runs: caught {tp} of {tp+fn} failures, {fp} false alarms")

# ---------- 4. Charts ----------
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORANGE, GREY = "#1F3A5F", "#E07A1F", "#9AA5B1"

# 4a failure rate by tool wear band
bands = pd.cut(df.tool_wear_min, [-1, 49, 99, 149, 199, 300], labels=["0-49", "50-99", "100-149", "150-199", "200+"])
rate = df.groupby(bands, observed=True).machine_failure.mean() * 100
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(rate.index.astype(str), rate.values, color=[GREY] * 4 + [ORANGE])
ax.set_xlabel("Tool wear (minutes)"); ax.set_ylabel("Failure rate (%)")
ax.set_title("Failures climb sharply once tools pass 200 minutes", loc="left")
plt.tight_layout(); plt.savefig("charts/failure_by_tool_wear.png", dpi=150); plt.close()

# 4b failure modes
modes = df[["twf", "hdf", "pwf", "osf", "rnf"]].sum().sort_values()
labels = {"twf": "Tool wear", "hdf": "Heat dissipation", "pwf": "Power", "osf": "Overstrain", "rnf": "Random"}
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh([labels[i] for i in modes.index], modes.values, color=NAVY)
ax.set_xlabel("Failure events"); ax.set_title("What actually causes the failures", loc="left")
plt.tight_layout(); plt.savefig("charts/failure_modes.png", dpi=150); plt.close()

# 4c feature importance
imp = pd.Series(rf.feature_importances_, index=eng_features).sort_values()
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(imp.index, imp.values, color=[ORANGE if f in ("delta_t_k", "power_w", "strain") else NAVY for f in imp.index])
ax.set_xlabel("Importance"); ax.set_title("Engineered process features drive the model", loc="left")
plt.tight_layout(); plt.savefig("charts/feature_importance.png", dpi=150); plt.close()
print("\nTop drivers:\n", imp.sort_values(ascending=False).round(3).to_string())

# 4d precision-recall
fig, ax = plt.subplots(figsize=(5.5, 4))
pr, rc, _ = precision_recall_curve(y_te, p_best)
ax.plot(rc, pr, color=NAVY, lw=2); ax.set_xlabel("Recall (failures caught)"); ax.set_ylabel("Precision")
ax.set_title(f"Precision-recall (PR-AUC {average_precision_score(y_te, p_best):.2f})", loc="left")
plt.tight_layout(); plt.savefig("charts/precision_recall.png", dpi=150); plt.close()
