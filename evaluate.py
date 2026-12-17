"""Full test-set evaluation for the models in construction_ml.ipynb.

Uses the same data, split and model settings as the notebook, then reports
accuracy, macro precision/recall/F1, ROC-AUC, a majority-class baseline,
confusion matrices and XGBoost feature importance. It also saves
confusion_matrix_xgboost.png.

Run from the repo root:  python evaluate.py
"""
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
LABELS = ["Low", "Medium", "High"]  # Risk_Category_Encoded 0, 1, 2

# Same data and split as construction_ml.ipynb
df = pd.read_csv("./data/clean_data.csv")
y = df["Risk_Category_Encoded"]
X = df.drop(columns=["Risk_Category_Encoded"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"Data: {df.shape[0]} rows, {X.shape[1]} features")
print(f"Train: {len(X_train)}  Test: {len(X_test)}")
print("Test class counts:", dict(zip(LABELS, y_test.value_counts().sort_index())))

# Same model settings as the notebook (cells 3 and 6).
# SVC gets random_state so its probability estimates (used for ROC-AUC) are repeatable.
models = {
    "XGBoost": XGBClassifier(eval_metric="mlogloss", learning_rate=0.1, max_depth=6, n_estimators=300),
    "LightGBM": LGBMClassifier(learning_rate=0.05, num_leaves=31, n_estimators=300, verbose=-1),
    "Random Forest (100 trees)": RandomForestClassifier(n_estimators=100, random_state=42),
    "Random Forest (200 trees, depth 20)": RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
}

rows, matrices = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    auc = roc_auc_score(y_test, model.predict_proba(X_test), multi_class="ovr", average="macro")
    rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                 "Precision": p, "Recall": r, "F1": f, "ROC-AUC": auc})
    matrices[name] = confusion_matrix(y_test, pred)

majority = y_train.value_counts().idxmax()
rows.append({"Model": f'Baseline: always "{LABELS[majority]}"',
             "Accuracy": accuracy_score(y_test, np.full(len(y_test), majority))})

print("\nTest-set metrics (precision/recall/F1 macro, ROC-AUC one-vs-rest macro):")
print(pd.DataFrame(rows).round(3).to_string(index=False))

for name, cm in matrices.items():
    print(f"\nConfusion matrix: {name} (rows = actual, columns = predicted)")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())

booster = models["XGBoost"].get_booster()
weight = pd.Series(booster.get_score(importance_type="weight")).sort_values(ascending=False)
print("\nXGBoost top 5 features (split count, same as chart2.png):")
print(weight.head(5).to_string())

# Confusion matrix image for the README
cm = matrices["XGBoost"]
cmap = LinearSegmentedColormap.from_list(
    "blue", ["#f7fafe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=150)
ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max())
for i in range(3):
    for j in range(3):
        v = cm[i, j]
        ax.text(j, i, str(v), ha="center", va="center", fontsize=15,
                color="#ffffff" if v > cm.max() * 0.45 else "#1f2328",
                fontweight="bold" if i == j else "normal")
ax.set_xticks(range(3), LABELS)
ax.set_yticks(range(3), LABELS)
ax.set_xlabel("Predicted risk level", color="#57606a")
ax.set_ylabel("Actual risk level", color="#57606a")
ax.set_title(f"XGBoost confusion matrix (test set, {len(y_test)} projects)",
             fontsize=11, color="#1f2328", loc="left")
ax.tick_params(length=0, colors="#1f2328")
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_xticks(np.arange(-0.5, 3), minor=True)
ax.set_yticks(np.arange(-0.5, 3), minor=True)
ax.grid(which="minor", color="#ffffff", linewidth=2)
ax.tick_params(which="minor", length=0)
fig.patch.set_facecolor("#ffffff")
fig.tight_layout()
fig.savefig("confusion_matrix_xgboost.png", facecolor="#ffffff")
print("\nSaved confusion_matrix_xgboost.png")

# ---------------------------------------------------------------------------
# Error analysis: which test projects XGBoost gets wrong, and why
# ---------------------------------------------------------------------------
# Row order in clean_data.csv matches constructions.csv, so X_test.index maps
# each test row back to its original project.
raw = pd.read_csv("./data/constructions.csv")
xgb = models["XGBoost"]
proba = xgb.predict_proba(X_test)
pred = proba.argmax(axis=1)

test = raw.loc[X_test.index, ["Project_ID", "Project_Type", "Safety_Risk_Score",
                              "Anomaly_Detected", "Schedule_Deviation", "Cost_Overrun"]].copy()
test["Actual"] = [LABELS[v] for v in y_test]
test["Predicted"] = [LABELS[v] for v in pred]
test["Confidence"] = proba.max(axis=1)
test["Prob_of_actual"] = proba[np.arange(len(y_test)), y_test.to_numpy()]
test["Wrong"] = test["Actual"] != test["Predicted"]

# Safety-score ranges where two neighbouring classes overlap, from training data only
train_score = raw.loc[X_train.index, "Safety_Risk_Score"]
by_class = train_score.groupby(y_train.map(dict(enumerate(LABELS))))
low_med = (by_class.min()["Medium"], by_class.max()["Low"])
med_high = (by_class.min()["High"], by_class.max()["Medium"])
s = test["Safety_Risk_Score"]
test["In_overlap"] = s.between(*low_med) | s.between(*med_high)

inside, outside = test[test["In_overlap"]], test[~test["In_overlap"]]
errors = test[test["Wrong"]].sort_values(["Actual", "Predicted", "Safety_Risk_Score"])

print("\n=== XGBoost error analysis ===")
print(f"Overlap ranges (training data): Low/Medium {low_med[0]:.2f}-{low_med[1]:.2f}, "
      f"Medium/High {med_high[0]:.2f}-{med_high[1]:.2f}")
print(f"Errors: {len(errors)} of {len(test)}")
print(f"Inside overlap ranges:  {len(inside)} projects, accuracy {1 - inside['Wrong'].mean():.3f}, "
      f"errors {int(inside['Wrong'].sum())}")
print(f"Outside overlap ranges: {len(outside)} projects, accuracy {1 - outside['Wrong'].mean():.3f}, "
      f"errors {int(outside['Wrong'].sum())}")
edges = np.array([*low_med, *med_high])
out_err = outside[outside["Wrong"]]
if len(out_err):
    dist = out_err["Safety_Risk_Score"].apply(lambda v: np.abs(edges - v).min())
    print(f"Errors outside the ranges are at most {dist.max():.2f} points from a range edge")
print(f"Mean confidence: right {test.loc[~test['Wrong'], 'Confidence'].mean():.3f}, "
      f"wrong {errors['Confidence'].mean():.3f}")
print(f"Errors made with >= 90% confidence: {int((errors['Confidence'] >= 0.9).sum())} of {len(errors)}")
print("Errors by project type (errors / test projects):")
print(test.groupby("Project_Type")["Wrong"].agg(["sum", "count"]).to_string())
print("\nMisclassified test projects:")
print(errors.drop(columns=["Wrong"]).round(3).to_string(index=False))

import os
os.makedirs("results", exist_ok=True)
errors.drop(columns=["Wrong", "In_overlap"]).round(3).to_csv("results/xgboost_errors.csv", index=False)
print("\nSaved results/xgboost_errors.csv")

# Strip plot: safety score by actual class, errors highlighted
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
for lo, hi in (low_med, med_high):
    ax.axvspan(lo, hi, color="#f0efec", zorder=0)
for i, label in enumerate(LABELS):
    rows = test[test["Actual"] == label]
    jitter = rng.uniform(-0.18, 0.18, len(rows))
    right = ~rows["Wrong"].to_numpy()
    ax.scatter(rows["Safety_Risk_Score"][right], i + jitter[right], s=14,
               color="#9ec5f4", edgecolors="none", zorder=2)
    ax.scatter(rows["Safety_Risk_Score"][~right], i + jitter[~right], s=46,
               color="#c62828", edgecolors="#ffffff", linewidths=1, zorder=3)
ax.set_yticks(range(3), LABELS)
ax.set_ylim(-0.6, 2.6)
ax.set_xlabel("Safety risk score", color="#57606a")
ax.set_ylabel("Actual risk level", color="#57606a")
ax.set_title("Errors (red) cluster where risk levels share safety scores (shaded)",
             fontsize=11, color="#1f2328", loc="left")
ax.scatter([], [], s=14, color="#9ec5f4", label="Correct")
ax.scatter([], [], s=46, color="#c62828", edgecolors="#ffffff", label="Wrong")
ax.legend(loc="lower right", frameon=False, fontsize=9)
ax.tick_params(length=0, colors="#1f2328")
ax.grid(axis="x", color="#e6e6e6", linewidth=0.8, zorder=1)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.patch.set_facecolor("#ffffff")
fig.tight_layout()
fig.savefig("safety_score_errors.png", facecolor="#ffffff")
print("Saved safety_score_errors.png")
