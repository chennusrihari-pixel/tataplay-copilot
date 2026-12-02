"""Part B tasks 5-7: CV tuning, cost threshold, test evaluation, importance, save."""
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from features import load_table, get_splits, make_pre

os.makedirs("outputs", exist_ok=True)
df = load_table()
X_tr, X_va, X_te, y_tr, y_va, y_te = get_splits(df)

def pipe(model):
    return Pipeline([("pre", make_pre()), ("model", model)])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ---------- 5. Tuning on TRAIN rows only ----------
lr_grid = GridSearchCV(pipe(LogisticRegression(max_iter=1000)),
                       {"model__C": [0.01, 0.1, 1, 10, 100]},
                       cv=cv, scoring="f1")
rf_grid = GridSearchCV(pipe(RandomForestClassifier(random_state=42)),
                       {"model__n_estimators": [50, 100, 150],
                        "model__max_depth": [3, 4, 5, 6, 8],
                        "model__max_features": [3, 4, 5]},
                       cv=cv, scoring="f1", n_jobs=-1)
for name, g in [("LogReg", lr_grid), ("RandomForest", rf_grid)]:
    g.fit(X_tr, y_tr)
    n = len(g.cv_results_["params"])
    i = g.best_index_
    print(f"\n{name}: combinations={n}, model fits={n*5}")
    print("  best params:", g.best_params_)
    print("  best CV F1 mean=%.3f std=%.3f" % (g.cv_results_["mean_test_score"][i],
                                              g.cv_results_["std_test_score"][i]))
print("\nLogReg CV F1 per C:", dict(zip([0.01, 0.1, 1, 10, 100],
      lr_grid.cv_results_["mean_test_score"].round(3))))

best = {"LogReg": lr_grid.best_estimator_, "RandomForest": rf_grid.best_estimator_}

# ---------- 6. Threshold by cost on VALIDATION ----------
def cost(y, pred):
    y = np.asarray(y)
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return 1200 * fn + 300 * fp

ths = np.round(np.arange(0.10, 0.9001, 0.05), 2)
chosen, val_cost = {}, {}
for name, m in best.items():
    pv = m.predict_proba(X_va)[:, 1]
    costs = [cost(y_va, (pv >= t).astype(int)) for t in ths]
    k = int(np.argmin(costs))
    chosen[name], val_cost[name] = float(ths[k]), costs[k]
    print(f"\n{name}: cheapest validation threshold={ths[k]:.2f} cost=INR {costs[k]:,}")
    print("  curve:", {float(t): c for t, c in zip(ths, costs)})

selected = min(val_cost, key=val_cost.get)      # chosen by VALIDATION cost only
print("\nSelected model (by validation cost):", selected)

# ---------- test set: touched only now ----------
print("\nNo-action cost:", 1200 * int(y_te.sum()),
      "| Offer-everybody cost:", 300 * int((y_te == 0).sum()))
test_res = {}
for name, m in best.items():
    pt = m.predict_proba(X_te)[:, 1]
    pred = (pt >= chosen[name]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    c = cost(y_te, pred)
    test_res[name] = c
    print(f"{name} @ {chosen[name]:.2f}: TN={tn} FP={fp} FN={fn} TP={tp} "
          f"P={precision_score(y_te, pred):.3f} R={recall_score(y_te, pred):.3f} "
          f"F1={f1_score(y_te, pred):.3f} cost=INR {c:,}")
sel_pred = (best[selected].predict_proba(X_te)[:, 1] >= chosen[selected]).astype(int)
print("\nBars for selected model:",
      "cost<=74160:", test_res[selected] <= 74160,
      "| recall>=0.55:", recall_score(y_te, sel_pred) >= 0.55,
      "| F1>=0.50:", f1_score(y_te, sel_pred) >= 0.50)

# ---------- 7a. Explain ----------
rf = best["RandomForest"]
names = rf.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
print("\nTop 5 RF importances:\n", imp.sort_values(ascending=False).head(5).round(3))
lr = best["LogReg"]
coef = pd.Series(lr.named_steps["model"].coef_[0],
                 index=lr.named_steps["pre"].get_feature_names_out())
print("\nLogReg coefficients:\n", coef[["num__support_calls_90d", "num__tenure_months",
                                         "num__n_failed_6m", "num__recency_days"]].round(3))

# ---------- 7b/c. Persist, reload, score file ----------
joblib.dump(best[selected], "outputs/churn_model.joblib")
with open("outputs/threshold.json", "w") as f:
    json.dump({"model": selected, "threshold": chosen[selected]}, f)
loaded = joblib.load("outputs/churn_model.joblib")
orig = best[selected].predict_proba(X_te)[:, 1]
print("\nReload reproduces test predictions exactly:",
      np.array_equal(orig, loaded.predict_proba(X_te)[:, 1]))

scores = pd.DataFrame({"subscriber_id": df.loc[X_te.index, "subscriber_id"].values,
                       "churn_probability": orig,
                       "churned": y_te.values})
scores.to_csv("outputs/test_scores.csv", index=False)
print("test_scores.csv rows:", len(scores))