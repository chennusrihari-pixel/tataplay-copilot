"""Part B tasks 1-4: split, leakage proof, preprocessing, baselines, overfitting."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from features import NUM, CAT, load_table, get_splits, make_pre

df = load_table()
print("class balance:", df.churned.sum(), "of", len(df), f"({df.churned.mean()*100:.2f}%)")
print("recency_days missing:", df.recency_days.isna().sum())

X_tr, X_va, X_te, y_tr, y_va, y_te = get_splits(df)
print("split sizes:", len(X_tr), len(X_va), len(X_te))
print("churners:", y_tr.sum(), y_va.sum(), y_te.sum())

# ---------- leakage experiment ----------
def rf_pipe(num, cat):
    return Pipeline([("pre", make_pre(num, cat)),
                     ("model", RandomForestClassifier(n_estimators=100, random_state=42))])

LEAK = ["closure_request_logged", "next_cycle_recharge_inr"]
Xl_tr, Xl_va, _, yl_tr, yl_va, _ = get_splits(df, extra_cols=LEAK)
leaky = rf_pipe(NUM + ["next_cycle_recharge_inr"], CAT + ["closure_request_logged"]).fit(Xl_tr, yl_tr)
pl = leaky.predict(Xl_va)
print("\nWITH leakage    acc=%.3f F1=%.3f" % (accuracy_score(yl_va, pl), f1_score(yl_va, pl)))
clean = rf_pipe(NUM, CAT).fit(X_tr, y_tr)
pc = clean.predict(X_va)
print("WITHOUT leakage acc=%.3f F1=%.3f" % (accuracy_score(y_va, pc), f1_score(y_va, pc)))

# ---------- preprocessing statistics ----------
pre = make_pre().fit(X_tr)
Xt = pre.transform(X_tr)
print("\noutput columns:", Xt.shape[1])
print("NaN left after transform:", int(np.isnan(Xt).sum()))
num_pipe = pre.named_transformers_["num"]
print("learned median age:", num_pipe.named_steps["imp"].statistics_[NUM.index("age")])
print("scaler mean tenure: %.2f | full-data mean tenure: %.2f"
      % (num_pipe.named_steps["sc"].mean_[NUM.index("tenure_months")], df.tenure_months.mean()))

# ---------- baseline + simple models ----------
def pipe(model):
    return Pipeline([("pre", make_pre()), ("model", model)])

def report(name, p):
    p.fit(X_tr, y_tr)
    pv = p.predict(X_va)
    print("%-20s val acc=%.3f P=%.3f R=%.3f F1=%.3f | train acc=%.3f" % (
        name, accuracy_score(y_va, pv), precision_score(y_va, pv, zero_division=0),
        recall_score(y_va, pv), f1_score(y_va, pv, zero_division=0),
        accuracy_score(y_tr, p.predict(X_tr))))

print()
report("majority baseline", pipe(DummyClassifier(strategy="most_frequent")))
report("logistic regression", pipe(LogisticRegression(max_iter=1000)))
report("decision tree", pipe(DecisionTreeClassifier(random_state=42)))
report("random forest", pipe(RandomForestClassifier(n_estimators=100, random_state=42)))

# ---------- depth sweep ----------
print("\ndepth | train acc | val F1")
for d in range(1, 11):
    p = pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_tr, y_tr)
    print("%5d | %.3f     | %.3f" % (d, accuracy_score(y_tr, p.predict(X_tr)),
                                     f1_score(y_va, p.predict(X_va))))