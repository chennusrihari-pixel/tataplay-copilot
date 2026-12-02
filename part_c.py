"""Part C: K-means segments, collinearity, Ridge/Lasso spend model, revenue at risk."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.makedirs("outputs", exist_ok=True)
subs = pd.read_csv("data/clean/subscribers.csv")

# ======================= 1. K-means =======================
CL = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler().fit(subs[CL])
Z = scaler.transform(subs[CL])
print("K | inertia | silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    print(f"{k} | {km.inertia_:8.1f} | {silhouette_score(Z, km.labels_):.3f}")

K = 4
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Z)
subs["segment_id"] = kmeans.labels_

# ======================= 2. Profile, name, assign =======================
prof = subs.groupby("segment_id").agg(
    size=("subscriber_id", "count"), tenure=("tenure_months", "mean"),
    hours=("hours_watched_per_week", "mean"), recharge=("monthly_recharge_inr", "mean"),
    churn=("churned", "mean")).round(3)
premium_id = prof["recharge"].idxmax()
atrisk_id = prof["churn"].drop(premium_id).idxmax()
rest = [i for i in prof.index if i not in (premium_id, atrisk_id)]
names = {premium_id: "Premium", atrisk_id: "At-Risk"}
hi, lo = (rest[0], rest[1]) if prof.loc[rest[0], "hours"] >= prof.loc[rest[1], "hours"] else (rest[1], rest[0])
names[hi], names[lo] = "Engaged Family", "Budget Steady"
prof["segment_name"] = prof.index.map(names)
print("\nSegment profiles (cluster numbers are only labels, no order):\n", prof)

subs["segment_name"] = subs["segment_id"].map(names)
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("segments.csv rows:", len(subs))

# hand assignment of a new subscriber
new = pd.DataFrame([[4, 15, 520]], columns=CL)
zn = scaler.transform(new)
dist = np.sqrt(((kmeans.cluster_centers_ - zn) ** 2).sum(axis=1))
print("\nscaled new subscriber:", zn.round(3))
for i, d in enumerate(dist):
    print(f"  distance to cluster {i} ({names[i]}): {d:.3f}")
print("hand-computed nearest:", int(np.argmin(dist)), names[int(np.argmin(dist))],
      "| kmeans.predict:", int(kmeans.predict(zn)[0]),
      "| agree:", int(np.argmin(dist)) == int(kmeans.predict(zn)[0]))

# ======================= 3a. Collinearity =======================
USAGE = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[USAGE].corr()
print("\nCorrelation matrix:\n", corr.round(3))
print("Pairs with |corr| > 0.9:")
for i in range(len(USAGE)):
    for j in range(i + 1, len(USAGE)):
        if abs(corr.iloc[i, j]) > 0.9:
            print(f"  {USAGE[i]} - {USAGE[j]}: {corr.iloc[i, j]:.3f}")

# ======================= 3b. Spend model (stayers only) =======================
FEATS = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
         "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stay = subs[subs.churned == 0]
X, y = stay[FEATS], stay["next_cycle_recharge_inr"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
print("\nspend model rows: train", len(X_tr), "test", len(X_te))

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
def make(model):
    return Pipeline([("sc", StandardScaler()), ("model", model)])

models = {"Linear": make(LinearRegression()).fit(X_tr, y_tr)}
cvr2 = {}
from sklearn.model_selection import cross_val_score
cvr2["Linear"] = cross_val_score(make(LinearRegression()), X_tr, y_tr, cv=5, scoring="r2").mean()
for nm, est in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
    g = GridSearchCV(make(est), {"model__alpha": alphas}, cv=5, scoring="r2").fit(X_tr, y_tr)
    models[nm] = g.best_estimator_
    cvr2[nm] = g.best_score_
    print(f"{nm}: best alpha = {g.best_params_['model__alpha']}")
print("\nmodel | CV R2 | test R2 | MAE | RMSE")
for nm, m in models.items():
    p = m.predict(X_te)
    print(f"{nm:6s} | {cvr2[nm]:.4f} | {r2_score(y_te, p):.4f} | {mean_absolute_error(y_te, p):.2f} | "
          f"{np.sqrt(mean_squared_error(y_te, p)):.2f}")

# ======================= 3c. Lasso zeros =======================
lasso_coef = pd.Series(models["Lasso"].named_steps["model"].coef_, index=FEATS)
print("\nLasso coefficients:\n", lasso_coef.round(3))
print("Exactly zero:", list(lasso_coef[lasso_coef == 0].index))

# ======================= 3d. Stability =======================
h = FEATS.index("hours_watched_per_week")
lin_c, rid_c = [], []
for k in range(5):
    Xs = X_tr.sample(frac=0.8, random_state=k)
    ys = y_tr.loc[Xs.index]
    lin_c.append(make(LinearRegression()).fit(Xs, ys).named_steps["model"].coef_[h])
    rid_c.append(make(Ridge(alpha=30)).fit(Xs, ys).named_steps["model"].coef_[h])
print("\nStability of hours_watched_per_week coefficient over 5 subsamples (np.std, ddof=0):")
print("  Linear: %.3f | Ridge(alpha=30): %.3f" % (np.std(lin_c), np.std(rid_c)))
print("  (ddof=1: %.3f | %.3f)" % (np.std(lin_c, ddof=1), np.std(rid_c, ddof=1)))

# ======================= 4. Revenue at risk =======================
scores = pd.read_csv("outputs/test_scores.csv")
t = scores.merge(subs[["subscriber_id", "segment_name"] + FEATS], on="subscriber_id")
t["predicted_next_recharge_inr"] = models["Ridge"].predict(t[FEATS])
t["revenue_at_risk_inr"] = t["churn_probability"] * t["predicted_next_recharge_inr"]
top = t.sort_values("revenue_at_risk_inr", ascending=False).head(15)
cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
        "revenue_at_risk_inr", "segment_name", "churned"]
top[cols].to_csv("outputs/retention_priority.csv", index=False)
print("\nTop 15 revenue at risk:\n", top[cols].round(3).to_string(index=False))
print("Sum of revenue at risk (top 15): INR %.2f" % top["revenue_at_risk_inr"].sum())
print("Actually churned among top 15:", int(top["churned"].sum()), "of 15")