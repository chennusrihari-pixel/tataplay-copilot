"""Shared feature building, splitting and preprocessing."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SNAP = pd.Timestamp("2026-03-31")
NUM = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
       "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
       "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m",
       "recency_days"]
CAT = ["city", "plan_id", "payment_mode", "auto_renew"]


def build_table(subs, rech):
    """Add n_success_6m, n_failed_6m, recency_days to subscribers (as of 2026-03-31)."""
    r = rech.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r["status"] = r["status"].str.lower()
    ok = (r[r.status == "success"].groupby("subscriber_id")
          .agg(n_success_6m=("recharge_id", "count"), last_success=("recharge_date", "max")))
    bad = r[r.status == "failed"].groupby("subscriber_id").size().rename("n_failed_6m")
    df = subs.merge(ok, on="subscriber_id", how="left").merge(bad, on="subscriber_id", how="left")
    df["n_success_6m"] = df["n_success_6m"].fillna(0)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0)
    df["recency_days"] = (SNAP - df["last_success"]).dt.days   # NaN if never succeeded
    return df.drop(columns="last_success")


def load_table():
    """Read clean CSVs and return the modelling table."""
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    return build_table(subs, rech)


def get_splits(df, extra_cols=()):
    """60/20/20 stratified split. Returns X_train, X_val, X_test, y_train, y_val, y_test."""
    cols = NUM + CAT + list(extra_cols)
    X, y = df[cols], df["churned"]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_pre(num=NUM, cat=CAT):
    """ColumnTransformer: median+scale for numbers, most_frequent+one-hot for categories."""
    numeric = Pipeline([("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler())])
    categorical = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", numeric, list(num)), ("cat", categorical, list(cat))])