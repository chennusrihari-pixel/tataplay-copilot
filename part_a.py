"""Part A: audit raw tables, clean them, save CSVs and SQLite DB."""
import os
import sqlite3
import numpy as np
import pandas as pd

RAW, CLEAN = "data/raw", "data/clean"
os.makedirs(CLEAN, exist_ok=True)

subs_raw = pd.read_csv(f"{RAW}/subscribers.csv")
rech_raw = pd.read_csv(f"{RAW}/recharges.csv")
plans = pd.read_csv(f"{RAW}/plans.csv")

def audit(name, df):
    print(f"\n===== {name}: shape={df.shape} =====")
    print(pd.DataFrame({"dtype": df.dtypes.astype(str),
                        "missing": df.isna().sum(),
                        "missing_%": (df.isna().mean() * 100).round(2)}))

audit("subscribers (raw)", subs_raw)
audit("recharges (raw)", rech_raw)

print("\n--- Subscribers audit ---")
print("rows:", len(subs_raw))
print("exact duplicate rows:", subs_raw.duplicated().sum())
print("distinct subscriber_id:", subs_raw.subscriber_id.nunique())
print("blank age:", subs_raw.age.isna().sum())
print("age outside 10-100:", (~subs_raw.age.dropna().between(10, 100)).sum())
print("blank payment_mode:", subs_raw.payment_mode.isna().sum())
print("distinct raw city spellings:", subs_raw.city.nunique())
print("distinct raw auto_renew spellings:", subs_raw.auto_renew.nunique())
print("blank next_cycle_recharge_inr:", subs_raw.next_cycle_recharge_inr.isna().sum())

print("\n--- Recharges audit ---")
print("rows:", len(rech_raw))
print("exact duplicate rows:", rech_raw.duplicated().sum())
print("distinct recharge_id:", rech_raw.recharge_id.nunique())
print("amount_inr not plain numbers:", pd.to_numeric(rech_raw.amount_inr, errors="coerce").isna().sum())
print("distinct raw status spellings:", rech_raw.status.nunique())
print("rows with unknown subscriber_id:", (~rech_raw.subscriber_id.isin(subs_raw.subscriber_id)).sum())

# ---------- clean subscribers ----------
subs = subs_raw.drop_duplicates().copy()
print("\nsubscribers after dedup:", len(subs))

city_fix = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai",
            "calcutta": "Kolkata", "new delhi": "Delhi", "hyd": "Hyderabad"}
def fix_city(c):
    k = str(c).strip().lower()
    return city_fix.get(k, k.title())
subs["city"] = subs["city"].map(fix_city)

subs["auto_renew"] = (subs.auto_renew.str.strip().str.lower()
                      .map({"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}))

bad_age = subs.age.notna() & ~subs.age.between(10, 100)
print("ages turned missing:", bad_age.sum())
subs.loc[bad_age, "age"] = np.nan

print("\ncity counts:\n", subs.city.value_counts())
print("auto_renew:\n", subs.auto_renew.value_counts())
print("missing age:", subs.age.isna().sum(), "| missing payment_mode:", subs.payment_mode.isna().sum())
print("churned:", subs.churned.sum(), f"({subs.churned.mean()*100:.2f}%)")

# ---------- clean recharges ----------
rech = rech_raw.drop_duplicates().copy()
rech = rech[rech.subscriber_id.isin(subs.subscriber_id)].copy()
print("\nrecharges after dedup + orphan removal:", len(rech))

rech["status"] = rech.status.str.strip().str.lower()
num = pd.to_numeric(rech.amount_inr, errors="coerce")
print("amounts rebuilt:", num.isna().sum())
monthly = subs.set_index("subscriber_id")["monthly_recharge_inr"]
rech["amount_inr"] = num.fillna(rech.subscriber_id.map(monthly))
rech["recharge_date"] = pd.to_datetime(rech.recharge_date)

print(rech.status.value_counts())
print("total successful amount:", rech.loc[rech.status == "success", "amount_inr"].sum())

# ---------- save ----------
subs.to_csv(f"{CLEAN}/subscribers.csv", index=False)
rech.to_csv(f"{CLEAN}/recharges.csv", index=False)
plans.to_csv(f"{CLEAN}/plans.csv", index=False)

rech_db = rech.copy()
rech_db["recharge_date"] = rech_db.recharge_date.dt.strftime("%Y-%m-%d")
with sqlite3.connect("data/tataplay.db") as con:
    subs.to_sql("subscribers", con, if_exists="replace", index=False)
    rech_db.to_sql("recharges", con, if_exists="replace", index=False)
    plans.to_sql("plans", con, if_exists="replace", index=False)
print("\nSaved data/clean/*.csv and data/tataplay.db")