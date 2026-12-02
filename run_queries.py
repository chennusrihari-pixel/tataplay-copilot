"""Run the four queries in sql/queries.sql and print results."""
import sqlite3
import pandas as pd

text = open("sql/queries.sql").read()
queries = [q.strip() for q in text.split(";") if q.strip()]
names = ["Q1 revenue by plan", "Q2 never recharged", "Q3 city ranking", "Q4 running total"]

con = sqlite3.connect("data/tataplay.db")
res = {}
for name, q in zip(names, queries):
    res[name] = pd.read_sql(q, con)
    print(f"\n===== {name} =====")
    print(res[name].head(10))

rech = pd.read_csv("data/clean/recharges.csv")
subs = pd.read_csv("data/clean/subscribers.csv")
plans = pd.read_csv("data/clean/plans.csv")
m = rech[rech.status == "success"].merge(subs, on="subscriber_id").merge(plans, on="plan_id")
g = m.groupby("plan_name").agg(revenue=("amount_inr", "sum"),
                               avg=("amount_inr", "mean"),
                               subs=("subscriber_id", "nunique"))
print("\npandas check:\n", g.sort_values("revenue", ascending=False).round(2))

q2 = res["Q2 never recharged"]
print("\nQ2: never recharged =", len(q2), "| tenure 0 =", (q2.tenure_months == 0).sum())

q3 = res["Q3 city ranking"]
print("\nrank-1 per city:\n", q3[q3.rnk == 1].groupby("city").size())
print("\nKolkata first 4:\n", q3[q3.city == "Kolkata"].head(4))