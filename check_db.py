import sqlite3

con = sqlite3.connect("data/tataplay.db")

for table in ["subscribers", "recharges", "plans"]:
    count = con.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    print(table, "records:", count)

con.close()