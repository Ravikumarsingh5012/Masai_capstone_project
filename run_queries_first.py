import os
import re
import sqlite3
import pandas as pd

os.makedirs("outputs", exist_ok=True)
con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")
text = open("queries_first.sql", encoding="utf-8").read()
parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
for name, sql in zip(parts[1::2], parts[2::2]):    # parts [1::2] starts at index 1 and steps by 2, parts [2::2] starts at index 2 and steps by 2 and zip takes elements from both lists
    sql = sql.strip()
    df = pd.read_sql_query(sql.strip().rstrip(";"), con)
    df.to_csv("outputs/sql_%s.csv" % name, index=False)
    print(name, df.shape)
