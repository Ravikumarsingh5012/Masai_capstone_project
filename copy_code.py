import sys
import os
import pandas as pd

# Safely copy q09 output to outputs/subscriber_features.csv as required
q09_src = "outputs/sql_q09_features.csv"
tgt_path = "outputs/subscriber_features.csv"
if os.path.exists(q09_src):
    df_feat = pd.read_csv(q09_src)
    df_feat.to_csv(tgt_path, index=False)
    print(f"Copied {q09_src} to {tgt_path} successfully! Shapes: {df_feat.shape}")
else:
    print(f"Error: {q09_src} was not created.")
