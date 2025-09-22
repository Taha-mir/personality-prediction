# src/utils.py
import pandas as pd
def save_submission(preds, out_path="predictions.csv"):
    df = pd.DataFrame({'prediction': preds})
    df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")
