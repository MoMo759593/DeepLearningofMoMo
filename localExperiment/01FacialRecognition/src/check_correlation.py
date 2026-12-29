from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

train_df = pd.read_csv(DATA_DIR / "train_features.csv")

features = train_df[["F1", "F2", "F3", "F4", "F5"]]

correlation = features.corr()

print("========== 特征相关性矩阵 ==========")
print(correlation.round(3))