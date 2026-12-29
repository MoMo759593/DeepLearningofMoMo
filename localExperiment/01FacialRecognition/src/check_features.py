from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

train_path = DATA_DIR / "train_features.csv"
test_path = DATA_DIR / "test_features.csv"

# 读取 CSV
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# 检查数据集
for name, df in [
    ("训练集", train_df),
    ("测试集", test_df)
]:
    print(f"\n========== {name} ==========")

    print("数据行数：", len(df))
    print("数据列：", list(df.columns))

    print("\n类别分布：")
    print(df["class_name"].value_counts())

    print("\n缺失值数量：")
    print(df.isnull().sum())

    print("\n特征统计：")
    print(df[["F1", "F2", "F3", "F4", "F5"]].describe())

    print("\n是否存在无穷值：")
    print(
        df[["F1", "F2", "F3", "F4", "F5"]]
        .isin([float("inf"), float("-inf")])
        .sum()
    )

# 检查标签编码
print("\n========== 标签编码检查 ==========")
print(train_df.groupby("class_name")["label"].unique())
print(test_df.groupby("class_name")["label"].unique())