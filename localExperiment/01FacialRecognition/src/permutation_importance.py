from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance


# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "results"

# 读取数据
train_df = pd.read_csv(DATA_DIR / "train_features.csv")
test_df = pd.read_csv(DATA_DIR / "test_features.csv")

FEATURES = ["F1", "F2", "F3", "F4", "F5"]

X_train = train_df[FEATURES]
y_train = train_df["label"]

X_test = test_df[FEATURES]
y_test = test_df["label"]

# 建立并训练模型
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

model.fit(X_train, y_train)

# 计算置换重要性
result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="f1_macro",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

# 整理结果
importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Importance_Mean": result.importances_mean,
    "Importance_Std": result.importances_std
}).sort_values("Importance_Mean", ascending=False)

print("========== Permutation Importance (Macro F1) ==========")
print(importance_df.round(4).to_string(index=False))

# 保存结果
RESULT_DIR.mkdir(parents=True, exist_ok=True)

output_path = RESULT_DIR / "permutation_importance.csv"
importance_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\n结果已保存：", output_path)