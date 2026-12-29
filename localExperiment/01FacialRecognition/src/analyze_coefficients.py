from pathlib import Path
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# 读取训练数据
train_df = pd.read_csv(DATA_DIR / "train_features.csv")

FEATURES = ["F1", "F2", "F3", "F4", "F5"]

X_train = train_df[FEATURES]
y_train = train_df["label"]

# 建立模型
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        random_state=42
    )
)

# 训练
model.fit(X_train, y_train)

# 提取 Logistic Regression
classifier = model.named_steps["logisticregression"]

# 获取系数矩阵
coefficients = classifier.coef_

class_names = [
    "Heart",
    "Oblong",
    "Oval",
    "Round",
    "Square"
]

coefficient_df = pd.DataFrame(
    coefficients,
    index=class_names,
    columns=FEATURES
)

print("========== Logistic Regression Coefficients ==========")
print(coefficient_df.round(4))

print("\n========== Intercepts ==========")
print(
    pd.Series(
        classifier.intercept_,
        index=class_names
    ).round(4)
)
