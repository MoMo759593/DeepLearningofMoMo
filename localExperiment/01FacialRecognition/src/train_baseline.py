from pathlib import Path
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# 读取数据
train_df = pd.read_csv(DATA_DIR / "train_features.csv")
test_df = pd.read_csv(DATA_DIR / "test_features.csv")

# 选择特征和标签
FEATURES = ["F1", "F2", "F3", "F4", "F5"]

X_train = train_df[FEATURES]
y_train = train_df["label"]

X_test = test_df[FEATURES]
y_test = test_df["label"]

# 建立模型流水线
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        random_state=42
    )
)

# 训练模型
model.fit(X_train, y_train)

print("模型训练完成！")
print("训练样本数量：", len(X_train))
print("测试样本数量：", len(X_test))
print("使用的特征：", FEATURES)

# 模型预测
y_pred = model.predict(X_test)

# 计算准确率
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("\n========== 模型评价 ==========")
print("测试集准确率：", round(accuracy * 100, 2), "%")

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("\n========== 混淆矩阵 ==========")
print(cm)

from sklearn.metrics import classification_report

print("\n========== 分类报告 ==========")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Heart",
            "Oblong",
            "Oval",
            "Round",
            "Square"
        ],
        digits=3
    )
)