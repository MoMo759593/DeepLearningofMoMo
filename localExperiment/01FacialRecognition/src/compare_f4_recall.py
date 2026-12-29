from pathlib import Path
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import recall_score

# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# 读取数据
train_df = pd.read_csv(DATA_DIR / "train_features.csv")
test_df = pd.read_csv(DATA_DIR / "test_features.csv")

ALL_FEATURES = ["F1", "F2", "F3", "F4", "F5"]
WITHOUT_F4 = ["F1", "F2", "F3", "F5"]

X_train = train_df[ALL_FEATURES]
y_train = train_df["label"]

X_test = test_df[ALL_FEATURES]
y_test = test_df["label"]

# 建立两个模型
full_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

without_f4_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

# 分别训练
full_model.fit(X_train, y_train)

without_f4_model.fit(
    X_train[WITHOUT_F4],
    y_train
)

# 分别预测
full_pred = full_model.predict(X_test)

without_f4_pred = without_f4_model.predict(
    X_test[WITHOUT_F4]
)

# 计算各类别 Recall
classes = [0, 1, 2, 3, 4]
class_names = [
    "Heart",
    "Oblong",
    "Oval",
    "Round",
    "Square"
]

full_recall = recall_score(
    y_test,
    full_pred,
    labels=classes,
    average=None
)

without_f4_recall = recall_score(
    y_test,
    without_f4_pred,
    labels=classes,
    average=None
)

# 汇总
results = pd.DataFrame({
    "Class": class_names,
    "Full_Model_Recall": full_recall,
    "Without_F4_Recall": without_f4_recall
})

results["Recall_Change"] = (
    results["Full_Model_Recall"]
    - results["Without_F4_Recall"]
)

print("========== F4 对各类别 Recall 的影响 ==========")
print(results.round(4).to_string(index=False))
