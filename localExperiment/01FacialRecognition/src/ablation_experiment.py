from pathlib import Path
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "results"

# 读取数据
train_df = pd.read_csv(DATA_DIR / "train_features.csv")
test_df = pd.read_csv(DATA_DIR / "test_features.csv")

# 五项特征
ALL_FEATURES = ["F1", "F2", "F3", "F4", "F5"]

X_train = train_df[ALL_FEATURES]
y_train = train_df["label"]

X_test = test_df[ALL_FEATURES]
y_test = test_df["label"]

# 定义实验方案
experiments = {
    "Full Model": ALL_FEATURES,
    "Without F1": ["F2", "F3", "F4", "F5"],
    "Without F2": ["F1", "F3", "F4", "F5"],
    "Without F3": ["F1", "F2", "F4", "F5"],
    "Without F4": ["F1", "F2", "F3", "F5"],
    "Without F5": ["F1", "F2", "F3", "F4"],
}

results = []

# 逐项训练和评价
for experiment_name, selected_features in experiments.items():

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )

    model.fit(
        X_train[selected_features],
        y_train
    )

    y_pred = model.predict(
        X_test[selected_features]
    )

    accuracy = accuracy_score(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )

    results.append({
        "Experiment": experiment_name,
        "Features": ", ".join(selected_features),
        "Accuracy": accuracy,
        "Macro_F1": macro_f1
    })

    print(f"\n{experiment_name}")
    print("Features:", selected_features)
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))

# 汇总结果
results_df = pd.DataFrame(results)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

output_path = RESULT_DIR / "ablation_results.csv"

results_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== 消融实验汇总 ==========")
print(results_df.to_string(index=False))

print("\n实验结果已保存：", output_path)
