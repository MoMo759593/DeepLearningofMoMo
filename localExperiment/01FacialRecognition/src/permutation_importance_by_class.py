from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, recall_score


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "results"

train_df = pd.read_csv(DATA_DIR / "train_features.csv")
test_df = pd.read_csv(DATA_DIR / "test_features.csv")

FEATURES = ["F1", "F2", "F3", "F4", "F5"]

CLASS_NAMES = {
    0: "Heart",
    1: "Oblong",
    2: "Oval",
    3: "Round",
    4: "Square",
}

X_train = train_df[FEATURES]
y_train = train_df["label"]

X_test = test_df[FEATURES]
y_test = test_df["label"]

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

model.fit(X_train, y_train)

# 为每个类别建立独立的 Recall 评分器
scoring = {
    name: make_scorer(
        recall_score,
        labels=[class_id],
        average="macro",
        zero_division=0
    )
    for class_id, name in CLASS_NAMES.items()
}

result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring=scoring,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

# 整理每个类别的特征重要性
rows = []

for class_name in CLASS_NAMES.values():
    for i, feature in enumerate(FEATURES):
        rows.append({
            "Class": class_name,
            "Feature": feature,
            "Importance_Mean": result[class_name].importances_mean[i],
            "Importance_Std": result[class_name].importances_std[i],
        })

importance_df = pd.DataFrame(rows)

print("========== Class-wise Permutation Importance ==========")

for class_name in CLASS_NAMES.values():
    print(f"\n[{class_name}]")

    class_df = importance_df[
        importance_df["Class"] == class_name
    ].sort_values("Importance_Mean", ascending=False)

    print(class_df[["Feature", "Importance_Mean", "Importance_Std"]]
          .round(4).to_string(index=False))

RESULT_DIR.mkdir(parents=True, exist_ok=True)

output_path = RESULT_DIR / "permutation_importance_by_class.csv"
importance_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\n结果已保存：", output_path)