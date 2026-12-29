from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "results"

train_df = pd.read_csv(DATA_DIR / "train_features.csv")
test_df = pd.read_csv(DATA_DIR / "test_features.csv")

y_train = train_df["label"]
y_test = test_df["label"]

CLASS_NAMES = ["Heart", "Oblong", "Oval", "Round", "Square"]

EXPERIMENTS = {
    "Lower Face Baseline": ["F3", "F4", "F5"],
    "Without F3": ["F4", "F5"],
    "Without F4": ["F3", "F5"],
    "Without F5": ["F3", "F4"],
}

summary_rows = []
recall_rows = []

for experiment_name, features in EXPERIMENTS.items():

    X_train = train_df[features]
    X_test = test_df[features]

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    recalls = recall_score(
        y_test,
        predictions,
        labels=[0, 1, 2, 3, 4],
        average=None,
        zero_division=0
    )

    summary_rows.append({
        "Experiment": experiment_name,
        "Features": ", ".join(features),
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
    })

    for class_name, recall in zip(CLASS_NAMES, recalls):
        recall_rows.append({
            "Experiment": experiment_name,
            "Class": class_name,
            "Recall": recall,
        })


summary_df = pd.DataFrame(summary_rows)
recall_df = pd.DataFrame(recall_rows)

print("========== Lower Face Ablation Results ==========")
print(summary_df.round(4).to_string(index=False))

print("\n========== Class-wise Recall ==========")

for experiment_name in EXPERIMENTS:
    print(f"\n[{experiment_name}]")

    current_df = recall_df[
        recall_df["Experiment"] == experiment_name
    ]

    print(
        current_df[["Class", "Recall"]]
        .round(4)
        .to_string(index=False)
    )


RESULT_DIR.mkdir(parents=True, exist_ok=True)

summary_df.to_csv(
    RESULT_DIR / "lower_face_ablation_results.csv",
    index=False,
    encoding="utf-8-sig"
)

recall_df.to_csv(
    RESULT_DIR / "lower_face_ablation_recall.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n实验结果已保存到 results 文件夹。")