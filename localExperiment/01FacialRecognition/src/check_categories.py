from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "FaceShape Dataset"

# 检查训练集和测试集
for split in ["training_set", "testing_set"]:

    split_dir = DATASET_DIR / split

    print(f"\n========== {split} ==========")

    for category_dir in sorted(split_dir.iterdir()):

        if category_dir.is_dir():

            # 统计图片数量
            images = [
                file for file in category_dir.iterdir()
                if file.suffix.lower() in [
                    ".jpg", ".jpeg", ".png", ".webp"
                ]
            ]

            print(
                f"{category_dir.name:<15}"
                f"{len(images):>6} 张图片"
            )
