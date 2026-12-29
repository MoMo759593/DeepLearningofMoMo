from pathlib import Path
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "FaceShape Dataset"

CLASSES = ["Heart", "Oblong", "Oval", "Round", "Square"]


def load_images(split):
    """
    读取指定数据集中的全部图片。

    split: training_set 或 testing_set
    """

    images = []
    labels = []

    split_dir = DATASET_DIR / split

    for label, category in enumerate(CLASSES):

        category_dir = split_dir / category

        for image_path in sorted(category_dir.iterdir()):

            if image_path.suffix.lower() not in [
                ".jpg", ".jpeg", ".png", ".webp"
            ]:
                continue

            image = Image.open(image_path).convert("RGB")

            images.append(image.copy())
            labels.append(label)

    return images, labels


# 读取训练集
X_train, y_train = load_images("training_set")

# 读取测试集
X_test, y_test = load_images("testing_set")

print("训练集图片数量：", len(X_train))
print("训练集标签数量：", len(y_train))

print("测试集图片数量：", len(X_test))
print("测试集标签数量：", len(y_test))

print("\n类别编码：")

for i, category in enumerate(CLASSES):
    print(f"{category}: {i}")
