from pathlib import Path
import numpy as np
from PIL import Image, ImageFile
import mediapipe as mp
import pandas as pd

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "FaceShape Dataset"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"

CLASSES = ["Heart", "Oblong", "Oval", "Round", "Square"]

FEATURE_POINTS = {
    "F1": (127, 356),
    "F2": (234, 454),
    "F3": (93, 323),
    "F4": (172, 397),
    "F5": (150, 379),
}

def extract_features(landmarks, width, height):
    face_height = abs(
        landmarks[10].y - landmarks[152].y
    ) * height

    if face_height <= 0:
        raise ValueError("面部高度无效")

    features = {}

    for name, (left, right) in FEATURE_POINTS.items():
        face_width = abs(
            landmarks[left].x - landmarks[right].x
        ) * width

        features[name] = face_width / face_height

    return features


def save_results(split, records, failures):
    output_name = (
        "train_features.csv"
        if split == "training_set"
        else "test_features.csv"
    )

    output_path = OUTPUT_DIR / output_name

    pd.DataFrame(records).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n当前成功记录：{len(records)} 张")
    print("保存位置：", output_path)

    if failures:
        failure_path = OUTPUT_DIR / f"{split}_failures.csv"

        pd.DataFrame(failures).to_csv(
            failure_path,
            index=False,
            encoding="utf-8-sig"
        )

        print("失败记录：", failure_path)


def process_dataset(split, landmarker, records, failures):
    split_dir = DATASET_DIR / split

    for label, category in enumerate(CLASSES):
        category_dir = split_dir / category

        image_paths = sorted(
            path for path in category_dir.iterdir()
            if path.suffix.lower() in [
                ".jpg", ".jpeg", ".png", ".webp"
            ]
        )

        # image_paths = image_paths[:2]

        print(f"\n正在处理 {split}/{category}：{len(image_paths)} 张")

        for image_path in image_paths:

            # 第一阶段：图片解码
            try:
                with Image.open(image_path) as image:
                    rgb_image = np.array(image.convert("RGB"))

                height, width = rgb_image.shape[:2]

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_image
                )

            except Exception as error:
                failures.append({
                    "image_path": str(image_path),
                    "reason": f"图片解码失败：{error}"
                })
                continue

            # 第二阶段：MediaPipe 推理
            try:
                result = landmarker.detect(mp_image)

            except Exception as error:
                raise RuntimeError(
                    f"MediaPipe 推理发生异常，停止当前批次。\n"
                    f"图片：{image_path}\n"
                    f"原因：{error}"
                ) from error

            # 第三阶段：检测结果检查
            if not result.face_landmarks:
                failures.append({
                    "image_path": str(image_path),
                    "reason": "没有检测到人脸"
                })
                continue

            landmarks = result.face_landmarks[0]

            try:
                features = extract_features(
                    landmarks, width, height
                )

                records.append({
                    "image_path": str(image_path),
                    "label": label,
                    "class_name": category,
                    **features
                })

            except Exception as error:
                failures.append({
                    "image_path": str(image_path),
                    "reason": f"特征提取失败：{error}"
                })


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    Options = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = Options(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=RunningMode.IMAGE,
        num_faces=1
    )

    for split in ["training_set", "testing_set"]:
        print(f"\n========== {split} ==========")

        records = []
        failures = []

        try:
            with FaceLandmarker.create_from_options(options) as landmarker:
                process_dataset(
                    split, landmarker, records, failures
                )

        except Exception as error:
            print("\n批次异常，已停止当前数据集处理。")
            print(error)

        finally:
            save_results(split, records, failures)

        print(f"\n本批次成功提取：{len(records)} 张")
        print(f"本批次检测失败：{len(failures)} 张")


if __name__ == "__main__":
    main()
