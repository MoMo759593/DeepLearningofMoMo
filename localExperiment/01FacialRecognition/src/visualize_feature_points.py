from pathlib import Path
import cv2
import mediapipe as mp

PROJECT_ROOT = Path(__file__).resolve().parent.parent

image_path = (
    PROJECT_ROOT / "data" / "raw" / "FaceShape Dataset"
    / "training_set" / "Heart" / "heart (1).jpg"
)

model_path = PROJECT_ROOT / "models" / "face_landmarker.task"

output_dir = PROJECT_ROOT / "results"
output_dir.mkdir(exist_ok=True)

image = cv2.imread(str(image_path))
height, width, _ = image.shape

# 五组候选测量点
feature_points = {
    "F1": (127, 356),
    "F2": (234, 454),
    "F3": (93, 323),
    "F4": (172, 397),
    "F5": (150, 379),
}

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
Options = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = Options(
    base_options=BaseOptions(model_asset_path=str(model_path)),
    running_mode=RunningMode.IMAGE,
    num_faces=1
)

mp_image = mp.Image.create_from_file(str(image_path))

with FaceLandmarker.create_from_options(options) as landmarker:
    result = landmarker.detect(mp_image)

    if result.face_landmarks:
        landmarks = result.face_landmarks[0]

        for name, (left, right) in feature_points.items():
            p1 = landmarks[left]
            p2 = landmarks[right]

            x1, y1 = int(p1.x * width), int(p1.y * height)
            x2, y2 = int(p2.x * width), int(p2.y * height)

            cv2.line(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.circle(image, (x1, y1), 4, (0, 0, 255), -1)
            cv2.circle(image, (x2, y2), 4, (0, 0, 255), -1)

            midpoint = ((x1 + x2) // 2, (y1 + y2) // 2)

            cv2.putText(
                image,
                name,
                midpoint,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                1
            )

        output_path = output_dir / "feature_points.jpg"
        cv2.imwrite(str(output_path), image)

        print("五组候选特征标注完成！")
        print("保存位置：", output_path)

    else:
        print("没有检测到人脸。")
