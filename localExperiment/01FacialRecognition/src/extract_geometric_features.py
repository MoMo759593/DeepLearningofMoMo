from pathlib import Path
import cv2
import mediapipe as mp

PROJECT_ROOT = Path(__file__).resolve().parent.parent

image_path = (
    PROJECT_ROOT / "data" / "raw" / "FaceShape Dataset"
    / "training_set" / "Heart" / "heart (1).jpg"
)

model_path = PROJECT_ROOT / "models" / "face_landmarker.task"

# 读取图片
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

# 初始化 MediaPipe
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

    if not result.face_landmarks:
        raise RuntimeError("没有检测到人脸")

    landmarks = result.face_landmarks[0]

    # 面部高度：关键点 10 到 152
    face_height = abs(
        landmarks[10].y - landmarks[152].y
    ) * height

    print(f"面部高度：{face_height:.2f} px")
    print("\n五组宽度比例：")

    for name, (left, right) in feature_points.items():
        # 水平距离
        face_width = abs(
            landmarks[left].x - landmarks[right].x
        ) * width

        # 归一化
        ratio = face_width / face_height

        print(
            f"{name}: 宽度={face_width:.2f} px, "
            f"比例={ratio:.4f}"
        )
