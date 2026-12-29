from pathlib import Path
import mediapipe as mp
import math

PROJECT_ROOT = Path(__file__).resolve().parent.parent

image_path = (
    PROJECT_ROOT / "data" / "raw" / "FaceShape Dataset"
    / "training_set" / "Heart" / "heart (1).jpg"
)

model_path = PROJECT_ROOT / "models" / "face_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
Options = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = Options(
    base_options=BaseOptions(model_asset_path=str(model_path)),
    running_mode=RunningMode.IMAGE,
    num_faces=1
)

image = mp.Image.create_from_file(str(image_path))

width = image.width
height = image.height

with FaceLandmarker.create_from_options(options) as landmarker:
    result = landmarker.detect(image)

    if result.face_landmarks:
        landmarks = result.face_landmarks[0]

        def horizontal_distance(a, b):
            return abs(landmarks[a].x - landmarks[b].x) * width

        def vertical_distance(a, b):
            return abs(landmarks[a].y - landmarks[b].y) * height

            # return math.sqrt(dx ** 2 + dy ** 2)

        upper_width = horizontal_distance(234, 454)
        lower_width = horizontal_distance(172, 397)
        face_height = vertical_distance(10, 152)

        print("图片尺寸：", width, "×", height)
        print("中上部宽度（像素）：", upper_width)
        print("下部宽度（像素）：", lower_width)
        print("面部高度（像素）：", face_height)

        print("\n归一化比例：")
        print("中上部宽度 / 面部高度：", upper_width / face_height)
        print("下部宽度 / 面部高度：", lower_width / face_height)

    else:
        print("没有检测到人脸。")
