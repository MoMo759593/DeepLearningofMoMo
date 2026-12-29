from pathlib import Path
import cv2
import mediapipe as mp

PROJECT_ROOT = Path(__file__).resolve().parent.parent

image_path = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "FaceShape Dataset"
    / "training_set"
    / "Heart"
    / "heart (1).jpg"
)

model_path = PROJECT_ROOT / "models" / "face_landmarker.task"

output_dir = PROJECT_ROOT / "results"
output_dir.mkdir(exist_ok=True)

image = cv2.imread(str(image_path))
height, width, _ = image.shape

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

        for point in landmarks:
            x = int(point.x * width)
            y = int(point.y * height)

            cv2.circle(
                image,
                (x, y),
                1,
                (0, 255, 0),
                -1
            )

        output_path = output_dir / "heart_landmarks.jpg"
        cv2.imwrite(str(output_path), image)

        print("可视化完成！")
        print("关键点数量：", len(landmarks))
        print("保存位置：", output_path)

    else:
        print("没有检测到人脸。")
