from pathlib import Path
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

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(model_path)),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1
)

image = mp.Image.create_from_file(str(image_path))

with FaceLandmarker.create_from_options(options) as landmarker:
    results = landmarker.detect(image)

    if results.face_landmarks:
        landmarks = results.face_landmarks[0]

        print("检测成功！")
        print("关键点数量：", len(landmarks))
        print("前五个关键点：")

        for point in landmarks[:5]:
            print(point.x, point.y, point.z)
    else:
        print("没有检测到人脸。")
