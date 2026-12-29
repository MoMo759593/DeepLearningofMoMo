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

candidate_indices = [10, 234, 454, 172, 397, 152, 9]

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

        for index in candidate_indices:
            point = landmarks[index]

            x = int(point.x * width)
            y = int(point.y * height)

            cv2.circle(image, (x, y), 4, (0, 255, 0), -1)

            cv2.putText(
                image,
                str(index),
                (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1
            )

        output_path = output_dir / "candidate_points.jpg"
        cv2.imwrite(str(output_path), image)

        print("候选点标注完成！")
        print("标注索引：", candidate_indices)
        print("保存位置：", output_path)

    else:
        print("没有检测到人脸。")
