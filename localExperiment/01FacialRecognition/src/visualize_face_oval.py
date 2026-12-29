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

# MediaPipe 标准面部外轮廓关键点索引
oval_indices = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109
]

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

        for index in oval_indices:
            point = landmarks[index]

            x = int(point.x * width)
            y = int(point.y * height)

            cv2.circle(image, (x, y), 3, (0, 255, 0), -1)

            cv2.putText(
                image,
                str(index),
                (x + 3, y - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 0, 255),
                1
            )

        output_path = output_dir / "heart_face_oval_indices.jpg"
        cv2.imwrite(str(output_path), image)

        print("轮廓编号标注完成！")
        print("标注点数量：", len(oval_indices))
        print("保存位置：", output_path)

    else:
        print("没有检测到人脸。")
