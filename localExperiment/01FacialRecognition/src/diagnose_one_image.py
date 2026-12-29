from pathlib import Path
import numpy as np
from PIL import Image
import mediapipe as mp
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


PROJECT_ROOT = Path(__file__).resolve().parent.parent

image_path = (
    PROJECT_ROOT / "data" / "raw" / "FaceShape Dataset"
    / "training_set" / "Heart" / "heart (633).jpg"
)

model_path = PROJECT_ROOT / "models" / "face_landmarker.task"

# 使用 Pillow 读取，并明确转换为 RGB
with Image.open(image_path) as image:
    rgb_image = np.array(image.convert("RGB"))

print("图片数组形状：", rgb_image.shape)
print("图片数据类型：", rgb_image.dtype)

# 明确指定 MediaPipe 输入格式为 SRGB
mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_image
)

options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=1
)

with mp.tasks.vision.FaceLandmarker.create_from_options(
    options
) as landmarker:
    result = landmarker.detect(mp_image)

    if result.face_landmarks:
        print("单图检测成功！")
        print("关键点数量：", len(result.face_landmarks[0]))
    else:
        print("图片读取成功，但没有检测到人脸。")
