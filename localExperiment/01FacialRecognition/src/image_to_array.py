from pathlib import Path
import numpy as np
from PIL import Image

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

# 读取图片
image = Image.open(image_path).convert("RGB")

# 转换为 NumPy 数组
image_array = np.array(image)

print("图片尺寸：", image.size)
print("数组形状：", image_array.shape)
print("数组数据类型：", image_array.dtype)

# 查看一个像素
print("左上角像素 RGB 值：", image_array[0, 0])
