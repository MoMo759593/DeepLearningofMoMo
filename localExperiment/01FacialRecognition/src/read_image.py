from pathlib import Path
from PIL import Image

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 选择 Heart 类别
image_dir = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "FaceShape Dataset"
    / "training_set"
    / "Heart"
)

# 找到第一张图片
image_files = sorted(image_dir.glob("*"))

# 筛选图片文件
image_files = [
    file for file in image_files
    if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
]

if not image_files:
    raise FileNotFoundError("没有找到图片！")

# 读取图片
image_path = image_files[0]
image = Image.open(image_path)

print("图片路径：", image_path)
print("图片格式：", image.format)
print("图片尺寸：", image.size)
print("图片模式：", image.mode)

# 显示图片
image.show()
