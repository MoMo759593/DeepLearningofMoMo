from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 数据集目录
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "FaceShape Dataset"

print("项目根目录：", PROJECT_ROOT)
print("数据集目录：", DATASET_DIR)

# 检查目录是否存在
if not DATASET_DIR.exists():
    raise FileNotFoundError("没有找到数据集，请检查路径！")

# 遍历数据集
print("\n数据集内部结构：")

for item in sorted(DATASET_DIR.iterdir()):
    if item.is_dir():
        print(f"[文件夹] {item.name}")
    else:
        print(f"[文件]   {item.name}")


