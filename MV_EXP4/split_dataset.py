import os
import random
import shutil

# 原始数据路径（你的 Bicycle annotated 目录）
DATASET_DIR = r"D:\dataset_bicycle\dataset\Bicycle annotated"

# YOLO 数据集路径
YOLO_DIR = r"D:\bicycle_yolo"

# 划分比例
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
TEST_RATIO = 0.1

# 创建目录
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(YOLO_DIR, "images", split), exist_ok=True)
    os.makedirs(os.path.join(YOLO_DIR, "labels", split), exist_ok=True)

# 获取所有图片
images = [f for f in os.listdir(DATASET_DIR) if f.endswith(".jpg")]
random.shuffle(images)

total = len(images)
train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

splits = {
    "train": images[:train_end],
    "val": images[train_end:val_end],
    "test": images[val_end:]
}

for split, files in splits.items():
    for img in files:
        xml = img.replace(".jpg", ".xml")
        xml_path = os.path.join(DATASET_DIR, xml)
        # 如果没有对应 XML，跳过该图片
        if not os.path.exists(xml_path):
            print(f"跳过无标注图片: {img}")
            continue

        shutil.copy(
            os.path.join(DATASET_DIR, img),
            os.path.join(YOLO_DIR, "images", split, img)
        )
        shutil.copy(
            xml_path,
            os.path.join(YOLO_DIR, "labels", split, xml)
        )

print("数据集划分完成！")
