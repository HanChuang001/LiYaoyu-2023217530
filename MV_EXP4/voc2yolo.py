import os
import xml.etree.ElementTree as ET

# 类别定义（只有一个）
CLASSES = ["Bicycle"]

YOLO_DIR = r"D:\bicycle_yolo"

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0 * dw
    y = (box[2] + box[3]) / 2.0 * dh
    w = (box[1] - box[0]) * dw
    h = (box[3] - box[2]) * dh
    return x, y, w, h

def convert_annotation(split):
    label_dir = os.path.join(YOLO_DIR, "labels", split)
    image_dir = os.path.join(YOLO_DIR, "images", split)

    for file in os.listdir(label_dir):
        if not file.endswith(".xml"):
            continue

        xml_path = os.path.join(label_dir, file)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        size = root.find("size")
        w = int(size.find("width").text)
        h = int(size.find("height").text)

        yolo_txt = xml_path.replace(".xml", ".txt")

        with open(yolo_txt, "w") as out:
            for obj in root.iter("object"):
                cls = obj.find("name").text
                if cls not in CLASSES:
                    continue

                cls_id = CLASSES.index(cls)
                xmlbox = obj.find("bndbox")

                box = (
                    float(xmlbox.find("xmin").text),
                    float(xmlbox.find("xmax").text),
                    float(xmlbox.find("ymin").text),
                    float(xmlbox.find("ymax").text)
                )

                bb = convert((w, h), box)
                out.write(f"{cls_id} {' '.join(map(str, bb))}\n")

        os.remove(xml_path)  # 删除 xml，YOLO 不需要

for split in ["train", "val", "test"]:
    convert_annotation(split)

print("VOC 转 YOLO 完成！")
