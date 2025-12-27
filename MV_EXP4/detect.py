from ultralytics import YOLO
import cv2
import os

# 1. 加载训练好的模型
model_path = r"D:\bicycle_yolo\runs\detect\train\weights\best.pt"
model = YOLO(model_path)
# yolo detect train model=yolo11n.pt data=bicycle.yaml epochs=50 imgsz=640 batch=4 device=cpu
# 2. 输入图片路径
image_path = r"D:\mybike1.jpg"
assert os.path.exists(image_path), "图片路径不存在"

# 3. 目标检测

results = model.predict(
    source=image_path,
    conf=0.1,
    save=False,
    imgsz=640
)

# 4. 读取原图

img = cv2.imread(image_path)

for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"Bicycle {conf:.2f}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

# 5. 保存检测结果
save_dir = r"D:\bicycle_yolo\predict"
os.makedirs(save_dir, exist_ok=True)

save_path = os.path.join(save_dir, os.path.basename(image_path))
cv2.imwrite(save_path, img)

print(f"检测结果已保存到：{save_path}")


# 6. 缩放后显示

max_width = 1000  # 显示窗口最大宽度
h, w = img.shape[:2]

if w > max_width:
    scale = max_width / w
    img_show = cv2.resize(img, (int(w * scale), int(h * scale)))
else:
    img_show = img

cv2.imshow("Bicycle Detection", img_show)
cv2.waitKey(0)
cv2.destroyAllWindows()



