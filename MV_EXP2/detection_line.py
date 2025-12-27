import cv2
import numpy as np
import matplotlib.pyplot as plt
# 1. 读取图像
img = cv2.imread("D://myroadline.jpg")
img_copy = img.copy()
h, w, _ = img.shape

# 2. 灰度 + CLAHE + 高斯（保持不变）
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(2.0, (8, 8))
gray = clahe.apply(gray)
blur = cv2.GaussianBlur(gray, (13, 13), 0)
cv2.namedWindow("2", cv2.WINDOW_NORMAL)
cv2.imshow("2", blur)
cv2.waitKey(0)
cv2.destroyAllWindows()
# 灰度图直方图
plt.hist(blur.ravel(),256,[0,256])
plt.title('hist of gray pixel')
plt.show()

# 3. Canny（保持不变）
edges = cv2.Canny(blur, 25, 150)
cv2.namedWindow("3", cv2.WINDOW_NORMAL)
cv2.imshow("3", edges)
cv2.waitKey(0)
cv2.destroyAllWindows()
# 4. 优化ROI：缩小上方范围，减少干扰
mask = np.zeros_like(edges)
polygon = np.array([[
    (int(w * 0), int(h * 0.8)),
    (int(w * 1), int(h * 0.8)),
    (int(w * 0.52), int(h * 0.4)),  
    (int(w * 0.48), int(h * 0.4))  
]], np.int32)
cv2.fillPoly(mask, polygon, 255)
roi_edges = cv2.bitwise_and(edges, mask)
cv2.namedWindow("4", cv2.WINDOW_NORMAL)
cv2.imshow("4", roi_edges)
cv2.waitKey(0)
cv2.destroyAllWindows()
# 5. Hough参数（保持不变）
lines = cv2.HoughLinesP(
    roi_edges, 1, np.pi / 180,
    threshold=50,       
    minLineLength=50,   
    maxLineGap=150
)

left_lines = []
right_lines = []

# 6. 线段分类（保持不变）
if lines is not None:
    for l in lines:
        x1, y1, x2, y2 = l[0]
        if x2 == x1:
            continue

        slope = (y2 - y1) / (x2 - x1)
        x_mean = (x1 + x2) / 2

        if slope < -0.5 and x_mean < w/2 and y1 > h*0.3 and y2 > h*0.3:
            left_lines.append((x1, y1, x2, y2))
        elif slope > 0.4 and x_mean > w/2:
            right_lines.append((x1, y1, x2, y2))


# 7. 画线
def draw_lane(lines, image, color):
    if len(lines) < 3:
        return

    xs, ys = [], []
    y_min = h

    for x1, y1, x2, y2 in lines:
        xs.extend([x1, x2])
        ys.extend([y1, y2])
        y_min = min(y_min, y1, y2)

    k, b = np.polyfit(xs, ys, 1)

    y_bottom = int(h * 0.9)  
    y_top = max(int(y_min), int(h * 0.45))  

    x_bottom = int((y_bottom - b) / k)
    x_top = int((y_top - b) / k)

    cv2.line(image, (x_bottom, y_bottom), (x_top, y_top), color, 8)


draw_lane(left_lines, img_copy, (0, 255, 0))
draw_lane(right_lines, img_copy, (0, 255, 0))


# 8. 保存
cv2.imwrite("D://myCvPictures//lane_detection.png", img_copy)