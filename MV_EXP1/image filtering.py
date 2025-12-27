import numpy as np
import cv2
import matplotlib.pyplot as plt

# 1. 图像读取与灰度化
img = cv2.imread("D://HFUT_image.jpg")  # 自己拍摄的图像
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

h, w, _ = img_rgb.shape
gray = np.zeros((h, w), dtype=np.uint8)

# 手写 RGB -> Gray
for i in range(h):
    for j in range(w):
        r, g, b = img_rgb[i, j]
        gray[i, j] = int(0.299 * r + 0.587 * g + 0.114 * b)

# 2. 手写二维卷积函数
def conv2d(image, kernel):
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2

    padded = np.zeros((image.shape[0] + 2 * pad_h,
                        image.shape[1] + 2 * pad_w))
    padded[pad_h:-pad_h, pad_w:-pad_w] = image

    output = np.zeros_like(image, dtype=float)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)

    return output


# 3. Sobel 算子滤波
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])

sobel_y = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]])

gx = conv2d(gray, sobel_x)
gy = conv2d(gray, sobel_y)

sobel = np.sqrt(gx**2 + gy**2)
sobel = np.uint8(np.clip(sobel, 0, 255))

cv2.imwrite("D://myCvPictures//sobel_result.png", sobel)


# 4. 给定卷积核滤波
kernel_given = np.array([[1, 0, -1],
                          [2, 0, -2],
                          [1, 0, -1]]) 

filtered = conv2d(gray, kernel_given)
filtered = np.uint8(np.clip(filtered, 0, 255))

cv2.imwrite("D://myCvPictures//kernel_result.png", filtered)


# 5. 颜色直方图
hist_r = np.zeros(256)
hist_g = np.zeros(256)
hist_b = np.zeros(256)

for i in range(h):
    for j in range(w):
        r, g, b = img_rgb[i, j]
        hist_r[r] += 1
        hist_g[g] += 1
        hist_b[b] += 1

plt.figure(figsize=(8, 4))
plt.plot(hist_r, color='r', label='Red')
plt.plot(hist_g, color='g', label='Green')
plt.plot(hist_b, color='b', label='Blue')
plt.title("Color Histogram")
plt.xlabel("Pixel Value")
plt.ylabel("Count")
plt.legend()
plt.tight_layout()
plt.savefig("D://myCvPictures//color_histogram.png")
plt.show()


# 6. 纹理特征（GLCM）
levels = 256
glcm = np.zeros((levels, levels))

for i in range(h - 1):
    for j in range(w - 1):
        p = gray[i, j]
        q = gray[i, j + 1]
        glcm[p, q] += 1

glcm = glcm / np.sum(glcm)

contrast = 0
energy = 0
homogeneity = 0

for i in range(levels):
    for j in range(levels):
        contrast += (i - j) ** 2 * glcm[i, j]
        energy += glcm[i, j] ** 2
        homogeneity += glcm[i, j] / (1 + abs(i - j))

texture_features = np.array([contrast, energy, homogeneity])
np.save("D://texture_features.npy", texture_features)

print("纹理特征 [Contrast, Energy, Homogeneity]:")
print(texture_features)
