import os
import torch
import torch.nn as nn
import cv2
import numpy as np
import torch.optim as optim
from torchvision import datasets, transforms


# 1. 设备

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "D://mnist_cnn.pth"


# 2. CNN 模型

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 12 * 12, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# 3. 判断是否已有模型

if os.path.exists(MODEL_PATH):
    print("检测到已有模型，直接加载...")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

else:
    print("未检测到模型，开始训练...")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root='D://MNISTdata',
        train=True,
        download=True,
        transform=transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True
    )

    #  训练 
    for epoch in range(5):
        model.train()
        total_loss = 0

        for data, target in train_loader:
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    #  保存模型 
    torch.save(model.state_dict(), MODEL_PATH)
    print("模型训练完成并已保存")


# 4. 学号图片处理

def preprocess_digit(digit):
    h, w = digit.shape
    scale = 20.0 / max(h, w)
    digit = cv2.resize(digit, (int(w * scale), int(h * scale)))

    canvas = np.zeros((28, 28), dtype=np.uint8)
    h2, w2 = digit.shape
    y_offset = (28 - h2) // 2
    x_offset = (28 - w2) // 2
    canvas[y_offset:y_offset+h2, x_offset:x_offset+w2] = digit
    return canvas

img = cv2.imread("D://myid.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, binary = cv2.threshold(
    gray, 0, 255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

contours, _ = cv2.findContours(
    binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

boxes = []
digits = []

for c in contours:
    x, y, w, h = cv2.boundingRect(c)
    if w > 15 and h > 30:
        boxes.append((x, y, w, h))

boxes = sorted(boxes, key=lambda b: b[0])

for (x, y, w, h) in boxes:
    digit = binary[y:y+h, x:x+w]
    digit = preprocess_digit(digit)
    digits.append(digit)


# 5. 学号识别

model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

student_id = ""

for d in digits:
    d = transform(d).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(d)
        pred = output.argmax(dim=1).item()
        student_id += str(pred)

print("识别到的学号为：", student_id)
