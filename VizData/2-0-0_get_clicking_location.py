import cv2
import numpy as np

def mouse_callback(event, x, y, flags, param):
    # 只处理鼠标右键点击事件
    if event == cv2.EVENT_RBUTTONDOWN:
        # 将点击位置添加到点列表中
        points.append((x, y))
        # 在图像上绘制新点
        cv2.circle(img_display, (x, y), 3, (0, 255, 0), -1)
        cv2.imshow('image', img_display)

# 读取图像
img = cv2.imread('/Users/jun/Repository/Research/6-HOFE/素材/压力分布2.png')  # 请将'input.jpg'替换为你的图像文件名
if img is None:
    print("Error: Could not read the image.")
    exit()

# 创建图像的副本用于显示
img_display = img.copy()

# 创建窗口并设置鼠标回调
cv2.namedWindow('image')
cv2.setMouseCallback('image', mouse_callback)

# 存储点击的位置
points = []

print("使用说明：")
print("1. 使用鼠标右键点击图像上的位置")
print("2. 按回车键结束程序")

# 显示图像并等待用户输入
while True:
    cv2.imshow('image', img_display)
    key = cv2.waitKey(1) & 0xFF
    if key == 13:  # 按下回车键
        break

# 打印所有点击位置
print("\n记录的点击位置（x, y）：")
for i, point in enumerate(points):
    print(f"点 {i+1}: {point}")

# 清理窗口
cv2.destroyAllWindows()
