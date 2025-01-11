import numpy as np
import cv2

# 假设我们有 5 张图像，每张图像有 10 个 3D-2D 点对
num_images = 5
num_points = 10

# 生成随机的 3D 点集 (objectPoints)
objectPoints = [np.random.rand(num_points, 3).astype(np.float32) for _ in range(num_images)]

# 生成随机的 2D 点集 (imagePoints)
imagePoints = [np.random.rand(num_points, 2).astype(np.float32) for _ in range(num_images)]

# 图像大小
imageSize = (640, 480)

# 初始相机内参矩阵和畸变系数
cameraMatrix = np.eye(3, dtype=np.float32)
distCoeffs = np.zeros((1, 5), dtype=np.float32)

# 进行相机标定
retval, cameraMatrix, distCoeffs, rvecs, tvecs = cv2.calibrateCamera(
    objectPoints, imagePoints, imageSize, cameraMatrix, distCoeffs
)

# 输出结果
print("Reprojection error:", retval)
print("Camera matrix:\n", cameraMatrix)
print("Distortion coefficients:\n", distCoeffs)
print("Rotation vectors:\n", rvecs)
print("Translation vectors:\n", tvecs)