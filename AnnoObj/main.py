import sys
import numpy as np
import cv2
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QDoubleSpinBox, QGridLayout)
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
import scipy.spatial.transform as spt
import natsort
import glob
import os

class PoseAnnotator(QMainWindow):
    def __init__(self, image_paths, pointcloud_path):
        super().__init__()
        self.setWindowTitle("6D Pose Annotator")
        
        # 加载点云数据
        self.points_3d = np.load(pointcloud_path)
        
        # 加载图像和相机参数（这里假设相机参数已知，实际使用时需要提供）
        self.images = []
        self.camera_matrices = []
        for path in image_paths:
            img = cv2.imread(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.images.append(img)
            # 示例相机内参，实际使用时需要替换为真实参数
            self.camera_matrices.append(np.array([
                [800, 0, 320],
                [0, 800, 240],
                [0, 0, 1]
            ]))

        # 初始化姿态参数
        self.tx = self.ty = self.tz = 0
        self.rx = self.ry = self.rz = 0

        # 创建UI
        self.setup_ui()

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout(central_widget)
        
        # 创建图像网格
        image_grid = QGridLayout()
        self.image_labels = []
        for i in range(6):
            label = QLabel()
            self.image_labels.append(label)
            image_grid.addWidget(label, i//2, i%2)
        
        # 创建控制面板
        control_panel = QHBoxLayout()
        
        # 创建SpinBox
        self.create_spinbox(control_panel, "TX", -1000, 1000, self.update_pose)
        self.create_spinbox(control_panel, "TY", -1000, 1000, self.update_pose)
        self.create_spinbox(control_panel, "TZ", -1000, 1000, self.update_pose)
        self.create_spinbox(control_panel, "RX", -180, 180, self.update_pose)
        self.create_spinbox(control_panel, "RY", -180, 180, self.update_pose)
        self.create_spinbox(control_panel, "RZ", -180, 180, self.update_pose)
        
        layout.addLayout(image_grid)
        layout.addLayout(control_panel)
        
        # 初始显示
        self.update_pose()

    def create_spinbox(self, layout, label, min_val, max_val, callback):
        spinbox = QDoubleSpinBox()
        spinbox.setRange(min_val, max_val)
        spinbox.setSingleStep(1.0)
        spinbox.setPrefix(f"{label}: ")
        spinbox.valueChanged.connect(callback)
        layout.addWidget(spinbox)
        return spinbox

    def update_pose(self):
        # 获取当前变换矩阵
        rotation = spt.Rotation.from_euler('xyz', [self.rx, self.ry, self.rz], degrees=True)
        R = rotation.as_matrix()
        t = np.array([self.tx, self.ty, self.tz])
        
        # 变换点云
        points = self.points_3d @ R.T + t
        
        # 更新每个视角的显示
        for i in range(6):
            # 投影点云
            proj_points = (self.camera_matrices[i] @ points.T).T
            proj_points = proj_points[:, :2] / proj_points[:, 2:]
            
            # 在图像上绘制点云
            img_copy = self.images[i].copy()
            for pt in proj_points:
                if 0 <= pt[0] < img_copy.shape[1] and 0 <= pt[1] < img_copy.shape[0]:
                    cv2.circle(img_copy, (int(pt[0]), int(pt[1])), 2, (255,0,0), -1)
            
            # 转换为QPixmap并显示
            h, w, c = img_copy.shape
            bytes_per_line = c * w
            qt_image = QImage(img_copy.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            self.image_labels[i].setPixmap(pixmap.scaled(320, 240, Qt.KeepAspectRatio))

def main():
    app = QApplication(sys.argv)
    
    # 示例图像路径和点云路径
    main_dir = "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/tools/tmp_1st_frames/1-0_split/split_0_cylinder_1"
    image_paths = natsort.natsorted(glob.glob(os.path.join(main_dir, "*", "rgb", "*.jpg")))
    image_paths = [x for x in image_paths if "k4a" in x]
    pointcloud_path = os.path.join(main_dir, "pointcloud.npy")
    
    window = PoseAnnotator(image_paths, pointcloud_path)
    window.resize(800, 600)
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()