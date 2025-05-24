import sys
import numpy as np
import cv2
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QDoubleSpinBox, QGridLayout,
                             QPushButton)  # 添加 QPushButton

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
import scipy.spatial.transform as spt
import natsort
import glob
import os

from lib.camera_transf import CamTransfRt

class PoseAnnotator(QMainWindow):
    def __init__(self, image_paths, pointcloud_path, intrinsics, extrinsics, 
                 initial_translation, initial_rotation):
        """
        Args:
            image_paths: 6个相机图像的路径列表
            pointcloud_path: 点云文件路径
            intrinsics: 形状为(6,3,3)的numpy数组，包含6个相机的内参矩阵
            extrinsics: 形状为(6,4,4)的numpy数组，包含6个相机相对于第一个相机的外参矩阵
                       第一个相机的外参是单位矩阵
            initial_translation: 长度为3的数组 [tx, ty, tz]，物体的初始平移（相对于第一个相机）
            initial_rotation: 长度为3的数组 [rx, ry, rz]，物体的初始欧拉角（度数，相对于第一个相机）
        """
        super().__init__()
        self.setWindowTitle("6D Pose Annotator")
        
        # 加载点云数据
        self.points_3d = np.load(pointcloud_path) * 1000
        
        # 加载图像
        self.images = []
        for path in image_paths:
            img = cv2.imread(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.images.append(img)

        # 保存相机参数
        self.intrinsics = intrinsics  # (6,3,3)
        self.extrinsics = extrinsics  # (6,4,4)

        # 初始化物体姿态参数（相对于第一个相机的坐标系）
        self.cam2desk = np.eye(4)
        self.cam2desk[:3, 3] = initial_translation
        self.cam2desk[:3, :3] = spt.Rotation.from_euler('xyz', initial_rotation, degrees=True).as_matrix()
        self.tx = 0
        self.ty = 0
        self.tz = 0
        self.rx = 0
        self.ry = 0
        self.rz = 0

        # 创建UI
        self.setup_ui()

    def on_quit(self):
        # print(self.cam2desk @ self.obj_transform)
        all_poses.append(self.cam2desk @ self.obj_transform)
        QApplication.quit()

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
        
        # 创建SpinBox并设置初始值
        self.tx_spinbox = self.create_spinbox(control_panel, "TX", -1000, 1000, self.update_pose)
        self.ty_spinbox = self.create_spinbox(control_panel, "TY", -1000, 1000, self.update_pose)
        self.tz_spinbox = self.create_spinbox(control_panel, "TZ", -1000, 1000, self.update_pose)
        self.rx_spinbox = self.create_spinbox(control_panel, "RX", -180, 180, self.update_pose)
        self.ry_spinbox = self.create_spinbox(control_panel, "RY", -180, 180, self.update_pose)
        self.rz_spinbox = self.create_spinbox(control_panel, "RZ", -180, 180, self.update_pose)
        
        # 设置SpinBox的初始值
        self.tx_spinbox.setValue(121)
        self.ty_spinbox.setValue(-82)
        self.tz_spinbox.setValue(-88)
        self.rx_spinbox.setValue(62)
        self.ry_spinbox.setValue(119)
        self.rz_spinbox.setValue(-29)
        
        quit_button = QPushButton("退出并打印参数")
        quit_button.clicked.connect(self.on_quit)
        control_panel.addWidget(quit_button)
        
        # 添加所有面板到主布局
        layout.addLayout(image_grid)
        layout.addLayout(control_panel)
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
        # 从SpinBox获取当前值
        self.tx = self.tx_spinbox.value()
        self.ty = self.ty_spinbox.value()
        self.tz = self.tz_spinbox.value()
        self.rx = self.rx_spinbox.value()
        self.ry = self.ry_spinbox.value()
        self.rz = self.rz_spinbox.value()

        # 获取物体的变换矩阵（相对于第一个相机）
        self.obj_transform = self.get_object_transform()
        
        # 创建齐次坐标的点云
        
        # 更新每个视角的显示
        # 将点云从第一个相机坐标系变换到当前相机坐标系
        transform_rt = self.cam2desk @ self.obj_transform
        camera_points = self.points_3d @ transform_rt[:3, :3].T + transform_rt[:3, 3]
        for i in range(6):
            proj_points = camera_points @ self.extrinsics[i][:3, :3].T + self.extrinsics[i][:3, 3]
            proj_points = proj_points @ self.intrinsics[i].T
            proj_points = proj_points[:, :2] / proj_points[:, 2:]
            
            # 在图像上绘制点云
            img_copy = self.images[i].copy()
            for pt in proj_points:
                if 0 <= pt[0] < img_copy.shape[1] and 0 <= pt[1] < img_copy.shape[0]:
                    cv2.circle(img_copy, (int(pt[0]), int(pt[1])), 2, (0,255,0), -1)
            
            # 转换为QPixmap并显示
            h, w, c = img_copy.shape
            bytes_per_line = c * w
            qt_image = QImage(img_copy.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            self.image_labels[i].setPixmap(pixmap.scaled(480, 360, Qt.KeepAspectRatio))


    def get_object_transform(self):
        """获取物体的当前变换矩阵（4x4）"""
        rotation = spt.Rotation.from_euler('xyz', [self.rx, self.ry, self.rz], degrees=True)
        R = rotation.as_matrix()
        t = np.array([self.tx, self.ty, self.tz])
        
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = t
        return transform

def main():
    app = QApplication(sys.argv)
    
    # 示例图像路径和点云路径
    main_dir = "/Users/jun/Downloads/tmp_1st_frames/1-0_split"
    split_name_ls = natsort.natsorted(os.listdir(main_dir))
    init_pose_ = np.array([
        [-8.755475964513225184e-01, -4.831241470445243880e-01, 2.732195236968881780e-03, -1.920341620539880978e+02],
        [-1.324018400278131335e-01, 2.345004965273576880e-01, -9.630572516136681749e-01, 1.224617757624071999e+02],
        [4.646355121012184508e-01, -8.435642095720536915e-01, -2.692828721317325757e-01, 6.283129478388981397e+02]
    ])

    
    for i in range(len(split_name_ls)):
        split_name = split_name_ls[i]
        obj_pcd_name = split_name.split("_")[2:]
        if len(obj_pcd_name) == 1:
            obj_pcd_name = obj_pcd_name[0]
        else:
            obj_pcd_name = obj_pcd_name[0] + "_" + obj_pcd_name[1]
        obj_pcd_name = obj_pcd_name + "_align.obj_fps_2048.npy"

        init_pose = np.eye(4)
        init_pose[:3, :3] = init_pose_[:3, :3]
        init_pose[:3, 3] = init_pose_[:3, 3]
        # init_pose = np.linalg.inv(init_pose)
        initial_translation = init_pose[:3, 3]
        initial_rotation = spt.Rotation.from_matrix(init_pose[:3, :3]).as_rotvec()

        # image_paths = natsort.natsorted(glob.glob(os.path.join(main_dir, split_name, "k4a*", "rgb", "*.jpg")))
        # image_paths = [x for x in image_paths if "k4a" in x]
        image_paths = []
        for cam_name in natsort.natsorted(os.listdir(os.path.join(main_dir, split_name))):
            if "k4a" in cam_name:
                cam_img_ls = natsort.natsorted(os.listdir(os.path.join(main_dir, split_name, cam_name, "rgb")))
                image_paths.append(os.path.join(main_dir, split_name, cam_name, "rgb", cam_img_ls[0]))

        asset_dir = "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/assets/XElement_3D_Scanner"
        pointcloud_path = os.path.join(asset_dir, obj_pcd_name)

        cam_extr_rq = np.loadtxt("/Users/jun/Repository/Research/6-HOFE/code/DataCollection/assets/camera_extrinsic/k4a_extrinsic_rq.txt")
        cam_extr_t = np.loadtxt("/Users/jun/Repository/Research/6-HOFE/code/DataCollection/assets/camera_extrinsic/k4a_extrinsic_t.txt")
        camTransfRT = CamTransfRt(cam_extr_rq, cam_extr_t)
        extrinsics = []
        for i in range(6):
            extrinsics.append(camTransfRT.get_n2m_Rt(0, i))
        extrinsics = np.array(extrinsics)
        
        cam_intr_path = "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/assets/camera_intrinsic"
        cam_intr_p_ls = natsort.natsorted(glob.glob(os.path.join(cam_intr_path, "*.txt")))
        cam_intr_p_ls = [x for x in cam_intr_p_ls if "k4a" in x]
        cam_intr = []
        for p in cam_intr_p_ls:
            cam_intr.append(np.loadtxt(p))
        intrinsics = np.array(cam_intr)

        window = PoseAnnotator(image_paths, pointcloud_path, intrinsics, extrinsics, initial_translation, initial_rotation)
        window.resize(800, 600)
        window.show()
        
        app.exec()


    print("{")
    for i in range(len(split_name_ls)):
        print(f"\"{split_name_ls[i]}\":")
        print(np.array2string(all_poses[i], separator=', '), end=",\n")
    print("}")


if __name__ == "__main__":
    all_poses = []
    main()

{
"split_0_cylinder_1":
[[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -5.00556958e+01],
 [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  7.85749815e+01],
 [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.37197283e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_1_cylinder_3":
[[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -6.14693289e+01],
 [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  7.30876227e+01],
 [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.51709963e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_2_cylinder_4":
[[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -5.44517601e+01],
 [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  7.63249529e+01],
 [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.49013035e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_3_tenderflake":
[[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -5.71775606e+01],
 [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  1.16119987e+02],
 [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.63363130e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_4_mustard":
[[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -4.44736530e+01],
 [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  5.74606821e+01],
 [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.64197786e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_5_shampool":
[[ 3.75267790e-01, -9.26440902e-01, -2.96873806e-02, -5.75506252e+01],
 [-2.39702151e-01, -6.60564529e-02, -9.68596626e-01,  4.21909214e+01],
 [ 8.95386489e-01,  3.70599245e-01, -2.46858736e-01,  5.51516019e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_6_tablesalt":
[[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -5.22716906e+01],
 [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  6.63551530e+01],
 [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.51987995e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_7_cheezit":
[[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -6.11546183e+01],
 [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  6.51138377e+01],
 [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.49631571e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_8_hungryjack":
[[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -4.91897749e+01],
 [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  3.64843017e+01],
 [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.46769370e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_9_drill":
[[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -6.10847499e+01],
 [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  2.02889242e+01],
 [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.30119466e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_10_tide":
[[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -6.93572323e+01],
 [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  4.49152933e+01],
 [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.44087572e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
}