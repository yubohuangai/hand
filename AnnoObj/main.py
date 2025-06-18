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
import trimesh
import json
import open3d as o3d
from copy import deepcopy   

from lib.camera_transf import CamTransfRt
from lib.pyrender import RGBRenderer


class PoseAnnotator(QMainWindow):
    def __init__(self, image_paths, pointcloud_path, mesh_path, intrinsics, extrinsics, 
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
        json_data = json.load(open(pointcloud_path, "r"))
        self.points_3d = np.array(json_data["pcd"])
        self.mesh = trimesh.load(mesh_path)

        # pcd_o3d = o3d.geometry.PointCloud()
        # pcd_o3d.points = o3d.utility.Vector3dVector(self.points_3d)
        # vert_o3d = o3d.geometry.TriangleMesh()
        # vert_o3d.vertices = o3d.utility.Vector3dVector(self.vert)
        # vert_o3d.triangles = o3d.utility.Vector3iVector(self.face)
        # o3d.visualization.draw_geometries([pcd_o3d, vert_o3d])
        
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
        print(self.cam2desk @ self.obj_transform)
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

        # 添加渲染按钮
        render_button = QPushButton("渲染Mesh")
        render_button.clicked.connect(self.render_mesh)
        control_panel.addWidget(render_button)
        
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

    def render_mesh(self):
        """渲染mesh到图像上"""
        self.tx = self.tx_spinbox.value()
        self.ty = self.ty_spinbox.value()
        self.tz = self.tz_spinbox.value()
        self.rx = self.rx_spinbox.value()
        self.ry = self.ry_spinbox.value()
        self.rz = self.rz_spinbox.value()
        self.obj_transform = self.get_object_transform()


        transform_rt = self.cam2desk @ self.obj_transform
        # vert = self.vert @ transform_rt[:3, :3].T + transform_rt[:3, 3]
        for i in range(6):
            rt = self.extrinsics[i] @ transform_rt
            i_mesh = deepcopy(self.mesh)
            i_mesh.apply_transform(rt)
            renderer = RGBRenderer(resolution=(1920, 1080), intrinsic_matrix=self.intrinsics[i])
            rgb_image, depth = renderer.get_rgb_img_for_textured_mesh(i_mesh)
            img_copy = self.images[i].copy()
            img_copy[depth > 0] = np.clip(img_copy[depth > 0] * 0.3 + rgb_image[depth > 0] * 1, 0, 255).astype(np.uint8)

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
    split_name_ls = [x for x in split_name_ls if '.DS_Store' not in x]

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
        obj_pcd_name = obj_pcd_name + "_fps_2048.json"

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

        asset_dir = "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/assets/textured_simplified"
        pointcloud_path = os.path.join(asset_dir, obj_pcd_name)
        mesh_path = os.path.join(asset_dir, obj_pcd_name.replace("_fps_2048.json", ".obj"))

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

        window = PoseAnnotator(image_paths, pointcloud_path, mesh_path, intrinsics, extrinsics, initial_translation, initial_rotation)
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
"split_0_cylinder_0":
[[-9.90668883e-01, -1.35024420e-01, -1.85356334e-02, -1.45121981e+01],
 [-1.36473841e-02,  2.33595433e-01, -9.72238100e-01,  7.14459212e+01],
 [ 1.35605725e-01, -9.62913070e-01, -2.33258457e-01,  5.55495815e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_1_cylinder_1":
[[ 9.44688332e-01, -3.26380633e-01,  3.22434299e-02, -1.66554087e+01],
 [ 6.39334232e-02,  2.79688967e-01,  9.57959602e-01,  6.32798073e+01],
 [-3.21677593e-01, -9.02911825e-01,  2.85085535e-01,  5.65330510e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_2_cylinder_2":
[[-7.29688336e-01,  6.83729341e-01,  8.31384533e-03, -1.42170801e+01],
 [-2.05260991e-01, -2.30623773e-01,  9.51146992e-01,  6.52220682e+01],
 [ 6.52244477e-01,  6.92334358e-01,  3.08626439e-01,  5.78456140e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_3_juice":
[[ 6.78246186e-01, -7.33420893e-01,  4.55621002e-02, -6.72493425e+00],
 [-1.48906738e-01, -1.97892037e-01, -9.68847524e-01,  2.17357033e+01],
 [ 7.19589393e-01,  6.50332634e-01, -2.43430832e-01,  5.47234292e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_4_tenderflake":
[[-2.29896639e-02,  5.71940575e-01, -8.19972837e-01, -1.77850156e+01],
 [ 9.52921650e-01,  2.60581170e-01,  1.55041228e-01,  7.93428159e+01],
 [ 3.02343850e-01, -7.77805524e-01, -5.51005230e-01,  5.56458997e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_5_mustard":
[[-9.59005589e-01, -2.83358424e-01,  4.03532850e-03, -1.20213470e+01],
 [-8.10595306e-02,  2.60639674e-01, -9.62027189e-01,  5.75337769e+01],
 [ 2.71546741e-01, -9.22916553e-01, -2.72923805e-01,  5.53434771e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_6_shampool":
[[-6.31225232e-01,  7.74608623e-01, -3.91942405e-02, -1.91398197e+01],
 [ 2.64928723e-01,  1.67843319e-01, -9.49547994e-01,  3.83974933e+01],
 [-7.28949572e-01, -6.09762332e-01, -3.11163011e-01,  5.44941833e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_7_tablesalt":
[[ 9.93900142e-01, -1.10259844e-01,  2.29658063e-03, -1.96583027e+00],
 [-2.37287791e-02, -2.34138865e-01, -9.71913544e-01,  6.61725761e+01],
 [ 1.07700754e-01,  9.65930514e-01, -2.35326983e-01,  5.19889909e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_8_cheezit":
[[ 8.85567583e-01,  4.64049973e-01, -2.06803989e-02, -1.57230638e+01],
 [-8.87083668e-02,  2.12652107e-01,  9.73092959e-01,  5.14527739e+01],
 [ 4.55961492e-01, -8.59905055e-01,  2.29482927e-01,  5.50222498e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_9_drill":
[[-8.07665031e-01,  5.87259182e-01, -5.29513996e-02, -1.33166518e+01],
 [ 1.86817404e-01,  1.69684118e-01, -9.67629349e-01,  1.45894396e+01],
 [-5.59264208e-01, -7.91412632e-01, -2.46758165e-01,  5.41897610e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_10_hungryjack":
[[ 9.81195678e-01,  1.92579519e-01, -1.29680609e-02, -3.34802600e+01],
 [ 4.80880475e-02, -3.08971381e-01, -9.49854845e-01,  3.15735171e+01],
 [-1.86929349e-01,  9.31369859e-01, -3.12422156e-01,  5.84347227e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
"split_11_tide":
[[-9.25396692e-01, -3.78290071e-01, -2.31858832e-02,  8.55367578e-01],
 [-7.90864675e-02,  2.52571904e-01, -9.64340585e-01,  4.07454111e+01],
 [ 3.70656571e-01, -8.90563897e-01, -2.63646830e-01,  5.69754728e+02],
 [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
}