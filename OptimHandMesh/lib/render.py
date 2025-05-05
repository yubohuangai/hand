
import os
os.environ["PYOPENGL_PLATFORM"] = "egl"  # Set the PyOpenGL platform to EGL


import numpy as np
import pyrender
import trimesh
import matplotlib.pyplot as plt
import cv2


class RGBRenderer:
    def __init__(self, resolution, intrinsic_matrix):
        self.width, self.height = resolution
        self.intrinsic_matrix = intrinsic_matrix
        
        # 解析相机内参
        fx = intrinsic_matrix[0, 0]
        fy = intrinsic_matrix[1, 1]
        cx = intrinsic_matrix[0, 2]
        cy = intrinsic_matrix[1, 2]

        f = (fx + fy) / 2

        # 计算垂直视场角（弧度）
        fov_y_rad = 2 * np.arctan(self.height / (2 * f))
        aspect_ratio = self.width / self.height

        # 创建透视相机
        self.camera = pyrender.PerspectiveCamera(
            yfov=fov_y_rad,
            aspectRatio=aspect_ratio,
            znear=0.1,  # 近裁剪面
            zfar=2.0    # 远裁剪面（覆盖1.5米范围）
        )

        # 初始化渲染器
        self.renderer = pyrender.OffscreenRenderer(self.width, self.height)
        

    def get_rgb_img(self, vertices, faces, color=[0.2, 0.1, 0.9]):
        # 转换单位：毫米 -> 米
        v_ = vertices.copy()
        v_[:, [1, 2]] = v_[:, [1, 2]] * -1

        vertices_m = v_ / 1000.0

        # 创建带材质的网格
        material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[*color, 1.0],  # 使用传入的颜色，alpha保持1.0
            metallicFactor=0.0,
            roughnessFactor=0.4
        )
        mesh = pyrender.Mesh.from_trimesh(
            trimesh.Trimesh(vertices=vertices_m, faces=faces),
            material=material
        )

        # 构建场景
        scene = pyrender.Scene()
        scene.add(mesh)

        # 添加相机（位于原点，朝向-z方向）
        camera_pose = np.eye(4)
        scene.add(self.camera, pose=camera_pose)

        # 添加光照
        light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=5.0)
        scene.add(light, pose=camera_pose)
        # 添加点光源来模拟环境光
        # ambient_light = pyrender.PointLight(color=[0.5, 0.5, 0.5], intensity=2.0)
        # scene.add(ambient_light, pose=camera_pose)

        # 渲染图像
        color, depth = self.renderer.render(scene)

        # region [rectify principal point]
        renderer_principal_point = np.array([self.width-1, self.height-1]) / 2
        actual_principal_point = np.array([self.intrinsic_matrix[0, 2], self.intrinsic_matrix[1, 2]])

        offset = actual_principal_point - renderer_principal_point
        offset = offset.astype(np.int32)
        o_h = offset[1] - self.height
        o_w = offset[0] - self.width
        
        XX, YY = np.meshgrid(np.arange(self.width), np.arange(self.height))
        offset_XX = offset[0] + XX
        offset_YY = offset[1] + YY

        mask1 = (offset_XX >= 0)
        mask2 = (offset_XX < self.width)
        mask3 = (offset_YY >= 0)
        mask4 = (offset_YY < self.height)
        mask = mask1 & mask2 & mask3 & mask4

        XX = XX[mask]
        YY = YY[mask]
        offset_XX = offset_XX[mask]
        offset_YY = offset_YY[mask]

        new_color = np.ones_like(color) * 255
        new_color[offset_YY, offset_XX] = color[YY, XX]

        new_depth = np.zeros_like(depth)
        new_depth[offset_YY, offset_XX] = depth[YY, XX]
        # endregion
        return new_color, new_depth
    
    def get_rgb_img_for_meshes(self, vertices_ls, faces_ls, color_ls):
        # 构建场景
        scene = pyrender.Scene()
        mesh_ls = []
        for i in range(len(vertices_ls)):
            v_ = vertices_ls[i].copy()
            v_[:, [1, 2]] = v_[:, [1, 2]] * -1

            vertices_m = v_ / 1000.0

            # 创建带材质的网格
            material = pyrender.MetallicRoughnessMaterial(
                baseColorFactor=[*color_ls[i], 1.0],  # 使用传入的颜色，alpha保持1.0
                metallicFactor=0.0,
                roughnessFactor=0.4
            )
            mesh = pyrender.Mesh.from_trimesh(
                trimesh.Trimesh(vertices=vertices_m, faces=faces_ls[i]),
                material=material
            )
            mesh_ls.append(mesh)
            scene.add(mesh_ls[i])

        # 添加相机（位于原点，朝向-z方向）
        camera_pose = np.eye(4)
        scene.add(self.camera, pose=camera_pose)

        # 添加光照
        light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=5.0)
        scene.add(light, pose=camera_pose)
        # 添加点光源来模拟环境光
        # ambient_light = pyrender.PointLight(color=[0.5, 0.5, 0.5], intensity=2.0)
        # scene.add(ambient_light, pose=camera_pose)

        # 渲染图像
        color, depth = self.renderer.render(scene)

        # region [rectify principal point]
        renderer_principal_point = np.array([self.width-1, self.height-1]) / 2
        actual_principal_point = np.array([self.intrinsic_matrix[0, 2], self.intrinsic_matrix[1, 2]])

        offset = actual_principal_point - renderer_principal_point
        offset = offset.astype(np.int32)
        o_h = offset[1] - self.height
        o_w = offset[0] - self.width
        
        XX, YY = np.meshgrid(np.arange(self.width), np.arange(self.height))
        offset_XX = offset[0] + XX
        offset_YY = offset[1] + YY

        mask1 = (offset_XX >= 0)
        mask2 = (offset_XX < self.width)
        mask3 = (offset_YY >= 0)
        mask4 = (offset_YY < self.height)
        mask = mask1 & mask2 & mask3 & mask4

        XX = XX[mask]
        YY = YY[mask]
        offset_XX = offset_XX[mask]
        offset_YY = offset_YY[mask]

        new_color = np.ones_like(color) * 255
        new_color[offset_YY, offset_XX] = color[YY, XX]

        new_depth = np.zeros_like(depth)
        new_depth[offset_YY, offset_XX] = depth[YY, XX]
        # endregion
        return new_color, new_depth
    
    def release(self):
        self.renderer.delete()

# 使用示例
if __name__ == "__main__":
    # 初始化相机参数
    intrinsic_matrix = np.array([
        [908.92510986,   0.,         961.83227539],
        [  0.,         908.67651367, 546.79699707],
        [  0.,           0.,           1.        ]
    ])
    renderer = RGBRenderer(resolution=(1920, 1080), intrinsic_matrix=intrinsic_matrix)

    # 生成随机立方体（在1500mm范围内）
    def generate_random_cube():
        # 基础立方体（边长500mm）
        vertices = np.array([
            [-250, -250, -250], [250, -250, -250],
            [250, 250, -250], [-250, 250, -250],
            [-250, -250, 250], [250, -250, 250],
            [250, 250, 250], [-250, 250, 250]
        ])

        # 随机位移（球坐标系）
        r = np.random.uniform(0, 1500 - 250*np.sqrt(3))  # 保证顶点不超过1500mm
        theta = np.random.uniform(0, 2*np.pi)
        phi = np.random.uniform(0, np.pi)
        
        # 转换为笛卡尔坐标（z轴负方向）
        x = r * np.sin(phi) * np.cos(theta)
        y = r * np.sin(phi) * np.sin(theta)
        z = -r * np.cos(phi)
        
        # 应用位移
        vertices = vertices + np.array([x, y, z])
        
        # 面片定义
        faces = np.array([
            [0,1,2], [0,2,3], [4,5,6], [4,6,7],
            [0,4,5], [0,5,1], [1,5,6], [1,6,2],
            [2,6,7], [2,7,3], [3,7,4], [3,4,0]
        ])
        return vertices, faces

    # 生成并渲染
    vertices, faces = generate_random_cube()
    rgb_image = renderer.get_rgb_img(vertices, faces)

    # 显示结果
    plt.figure(figsize=(12, 6.75))
    plt.imshow(rgb_image)
    plt.axis('off')
    plt.show()