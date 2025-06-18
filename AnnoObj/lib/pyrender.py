import os

import numpy as np
import pyrender
import trimesh
import matplotlib.pyplot as plt
import cv2


def fisheye_space_to_xyz_space(points_3d, camera_matrix, dist_coeffs):
    # Extract camera parameters
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    # Normalize 3D points
    x = points_3d[:, 0] / points_3d[:, 2]
    y = points_3d[:, 1] / points_3d[:, 2]

    # Calculate radial distance
    r = np.sqrt(x**2 + y**2)

    # Calculate theta (angle)
    theta = np.arctan(r)

    # Calculate distorted radius
    theta2 = theta**2
    theta4 = theta2**2
    theta6 = theta4 * theta2
    theta8 = theta4**2

    r_d = theta * (1 + dist_coeffs[0] * theta2 + dist_coeffs[1] * theta4 +
                   dist_coeffs[2] * theta6 + dist_coeffs[3] * theta8)

    # Calculate distorted coordinates
    x_d = (r_d / r) * x
    y_d = (r_d / r) * y
    z_d = points_3d[:, 2] * 0.1

    return np.stack([x_d, y_d, z_d], axis=-1)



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
            znear=0.001,  # 近裁剪面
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

    def get_rgb_img_for_meshes_and_fisheye(self, vertices_ls, faces_ls, color_ls):
        # 构建场景
        scene = pyrender.Scene()
        mesh_ls = []
        mean1 = vertices_ls[0].mean(0)
        mean2 = vertices_ls[1].mean(0)
        mean_xyz = (mean1 + mean2) / 2
        mean_xyz[[1, 2]] = mean_xyz[[1, 2]] * -1
        for i in range(len(vertices_ls)):
            v_ = vertices_ls[i].copy()
            v_[:, [1, 2]] = v_[:, [1, 2]] * -1

            # vertices_m = v_ / 1000.0
            # mean_xyz = v_.mean(0)
            vertices_m = (v_ - mean_xyz)
            vertices_m[:, 2] = vertices_m[:, 2] / 1000
            vertices_m[:, 2] = vertices_m[:, 2] + (mean_xyz[2] / np.abs(mean_xyz[2]))
            vertices_m[:, :2] = vertices_m[:, :2] + mean_xyz[:2]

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
        # light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=0.5)
        # scene.add(light, pose=camera_pose)
        loc = [-0.5, 0.5]
        for i in loc:
            for j in loc:
                loc_ij = np.array([i, j, 0])
                light2 = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=0.8)
                light_pose = np.eye(4)
                light_pose[:3, 3] = loc_ij
                scene.add(light2, pose=light_pose)
        

        # 渲染图像
        color, depth = self.renderer.render(scene)
        # return color, depth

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

    def get_rgb_img_for_meshes_with_fisheye(self, vertices_ls, faces_ls, color_ls, dist_coeffs):
        # 转换为fisheye空间
        vertices_ls = [fisheye_space_to_xyz_space(v, self.intrinsic_matrix, dist_coeffs) for v in vertices_ls]
        return self.get_rgb_img_for_meshes_and_fisheye(vertices_ls, faces_ls, color_ls)


    def get_rgb_img_for_textured_mesh(self, mesh: trimesh.Trimesh):
        """
        输入是一个带纹理的 trimesh.Trimesh 对象。
        """
        # 如果 mesh 没有 visual 信息，报错
        if not hasattr(mesh, 'visual') or not isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals):
            raise ValueError("输入的 mesh 没有纹理信息（TextureVisuals）。")

        # 转换单位和坐标系（Y、Z翻转）
        v_ = mesh.vertices.copy()
        v_[:, [1, 2]] = v_[:, [1, 2]] * -1
        mesh.vertices = v_ / 1000.0  # 单位：mm -> m

        # 构建场景
        scene = pyrender.Scene()
        pyrender_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)
        scene.add(pyrender_mesh)

        # 相机设置
        camera_pose = np.eye(4)
        scene.add(self.camera, pose=camera_pose)

        # 添加光照
        light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=5.0)
        scene.add(light, pose=camera_pose)

        # 渲染图像
        color, depth = self.renderer.render(scene)

        # region 校正主点位置
        renderer_principal_point = np.array([self.width-1, self.height-1]) / 2
        actual_principal_point = np.array([self.intrinsic_matrix[0, 2], self.intrinsic_matrix[1, 2]])

        offset = actual_principal_point - renderer_principal_point
        offset = offset.astype(np.int32)

        XX, YY = np.meshgrid(np.arange(self.width), np.arange(self.height))
        offset_XX = offset[0] + XX
        offset_YY = offset[1] + YY

        mask = (offset_XX >= 0) & (offset_XX < self.width) & \
            (offset_YY >= 0) & (offset_YY < self.height)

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