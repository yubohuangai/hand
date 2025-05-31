import os
import open3d as o3d
import numpy as np
import cv2
from natsort import natsorted


def downsample_pcd_using_fps(pcd_np, num_points):
    """
    Downsample a point cloud using FPS.
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcd_np)
    pcd_down = pcd.farthest_point_down_sample(num_points)
    pcd_down_np = np.asarray(pcd_down.points)
    return pcd_down_np


if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-2_object_mesh"
    obj_name = "drill"
    num_points = 2048

    save_name = f"fps_{num_points}.npy"
    mesh_path = f"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-2_object_mesh/{obj_name}"
    obj_path = os.path.join(mesh_path, "textured_mesh.obj")
    save_path = os.path.join(mesh_path, save_name)

    mesh = o3d.io.read_triangle_mesh(obj_path)
    pcd_np = np.asarray(mesh.vertices)
    pcd_down_np = downsample_pcd_using_fps(pcd_np, num_points)
    np.save(save_path, pcd_down_np)
