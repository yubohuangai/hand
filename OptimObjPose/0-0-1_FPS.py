import os
import open3d as o3d
import numpy as np
import cv2
from natsort import natsorted
import glob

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
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/XElement_3D_Scanner"

    obj_name_ls = glob.glob(os.path.join(main_dir, "*.obj"))
    num_points = 2048

    for obj_p in obj_name_ls:
        obj_name = os.path.basename(obj_p)
        save_name = f"{obj_name}_fps_{num_points}.npy"
        save_path = os.path.join(main_dir, save_name)

        mesh = o3d.io.read_triangle_mesh(obj_p)
        pcd_np = np.asarray(mesh.vertices)
        pcd_down_np = downsample_pcd_using_fps(pcd_np, num_points)
        np.save(save_path, pcd_down_np)
