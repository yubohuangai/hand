import os
import open3d as o3d
import numpy as np
import cv2
from natsort import natsorted
import glob
import trimesh
import json
from fpsample import bucket_fps_kdline_sampling

def downsample_pcd_using_fps(pcd_np, num_points):
    """
    Downsample a point cloud using FPS.
    """
    pcd_down_idx = bucket_fps_kdline_sampling(pcd_np, num_points, h=7)
    pcd_down_np = pcd_np[pcd_down_idx]
    return pcd_down_np


if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/XElement_3D_Scanner"

    obj_name_ls = glob.glob(os.path.join(main_dir, "*_align.obj"))
    num_points = 2048

    for obj_p in obj_name_ls:
        obj_name = os.path.basename(obj_p).split("_")
        if len(obj_name) == 2:
            obj_name = obj_name[0]
        else:
            obj_name = obj_name[0] + "_" + obj_name[1]
        save_name = f"{obj_name}_pcd_normal_fps_{num_points}.json"
        save_path = os.path.join(main_dir, save_name)

        mesh = trimesh.load(obj_p)
        pcd_np = mesh.vertices
        normal_np = mesh.face_normals

        print(obj_p)
        print(pcd_np.shape)
        print(pcd_np[:, 0].min(), pcd_np[:, 0].max())
        print(pcd_np[:, 1].min(), pcd_np[:, 1].max())
        print(pcd_np[:, 2].min(), pcd_np[:, 2].max())
        print('')
        pcd_down_idx = bucket_fps_kdline_sampling(pcd_np, num_points, h=7)
        pcd_down_np = pcd_np[pcd_down_idx]
        normal_down_np = normal_np[pcd_down_idx]

        save_dt = {
            "pcd": pcd_down_np.tolist(),
            "normal": normal_down_np.tolist(),
        }
        # np.save(save_path, save_dt)
        with open(save_path, "w") as f:
            json.dump(save_dt, f, indent=4)
