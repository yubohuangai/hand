import numpy as np
import pickle
import os
import open3d as o3d
from lib.viz_pcl import visulize_o3d, visualize_frame


if __name__ == "__main__":
    rel_aruco_dir = "/Users/jun/Downloads/aruco_relative_pose_mean.pkl"
    with open(rel_aruco_dir, "rb") as f:
        rel_aruco_data = pickle.load(f)

    for k, v in rel_aruco_data.items():
        print(k)
        print(v.shape)

    rel_aruco_pose = np.eye(4)[None, :, :]
    rel_aruco_pose = np.tile(rel_aruco_pose, (84, 1, 1))
    
    print(rel_aruco_data.keys())
    for i in rel_aruco_data:
        rel_aruco_pose[i] = rel_aruco_data[i]


    # o3d_ls = [visualize_frame(np.eye(4), is_show=False)]
    o3d_ls = []
    for i, rel_aruco_pose_i in enumerate(rel_aruco_pose):
        if i == 18:
            f_i = visualize_frame(rel_aruco_pose_i, is_show=False, color=[1, 0, 0], size=100)
        else:
            f_i = visualize_frame(rel_aruco_pose_i, is_show=False)
        o3d_ls.append(f_i)

    o3d.visualization.draw_geometries(o3d_ls)
    
    
    