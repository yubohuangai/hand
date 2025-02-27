import pickle
import numpy as np
import open3d as o3d

from lib.viz_pcl import visulize_o3d, get_color_ls



if __name__ == "__main__":
    path = "w_rectify.pkl"
    with open(path, "rb") as f:
        data = pickle.load(f)

    # find plane
    o3d_pcd = o3d.geometry.PointCloud()
    o3d_pcd.points = o3d.utility.Vector3dVector(data[0])
    plane_model, inliers = o3d_pcd.segment_plane(distance_threshold=0.01, ransac_n=3, num_iterations=1000)
    
    if plane_model[2] > 0:
        plane_model = -plane_model

    
    for i, d in enumerate(data):
        s = (d * plane_model[:3]).sum(axis=-1) + plane_model[3]
        mask = s - 50 > 0
        data[i] = data[i][mask]

    visulize_o3d(
        pcls=data[1:], pcls_color=get_color_ls(len(data)),
        frames=np.eye(4),
    )
    