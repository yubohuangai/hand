import pickle 
import numpy as np
import os 
import open3d as o3d
import cv2
from natsort import natsorted

from lib.pcl import depth_to_pcl
from lib.viz_pcl import visualize_3d_data


def check_pt3d(pt3d_dir, depth_dir_ls, cam_K_ls, cam_E_ls):
    for pt3d_p in natsorted(os.listdir(pt3d_dir)):
        pt3d_p = os.path.join(pt3d_dir, pt3d_p)
        with open(pt3d_p, "rb") as f:
            pt3d = pickle.load(f)
        pt3d = pt3d.reshape(-1, 3)

        pt3d_cam_ls = []
        pt2d_cam_ls = []
        for i in range(cam_E_ls.shape[0]):
            pt3d_cam = pt3d @ cam_E_ls[i][:3, :3].T + cam_E_ls[i][:3, 3]
            pt2d_cam = pt3d_cam @ cam_K_ls[i].T
            pt2d_cam = pt2d_cam[..., :2] / pt2d_cam[..., 2:3]
            pt3d_cam_ls.append(pt3d_cam)
            pt2d_cam_ls.append(pt2d_cam)
        pt3d_cam_ls = np.array(pt3d_cam_ls)
        pt2d_cam_ls = np.array(pt2d_cam_ls)

        bbox_cam_ls = []
        for i in range(cam_E_ls.shape[0]):
            bbox = np.array([
                pt2d_cam_ls[i][:, 0].min(),
                pt2d_cam_ls[i][:, 1].min(),
                pt2d_cam_ls[i][:, 0].max(),
                pt2d_cam_ls[i][:, 1].max(),
            ])
            ct = (bbox[:2] + bbox[2:]) / 2
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            hw = max(w, h) * SCLAE
            new_bbox = np.array([ct[0] - hw/2, ct[0] + hw/2, ct[1] - hw/2, ct[1] + hw/2])
            bbox_cam_ls.append(new_bbox)
        bbox_cam_ls = np.array(bbox_cam_ls)

        pcl_ls = []
        for i in range(cam_E_ls.shape[0]):
            depth_p = os.path.join(depth_dir_ls[i], os.path.splitext(os.path.basename(pt3d_p))[0]+".png")
            depth = cv2.imread(depth_p, -1)
            bbox_i = bbox_cam_ls[i]
            pcl = depth_to_pcl(depth, cam_K_ls[i], bbox=bbox_i, min_depth=400, max_depth=1500)
            cam_E_inv = np.linalg.inv(cam_E_ls[i])
            pcl = pcl @ cam_E_inv[:3, :3].T + cam_E_inv[:3, 3]
            pcl_ls.append(pcl)

        
        cam_E_inv_ls = [np.linalg.inv(cam_E) for cam_E in cam_E_ls]
        cam_E_inv_ls = np.array(cam_E_inv_ls)

        random_color = np.random.rand(6, 3)
        visualize_3d_data([pcl_ls[0], pcl_ls[2]], pcls_color=random_color[[0, 2]], frames=cam_E_inv_ls[[0, 2]], frames_color=random_color[[0, 2]])
        exit()
        
if __name__ == "__main__":
    depth_dir_ls = [
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/000050215012/2025-02-13_11-31-12.depth",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/000619514412/2025-02-13_11-31-12.depth",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/000623301312/2025-02-13_10-25-36.depth",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/000756301312/2025-02-13_10-25-36.depth",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/000757214012/2025-02-13_11-34-45.depth",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/001512595012/2025-02-13_11-34-45.depth",
    ]
    pt3d_dir = "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/trianglulation_pt3d"

    SCLAE = 2

    from lib.camera_info import AZURE_KINECT
    cam_K_ls = []
    for dir_p in depth_dir_ls:
        cam_name = dir_p.split("/")[-2]
        cam_K_ls.append(AZURE_KINECT[cam_name]["1080P"]["INTRINSIC"])
    cam_K_ls = np.array(cam_K_ls)


    from lib.camera_transf import CamTransfRt
    rotquat = np.array([
        [-0.0411, -0.4198, -0.3099,  0.8518],
        [ 0.0203, -0.3070, -0.1679,  0.9351],
        [-0.0314, -0.2741, -0.1811,  0.9437],
        [ 0.0505, -0.2824, -0.2179,  0.9331],
        [ 0.0083, -0.3815, -0.2758,  0.8824]
    ])
    trans = np.array([
        [ 348.5165, -112.9065,  211.7710],
        [ 418.9209,  -51.1630,  112.7252],
        [ 410.1252,  -80.4089,  150.6835],
        [ 364.1458,  -64.8224,   69.5887],
        [ 394.6428, -175.4034,  159.0797]
    ])
    cam_Rt = CamTransfRt(rotquat, trans)

    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    cam_E_ls = np.array(cam_E_ls)

    check_pt3d(pt3d_dir, depth_dir_ls, cam_K_ls, cam_E_ls)