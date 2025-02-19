import os
import numpy as np
import open3d as o3d
from natsort import natsorted
import cv2
import pickle


from lib.camera_transf import CamTransfRt
from lib.camera_info import AZURE_KINECT
from lib.depth import undistort_img, viz_depth
from lib.pcl import depth_to_pcl
from lib.viz_pcl import visualize_3d_data, get_color_ls
from lib.camera_depth_rec import DEPTH_RECTIFY
from lib.viz_img import colorize_depth

def check_depth_align(
    depth_dir_ls,
    rgb_E_ls,
    depth_K_ls,
    depth_dist_ls,
    depth_E_ls,
    rgb_K_ls,
    rgb_dist_ls,
    depth_rectify_ls,
):
    p_ls = natsorted(os.listdir(depth_dir_ls[0]))
    for p in p_ls:
        pcl_np_ls = []
        for i in range(len(depth_dir_ls)):
            depth_p_i = os.path.join(depth_dir_ls[i], p)
            depth_i = cv2.imread(depth_p_i, -1)

            depth_i = depth_i.astype(np.float32)
            UU, VV = np.meshgrid(np.arange(depth_i.shape[1]), np.arange(depth_i.shape[0]))
            UU = UU.astype(np.float32)
            VV = VV.astype(np.float32)
            mask = depth_i > 0
            depth_i[mask] = \
                depth_rectify_ls[i][0] * depth_i[mask] ** 2 + \
                depth_rectify_ls[i][1] * depth_i[mask] + \
                depth_rectify_ls[i][2] * UU[mask] ** 2 + \
                depth_rectify_ls[i][3] * VV[mask] ** 2 + \
                depth_rectify_ls[i][4] * UU[mask] + \
                depth_rectify_ls[i][5] * VV[mask] + \
                depth_rectify_ls[i][6] + depth_i[mask]
            
            pcl_np_i = depth_to_pcl(depth_i, depth_K_ls[i], min_depth=400, max_depth=1500)
            pcl_np_i = pcl_np_i @ depth_E_ls[i][:3, :3].T + depth_E_ls[i][:3, 3]
            pcl_np_i = pcl_np_i @ rgb_E_ls[i][:3, :3].T + rgb_E_ls[i][:3, 3]
            pcl_np_ls.append(pcl_np_i)

        # m, n = 0, 5
        random_color = get_color_ls(6)

        save_pkl_path = "w_rectify.pkl"
        with open(save_pkl_path, "wb") as f:
            pickle.dump(pcl_np_ls, f)
        exit()
        # visualize_3d_data(pcl_np_ls, pcls_color=random_color, frames=rgb_E_ls, frames_color=random_color)
        # visualize_3d_data([pcl_np_ls[m], pcl_np_ls[n]], pcls_color=random_color[[m, n]], frames=rgb_E_ls[[m, n]], frames_color=random_color[[m, n]])
        # exit()

        

if __name__ == "__main__":
    depth_dir_ls = [
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-18_11-52-40.depth_origin_split_1",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000619514412/2025-02-18_11-52-40.depth_origin_split_1",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000623301312/2025-02-18_10-47-00.depth_origin_split_1",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000756301312/2025-02-18_10-47-00.depth_origin_split_1",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000757214012/2025-02-18_11-56-12.depth_origin_split_1",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/001512595012/2025-02-18_11-56-12.depth_origin_split_1",
    ]

    rgb_Erq_ls = np.array([
        [-0.0414, -0.4195, -0.3100,  0.8522],
        [ 0.0193, -0.3098, -0.1683,  0.9359],
        [-0.0316, -0.2729, -0.1819,  0.9447],
        [ 0.0497, -0.2804, -0.2185,  0.9331],
        [ 0.0086, -0.3808, -0.2762,  0.8823]
    ])
    rgb_Et_ls = np.array([
        [ 347.6060, -112.8394,  210.1160],
        [ 420.9037,  -52.6485,  114.2834],
        [ 408.8622,  -80.6919,  149.5288],
        [ 362.1079,  -65.4247,   68.1538],
        [ 393.9197, -175.1349,  158.4570]
    ])
    camTransfRt = CamTransfRt(rgb_Erq_ls, rgb_Et_ls)

    rgb_E_ls = [camTransfRt.get_n2m_Rt(0, 0)]
    for i in range(len(rgb_Erq_ls)):
        rgb_E_ls.append(camTransfRt.get_n2m_Rt(i+1, 0))
    rgb_E_ls = np.array(rgb_E_ls)

    depth_K_ls = [
        AZURE_KINECT["000050215012"]["DEPTH_NFOV_UNBINNED"]["INTRINSIC"],
        AZURE_KINECT["000619514412"]["DEPTH_NFOV_UNBINNED"]["INTRINSIC"],
        AZURE_KINECT["000623301312"]["DEPTH_NFOV_UNBINNED"]["INTRINSIC"],
        AZURE_KINECT["000756301312"]["DEPTH_NFOV_UNBINNED"]["INTRINSIC"],
        AZURE_KINECT["000757214012"]["DEPTH_NFOV_UNBINNED"]["INTRINSIC"],
        AZURE_KINECT["001512595012"]["DEPTH_NFOV_UNBINNED"]["INTRINSIC"],
    ]

    depth_dist_ls = [
        AZURE_KINECT["000050215012"]["DEPTH_NFOV_UNBINNED"]["DISTORTION"],
        AZURE_KINECT["000619514412"]["DEPTH_NFOV_UNBINNED"]["DISTORTION"],
        AZURE_KINECT["000623301312"]["DEPTH_NFOV_UNBINNED"]["DISTORTION"],
        AZURE_KINECT["000756301312"]["DEPTH_NFOV_UNBINNED"]["DISTORTION"],
        AZURE_KINECT["000757214012"]["DEPTH_NFOV_UNBINNED"]["DISTORTION"],
        AZURE_KINECT["001512595012"]["DEPTH_NFOV_UNBINNED"]["DISTORTION"],
    ]

    depth_E_ls = [
        AZURE_KINECT["000050215012"]["D2C_EXTRINSIC"],
        AZURE_KINECT["000619514412"]["D2C_EXTRINSIC"],
        AZURE_KINECT["000623301312"]["D2C_EXTRINSIC"],
        AZURE_KINECT["000756301312"]["D2C_EXTRINSIC"],
        AZURE_KINECT["000757214012"]["D2C_EXTRINSIC"],
        AZURE_KINECT["001512595012"]["D2C_EXTRINSIC"],
    ]

    rgb_K_ls = [
        AZURE_KINECT["000050215012"]["1080P"]["INTRINSIC"],
        AZURE_KINECT["000619514412"]["1080P"]["INTRINSIC"],
        AZURE_KINECT["000623301312"]["1080P"]["INTRINSIC"],
        AZURE_KINECT["000756301312"]["1080P"]["INTRINSIC"],
        AZURE_KINECT["000757214012"]["1080P"]["INTRINSIC"],
        AZURE_KINECT["001512595012"]["1080P"]["INTRINSIC"],
    ]

    rgb_dist_ls = [
        AZURE_KINECT["000050215012"]["1080P"]["DISTORTION"],
        AZURE_KINECT["000619514412"]["1080P"]["DISTORTION"],
        AZURE_KINECT["000623301312"]["1080P"]["DISTORTION"],
        AZURE_KINECT["000756301312"]["1080P"]["DISTORTION"],
        AZURE_KINECT["000757214012"]["1080P"]["DISTORTION"],
        AZURE_KINECT["001512595012"]["1080P"]["DISTORTION"],
    ]

    depth_rectify_ls = [
        DEPTH_RECTIFY["000050215012"]["DEPTH_RECTIFY"],
        DEPTH_RECTIFY["000619514412"]["DEPTH_RECTIFY"],
        DEPTH_RECTIFY["000623301312"]["DEPTH_RECTIFY"],
        DEPTH_RECTIFY["000756301312"]["DEPTH_RECTIFY"],
        DEPTH_RECTIFY["000757214012"]["DEPTH_RECTIFY"],
        DEPTH_RECTIFY["001512595012"]["DEPTH_RECTIFY"],
    ]

    check_depth_align(
        depth_dir_ls,
        rgb_E_ls,
        depth_K_ls,
        depth_dist_ls,
        depth_E_ls,
        rgb_K_ls,
        rgb_dist_ls,
        depth_rectify_ls,
    )