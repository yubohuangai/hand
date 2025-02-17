import os
import numpy as np
import open3d as o3d
from natsort import natsorted
import cv2


from lib.camera_transf import CamTransfRt
from lib.camera_info import AZURE_KINECT
from lib.depth import undistort_img, viz_depth
from lib.pcl import depth_to_pcl
from lib.viz_pcl import visualize_3d_data, get_color_ls


def check_depth_align(
    depth_dir_ls,
    rgb_E_ls,
    depth_K_ls,
    depth_dist_ls,
    depth_E_ls,
    rgb_K_ls,
    rgb_dist_ls,
):
    p_ls = natsorted(os.listdir(depth_dir_ls[0]))
    for p in p_ls:
        pcl_np_ls = []
        for i in range(len(depth_dir_ls)):
            depth_p_i = os.path.join(depth_dir_ls[i], p)
            depth_i = cv2.imread(depth_p_i, -1)
            depth_i = undistort_img(depth_i, depth_K_ls[i], depth_dist_ls[i], is_depth=True)
            pcl_np_i = depth_to_pcl(depth_i, depth_K_ls[i], min_depth=400, max_depth=1500)
            pcl_np_i = pcl_np_i @ depth_E_ls[i][:3, :3].T + depth_E_ls[i][:3, 3]
            pcl_np_i = pcl_np_i @ rgb_E_ls[i][:3, :3].T + rgb_E_ls[i][:3, 3]
            pcl_np_ls.append(pcl_np_i)

        # m, n = 0, 5
        random_color = get_color_ls(6)
        visualize_3d_data(pcl_np_ls, pcls_color=random_color, frames=rgb_E_ls, frames_color=random_color)
        # visualize_3d_data([pcl_np_ls[m], pcl_np_ls[n]], pcls_color=random_color[[m, n]], frames=rgb_E_ls[[m, n]], frames_color=random_color[[m, n]])
        exit()

        

if __name__ == "__main__":
    depth_dir_ls = [
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000050215012/2025-02-15_10-18-14.depth_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000619514412/2025-02-15_10-18-14.depth_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000623301312/2025-02-15_09-12-37.depth_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000756301312/2025-02-15_09-12-37.depth_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000757214012/2025-02-15_10-21-47.depth_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/001512595012/2025-02-15_10-21-47.depth_split_1",
    ]

    rgb_Erq_ls = np.array([
        [-0.0413, -0.4194, -0.3103,  0.8525],
        [ 0.0191, -0.3091, -0.1684,  0.9360],
        [-0.0317, -0.2729, -0.1819,  0.9442],
        [ 0.0496, -0.2807, -0.2183,  0.9329],
        [ 0.0084, -0.3816, -0.2760,  0.8826]
    ])
    rgb_Et_ls = np.array([
        [ 347.2177, -112.5848,  209.7173],
        [ 419.8088,  -52.7262,  113.7355],
        [ 408.4312,  -80.6760,  149.6384],
        [ 361.8613,  -65.4282,   68.1213],
        [ 394.1573, -175.1755,  159.0081]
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

    check_depth_align(
        depth_dir_ls,
        rgb_E_ls,
        depth_K_ls,
        depth_dist_ls,
        depth_E_ls,
        rgb_K_ls,
        rgb_dist_ls,
    )