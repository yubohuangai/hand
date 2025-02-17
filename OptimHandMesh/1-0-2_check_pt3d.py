import pickle 
import numpy as np
import os 
import open3d as o3d
import cv2
from natsort import natsorted

from lib.pcl import depth_to_pcl
from lib.viz_pcl import visualize_3d_data


def check_pt3d(pt3d_dir, rgb_dir_ls, detection_dir_ls, cam_K_ls, cam_E_ls):
    for pt3d_p in natsorted(os.listdir(pt3d_dir)):
        pt3d_p = os.path.join(pt3d_dir, pt3d_p)
        with open(pt3d_p, "rb") as f:
            pt3d = pickle.load(f)
        pt3d = pt3d.reshape(-1, 3)

        pt3d_cam_ls = []
        pt2d_cam_ls = []
        for i in range(cam_E_ls.shape[0]):
            cam_0_to_i = np.linalg.inv(cam_E_ls[i])
            pt3d_cam = pt3d @ cam_0_to_i[:3, :3].T + cam_0_to_i[:3, 3]
            pt2d_cam = pt3d_cam @ cam_K_ls[i].T
            pt2d_cam = pt2d_cam[..., :2] / pt2d_cam[..., 2:3]
            pt3d_cam_ls.append(pt3d_cam)
            pt2d_cam_ls.append(pt2d_cam)
        pt3d_cam_ls = np.array(pt3d_cam_ls)
        pt2d_cam_ls = np.array(pt2d_cam_ls)

        visualize_3d_data([pt3d], frames=cam_E_ls)

        for i in range(pt2d_cam_ls.shape[0]):
            pt2d_cam = pt2d_cam_ls[i]
            rgb_p = os.path.basename(pt3d_p).replace(".pkl", ".png")
            rgb_p = os.path.join(rgb_dir_ls[i], rgb_p)
            rgb = cv2.imread(rgb_p)
            for pt2d in pt2d_cam:
                rgb = cv2.circle(rgb, (int(pt2d[0]), int(pt2d[1])), 5, (0, 0, 255), -1)
            
            detection_p = os.path.join(detection_dir_ls[i], os.path.basename(pt3d_p))
            with open(detection_p, "rb") as f:
                detection = pickle.load(f)
            detect_2d = detection['kpts_2d']
            for pt2d in detect_2d:
                rgb = cv2.circle(rgb, (int(pt2d[0]), int(pt2d[1])), 5, (0, 255, 0), -1)
            cv2.imshow("rgb", rgb)
            cv2.waitKey(0)
        exit()

        
if __name__ == "__main__":
    rgb_dir_ls = [
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000050215012/2025-02-15_10-18-14.png_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000619514412/2025-02-15_10-18-14.png_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000623301312/2025-02-15_09-12-37.png_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000756301312/2025-02-15_09-12-37.png_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000757214012/2025-02-15_10-21-47.png_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/001512595012/2025-02-15_10-21-47.png_split_1",
    ]
    detection_dir_ls = [
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000050215012/2025-02-15_10-18-14.HandDetect_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000619514412/2025-02-15_10-18-14.HandDetect_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000623301312/2025-02-15_09-12-37.HandDetect_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000756301312/2025-02-15_09-12-37.HandDetect_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000757214012/2025-02-15_10-21-47.HandDetect_split_1",
        r"/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/001512595012/2025-02-15_10-21-47.HandDetect_split_1",
    ]
    pt3d_dir = "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/trianglulation_pt3d"

    SCLAE = 2

    from lib.camera_info import AZURE_KINECT
    cam_K_ls = []
    for dir_p in rgb_dir_ls:
        cam_name = dir_p.split("/")[-2]
        cam_K_ls.append(AZURE_KINECT[cam_name]["1080P"]["INTRINSIC"])
    cam_K_ls = np.array(cam_K_ls)


    from lib.camera_transf import CamTransfRt
    rotquat = np.array([
        [-0.0413, -0.4194, -0.3103,  0.8525],
        [ 0.0191, -0.3091, -0.1684,  0.9360],
        [-0.0317, -0.2729, -0.1819,  0.9442],
        [ 0.0496, -0.2807, -0.2183,  0.9330],
        [ 0.0084, -0.3816, -0.2760,  0.8827]
    ])
    trans = np.array([
        [ 347.2047, -112.5729,  209.7078],
        [ 419.7766,  -52.7230,  113.7169],
        [ 408.4117,  -80.6736,  149.6292],
        [ 361.8406,  -65.4153,   68.1046],
        [ 394.1221, -175.1609,  158.9849]
    ])
    cam_Rt = CamTransfRt(rotquat, trans)

    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(i+1, 0))
    cam_E_ls = np.array(cam_E_ls)

    check_pt3d(pt3d_dir, rgb_dir_ls, detection_dir_ls, cam_K_ls, cam_E_ls)