import cv2
import numpy as np
import os
import natsort
import pickle
from scipy.spatial.transform import Rotation as R
import tqdm
import glob
import torch
from collections import defaultdict

from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE, FISHEYE
from lib.avg_rot import average_quaternion_numpy


def optim_float_camera(
    k4a_rgb_dir_ls,
    k4a_aruco_pose_dir_ls,
    other_rgb_dir_ls,
    other_aruco_pose_dir_ls,
    fisheye_rgb_dir_ls,
    fisheye_aruco_pose_dir_ls,
    cam_K_ls, 
    cam_E_ls, 
    aruco_pts_ori, 
    init_rel_aruco_pose,
    key_aruco_id=18,
):
    name_ls = os.listdir(k4a_rgb_dir_ls[0])

    float_cam_num = len(other_rgb_dir_ls) + len(fisheye_rgb_dir_ls)
    float_cam_pose_rq = torch.zeros((float_cam_num, 4))
    float_cam_pose_t = torch.zeros((float_cam_num, 3))

    fixed_cam_num = len(k4a_rgb_dir_ls)
    fixed_cam_pose_rq = torch.zeros((fixed_cam_num, 4))
    fixed_cam_pose_t = torch.zeros((fixed_cam_num, 3))

    for name in name_ls:
        rq_ls = []
        t_ls = []
        for i, k4a_rgb_dir in enumerate(k4a_rgb_dir_ls):
            pose_p = os.path.join(k4a_rgb_dir, name)
            if os.path.exists(pose_p):
                with open(pose_p, 'rb') as f:
                    pose_dt = pickle.load(f)
                if len(pose_dt) == 0:
                    continue

                rvecs = pose_dt['rvecs']
                rquat = R.from_rotvec(rvecs).as_quat()
                tvecs = pose_dt['tvecs']
                rq_ls.append(rquat)
                t_ls.append(tvecs)

        rq_ls = np.array(rq_ls)
        t_ls = np.array(t_ls)
        fixed_cam_pose_rq[i] = rq_ls.mean(axis=0)
        fixed_cam_pose_t[i] = t_ls.mean(axis=0)


if __name__ == "__main__":
    ext = '.rgb.sync*.split_0_cheezit'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices"
    cam_rgb_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))

    k4a_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'k4a' in x]
    other_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'k4a' not in x and 'fisheye' not in x]
    fisheye_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'fisheye' in x]
    
    k4a_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in k4a_rgb_dir_ls]
    other_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in other_rgb_dir_ls]
    fisheye_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in fisheye_rgb_dir_ls]
    

    cam_K_ls = []
    for dir_p in cam_rgb_dir_ls:
        camera_name = dir_p.split('/')[-2]
        head = camera_name.split('_')[0]
        camera_id = camera_name.split('_')[-1]
        if head == 'k4a':
            if camera_id in AZURE_KINECT:
                cam_K_ls.append(AZURE_KINECT[camera_id]["1080P"]["INTRINSIC"])

        elif head == 'realsense':
            if camera_id in REALSENSE:
                cam_K_ls.append(REALSENSE[camera_id]["1080P"]["INTRINSIC"])

        elif head == 'smartphone':
            if camera_id in SMART_PHONE:
                cam_K_ls.append(SMART_PHONE[camera_id]["1080P"]["INTRINSIC"])

        elif head == 'fisheye':
            if camera_id in FISHEYE:
                cam_K_ls.append(FISHEYE[camera_id]["INTRINSIC"])

        else:
            raise ValueError(f"Camera {camera_name} not found in AZURE_KINECT, REALSENSE, or SMART_PHONE")
    cam_K_ls = np.array(cam_K_ls)


    from lib.camera_transf import CamTransfRt
    rotquat = np.array([
        [-0.0413, -0.4191, -0.3101,  0.8522],
        [ 0.0193, -0.3091, -0.1686,  0.9360],
        [-0.0317, -0.2735, -0.1822,  0.9443],
        [ 0.0497, -0.2800, -0.2184,  0.9331],
        [ 0.0069, -0.3920, -0.2890,  0.8735]
    ])
    trans = np.array([
        [ 348.0091, -112.8366,  209.8444],
        [ 420.4649,  -52.6784,  113.7519],
        [ 409.5848,  -81.0805,  149.9245],
        [ 361.6638,  -65.3563,   67.9880],
        [ 388.9386, -187.1501,  169.3219]
    ])

    cam_Rt = CamTransfRt(rotquat, trans)

    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    cam_E_ls = np.array(cam_E_ls)


    aruco_pts_ori = np.array([
        [-0.5, 0.5, 0],
        [0.5, 0.5, 0],
        [0.5, -0.5, 0],
        [-0.5, -0.5, 0],
    ])[None].repeat(84, axis=0)
    aruco_pts_ori[:72] *= 45
    aruco_pts_ori[72:] *= 90
    

    with open(os.path.join(main_dir, 'aruco_relative_pose_mean.pkl'), 'rb') as f:
        mean_rel_pose_dt = pickle.load(f)

    init_rel_aruco_pose = np.zeros((84, 4, 4))
    for i, aruco_id in enumerate(mean_rel_pose_dt):
        init_rel_aruco_pose[i] = mean_rel_pose_dt[aruco_id]

    
    k4a_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'k4a' in x]
    other_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'k4a' not in x and 'fisheye' not in x]
    fisheye_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'fisheye' in x]
    
    k4a_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in k4a_rgb_dir_ls]
    other_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in other_rgb_dir_ls]
    fisheye_aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in fisheye_rgb_dir_ls]
    optim_float_camera(
        other_rgb_dir_ls,
        other_aruco_pose_dir_ls,
        fisheye_rgb_dir_ls,
        fisheye_aruco_pose_dir_ls,
        aruco_pts_ori, 
        init_rel_aruco_pose
    )

