import cv2
import numpy as np
import os
import natsort
import pickle
from scipy.spatial.transform import Rotation as R
import tqdm
import glob
import multiprocessing as mp
from collections import defaultdict
import open3d as o3d

from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE
from lib.avg_rot import average_quaternion_numpy, average_rt_top_ratio
from lib.rt_utils import cat_rt


# def viz_frames(rt_ls):
#     o3d_pts = []
#     for i in range(rt_ls.shape[0]):
#         o3d_pt3d = o3d.geometry.TriangleMesh.create_coordinate_frame(size=30, origin=[0, 0, 0])
#         o3d_pt3d.rotate(R.from_matrix(rt_ls[i][:, :3, :3]).as_matrix(), center=[0, 0, 0])
#         o3d_pt3d.translate(rt_ls[i][:, :3, 3])
#         o3d_pts.append(o3d_pt3d)
#     o3d.visualization.draw_geometries(o3d_pts)


def cal_relative_pose(aruco_pose_dir_ls, cam_E_ls, aruco_pts_ori, key_aruco_id=18, top_ratio=0.7):
    for x in aruco_pose_dir_ls:
        if 'k4a_000050215012' in x:
            k4a0_dir = x
            break
    
    pose_name_ls = natsort.natsorted(os.listdir(k4a0_dir))

    rel_pose_dt = defaultdict(list)


    for pose_name in pose_name_ls:
        for aruco_pose_dir in aruco_pose_dir_ls:
            aruco_pose_p = os.path.join(aruco_pose_dir, pose_name)
            if not os.path.exists(aruco_pose_p):
                continue

            with open(aruco_pose_p, 'rb') as f:
                aruco_data = pickle.load(f)
            
            if len(aruco_data) == 0:
                continue

            aruco_ids = list(aruco_data.keys())
            if key_aruco_id not in aruco_ids:
                continue

            key_aruco_rv = aruco_data[key_aruco_id]['rvecs'][:, 0]
            key_aruco_t = aruco_data[key_aruco_id]['tvecs'][:, 0]
            key_aruco_rt = cat_rt(key_aruco_rv, key_aruco_t, r_type='vec')

            for aruco_id in aruco_ids:
                aruco_rv = aruco_data[aruco_id]['rvecs'][:, 0]
                aruco_t = aruco_data[aruco_id]['tvecs'][:, 0]
                aruco_rt = cat_rt(aruco_rv, aruco_t, r_type='vec')
                # rel_rt = np.linalg.inv(aruco_rt) @ key_aruco_rt
                rel_rt = np.linalg.inv(key_aruco_rt) @ aruco_rt
                rel_pose_dt[aruco_id].append(rel_rt)
                # rel_pose_dt[aruco_id].append(aruco_rt)


    mean_rel_pose_dt = {}
    for aruco_id in rel_pose_dt:
        if aruco_id >= 72:
            continue
        if len(rel_pose_dt[aruco_id]) > 500:
            rel_pose_dt[aruco_id] = np.array(rel_pose_dt[aruco_id])
            rel_pose_rt = average_rt_top_ratio(rel_pose_dt[aruco_id], top_ratio=top_ratio)
            # rel_pose_rt = rel_pose_dt[aruco_id][0]
            mean_rel_pose_dt[aruco_id] = rel_pose_rt

    with open(os.path.join(main_dir, 'aruco_relative_pose_mean.pkl'), 'wb') as f:
        pickle.dump(mean_rel_pose_dt, f)

    for i in range(72):
        print(i)
        if i in mean_rel_pose_dt:
            print(mean_rel_pose_dt[i])
        else:
            print('None')
    exit()


if __name__ == "__main__":
    ext = '.rgb.sync*.split_1_drill'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices"
    cam_rgb_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
    cam_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'fisheye' not in x]
    # cam_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'smartphone' not in x]
    # cam_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'realsense' not in x]
    aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in cam_rgb_dir_ls]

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
    ])[None].repeat(72, axis=0)
    aruco_pts_ori[:72] *= 45
    # aruco_pts_ori[72:] *= 90
    
    cal_relative_pose(aruco_pose_dir_ls, cam_E_ls, aruco_pts_ori)
    