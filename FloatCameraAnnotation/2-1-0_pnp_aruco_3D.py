import cv2
import numpy as np
import os
import natsort
import pickle
from scipy.spatial.transform import Rotation as R
import tqdm
import glob
import torch
import time
from collections import defaultdict

from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE, FISHEYE
from lib.avg_rot import average_quaternion_numpy, average_quaternion_torch, average_rt_top_ratio
from lib.rt_utils import cat_rt_torch
from lib.viz_img import draw_kpt2d
from lib.fisheye_utils import fisheye_project_points

fisheye_dist_coeffs = FISHEYE['INSTA360']['DISTORTION'].reshape(1, -1)


def pnp_solve_aruco_3D(imgdir, cam_K, aruco_pts_ori):
    img_files = natsort.natsorted(glob.glob(os.path.join(imgdir, '*.jpg')))

    aruco_2d_dir = imgdir.replace('rgb', 'aruco_2d')
    aruco_3d_save_dir = imgdir.replace('rgb', 'desk2cam_rt')
    os.makedirs(aruco_3d_save_dir, exist_ok=True)

    for i, img_file in enumerate(tqdm.tqdm(img_files)):
        name = os.path.basename(img_file).replace('.jpg', '')
        aruco_2d_file = os.path.join(aruco_2d_dir, f"{name}.pkl")
        aruco_3d_file = os.path.join(aruco_3d_save_dir, f"{name}.txt")
        if os.path.exists(aruco_2d_file):
            with open(aruco_2d_file, 'rb') as f:
                aruco_2d_data = pickle.load(f)

            aruco_2d_detected = []
            aruco_3d_ori = []
            for k, v in aruco_2d_data.items():
                if k < 72:
                    aruco_2d_detected.append(v['corner'])
                    aruco_3d_ori.append(aruco_pts_ori[k].copy())

            if len(aruco_2d_detected) > 8:
                aruco_2d_detected = np.stack(aruco_2d_detected, axis=0).reshape(-1, 1, 2)
                aruco_3d_ori = np.stack(aruco_3d_ori, axis=0).reshape(-1, 3, 1)

                if 'fisheye' in img_file:
                    ret, rvecs, tvecs = cv2.fisheye.solvePnP(aruco_3d_ori,
                                                             aruco_2d_detected,
                                                             cameraMatrix=cam_K,
                                                             distCoeffs=fisheye_dist_coeffs)
                else:
                    ret, rvecs, tvecs = cv2.solvePnP(aruco_3d_ori,
                                                     aruco_2d_detected,
                                                     cameraMatrix=cam_K,
                                                     distCoeffs=np.zeros(5))

                if ret:
                    rmat = R.from_rotvec(rvecs.reshape(-1)).as_matrix()
                    rt = np.concatenate([rmat, tvecs], axis=1)
                    rt = np.concatenate([rt, np.zeros((1, 4))], axis=0)
                    rt[-1, -1] = 1
                    np.savetxt(aruco_3d_file, rt)

                    if i == 0:
                        img = cv2.imread(img_file)
                        if 'fisheye' in img_file:
                            proj_pts = cv2.fisheye.projectPoints(aruco_3d_ori[:, None, :, 0], rvecs, tvecs, cam_K,
                                                                 fisheye_dist_coeffs)[0]
                        else:
                            proj_pts = cv2.projectPoints(aruco_3d_ori, rvecs, tvecs, cam_K, np.zeros(5))[0]
                        img = draw_kpt2d(img, proj_pts[:, 0], color=[0, 0, 255])
                        img = draw_kpt2d(img, aruco_2d_detected[:, 0], color=[0, 255, 0])
                        cv2.imwrite("tmp.jpg", img)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir", type=str, required=True)
    parser.add_argument("--k4a_extrinsic_dir", type=str, required=True)
    args = parser.parse_args()

    main_dir = args.main_dir
    k4a_extrinsic_dir = args.k4a_extrinsic_dir

    ext = 'rgb'
    # main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"
    aruco_rel_pose_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-1_aruco_reletive_pose"

    cam_rgb_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, '1-0_split', f"*/*/{ext}")))
    if len(cam_rgb_dir_ls) == 0:
        raise ValueError(f'No data found in {os.path.join(main_dir, "1-0_split", f"*/*/{ext}")}')

    aruco_rel_p_ls = natsort.natsorted(glob.glob(os.path.join(aruco_rel_pose_path, '*.txt')))
    aruco_rel_rt = np.stack([np.loadtxt(x) for x in aruco_rel_p_ls], axis=0)

    aruco_pts_ori = np.array([
        [-0.5, 0.5, 0],
        [0.5, 0.5, 0],
        [0.5, -0.5, 0],
        [-0.5, -0.5, 0],
    ])[None].repeat(72, axis=0)
    aruco_pts_ori[:72] *= 45

    aruco_pts_ori = np.einsum('nij,nkj->nki', aruco_rel_rt[:, :3, :3], aruco_pts_ori)
    aruco_pts_ori = aruco_pts_ori + aruco_rel_rt[:, :3, 3][:, None]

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

    k4a_rgb_dir_ls = []
    k4a_cam_K_ls = []
    other_rgb_dir_ls = []
    other_cam_K_ls = []
    fisheye_rgb_dir_ls = []
    fisheye_cam_K_ls = []
    for dir_p, cam_K in zip(cam_rgb_dir_ls, cam_K_ls):
        if 'k4a' in dir_p:
            k4a_rgb_dir_ls.append(dir_p)
            k4a_cam_K_ls.append(cam_K)
        elif 'fisheye' in dir_p:
            fisheye_rgb_dir_ls.append(dir_p)
            fisheye_cam_K_ls.append(cam_K)
        else:
            other_rgb_dir_ls.append(dir_p)
            other_cam_K_ls.append(cam_K)
    k4a_cam_K_ls = np.array(k4a_cam_K_ls)
    other_cam_K_ls = np.array(other_cam_K_ls)
    fisheye_cam_K_ls = np.array(fisheye_cam_K_ls)

    from lib.camera_transf import CamTransfRt
    rotquat_p = os.path.join(k4a_extrinsic_dir, 'k4a_extrinsic_rq.txt')
    trans_p = os.path.join(k4a_extrinsic_dir, 'k4a_extrinsic_t.txt')
    rotquat = np.loadtxt(rotquat_p)
    trans = np.loadtxt(trans_p)
    # rotquat = np.array([[-0.1284, -0.4827, -0.2540, 0.8278], [0.1508, -0.2592, -0.1102, 0.9482],
    #                     [-0.1564, -0.3909, -0.2162, 0.8795], [0.1008, -0.1770, -0.0905, 0.9752],
    #                     [-0.0806, -0.4401, -0.2059, 0.8684]])
    # trans = np.array([[348.8903, -251.5074, 131.1548], [257.8759, 52.3483, 244.1363], [389.3562, -211.5960, 120.3267],
    #                   [296.0640, 77.5711, 114.7320], [268.0904, -203.9328, 71.7604]])

    cam_Rt = CamTransfRt(rotquat, trans)

    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i + 1))
    cam_E_ls = np.array(cam_E_ls)

    # for k4a_rgb_dir, k4a_cam_K in zip(k4a_rgb_dir_ls, k4a_cam_K_ls):
    #     pnp_solve_aruco_3D(k4a_rgb_dir, k4a_cam_K, aruco_pts_ori)

    # for other_rgb_dir, other_cam_K in zip(other_rgb_dir_ls, other_cam_K_ls):
    #     pnp_solve_aruco_3D(other_rgb_dir, other_cam_K, aruco_pts_ori)

    for fisheye_rgb_dir, fisheye_cam_K in zip(fisheye_rgb_dir_ls, fisheye_cam_K_ls):
        pnp_solve_aruco_3D(fisheye_rgb_dir, fisheye_cam_K, aruco_pts_ori)
