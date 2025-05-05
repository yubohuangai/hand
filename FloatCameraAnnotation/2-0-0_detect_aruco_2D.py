import cv2
import numpy as np
import os
import natsort
import pickle
from scipy.spatial.transform import Rotation as R
import tqdm
import glob
import multiprocessing as mp
import pprint
from lib.ArUco_utils import detect_markers, draw_markers, estimate_aruco_pose, PREDEFINED_DICT_5X5_100
from lib.camera_info import REALSENSE, AZURE_KINECT, SMART_PHONE, FISHEYE
from lib.viz_img import draw_frame
from lib.rt_utils import cat_rt


def detect_one_aruco(args):
    rgb_path, save_dir, cam_K, idx = args
    img = cv2.imread(rgb_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, aruco_ids, rejectedImgPoints = detect_markers(gray, PREDEFINED_DICT_5X5_100)

    save_dt = {}
    if aruco_ids is not None:
        for i, corner in enumerate(corners):
            aruco_id = aruco_ids[i][0]

            if aruco_id < 72:
                physics_size = 45
            else:
                physics_size = 90
                continue

            obj_pts = np.array([
                [-physics_size / 2, physics_size / 2, 0],
                [physics_size / 2, physics_size / 2, 0],
                [physics_size / 2, -physics_size / 2, 0],
                [-physics_size / 2, -physics_size / 2, 0],
            ],
                               dtype=np.float64)

            # if 'fisheye' not in rgb_path:
            #     ret, rvecs, tvecs = cv2.solvePnP(obj_pts[:, None], corner[0][:, None], cameraMatrix=cam_K, distCoeffs=np.zeros(5))

            #     # img = draw_frame(img, cam_K, rvecs, tvecs, text=f'{aruco_id}', size=20)

            # else:
            #     ret, rvecs, tvecs = cv2.fisheye.solvePnP(obj_pts[:, None], corner[0][:, None], cameraMatrix=cam_K, distCoeffs=FISHEYE['INSTA360X4']['DISTORTION'])

            save_dt[aruco_id.item()] = {
                # 'rvecs': rvecs,
                # 'tvecs': tvecs,
                # 'obj_pts': obj_pts,
                'corner': corner[0],
            }

            # img = draw_frame(img, cam_K, rvecs, tvecs, text=f'{aruco_id}', size=20)
            # if idx == 0:
            #     cv2.imwrite("tmp.jpg", img)
    rgb_file = os.path.basename(rgb_path)
    save_p = os.path.join(save_dir, rgb_file.replace('.jpg', '.pkl'))
    with open(save_p, 'wb') as f:
        pickle.dump(save_dt, f)


def detect_aruco(rgb_dir_ls, cam_K_ls, save_dir_ls):

    for rgb_dir, save_dir, cam_K in zip(rgb_dir_ls, save_dir_ls, cam_K_ls):
        print(f"Processing {rgb_dir}")
        rgb_files = natsort.natsorted(os.listdir(rgb_dir))

        rgb_path_ls = []
        save_dir_i_ls = []
        cam_K_i_ls = []
        id_ls = []
        for i, rgb_file in enumerate(rgb_files):
            rgb_path = os.path.join(rgb_dir, rgb_file)
            rgb_path_ls.append(rgb_path)
            save_dir_i_ls.append(save_dir)
            cam_K_i_ls.append(cam_K)
            id_ls.append(i)
            # detect_one_aruco((rgb_path, save_dir, cam_K, i))

        with mp.Pool(processes=mp.cpu_count()) as pool:
            pool.map(detect_one_aruco, zip(rgb_path_ls, save_dir_i_ls, cam_K_i_ls, id_ls))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir", type=str, required=True)
    args = parser.parse_args()

    main_dir = args.main_dir

    ext = 'rgb'
    # main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"
    cam_rgb_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, '1-0_split', f"*/*/{ext}")))
    if len(cam_rgb_dir_ls) == 0:
        raise ValueError(f'No data found in {os.path.join(main_dir, "1-0_split", f"*/*/{ext}")}')

    # aruco_pose_dir_ls = [x.replace(ext, 'aruco_5x5_pose') for x in cam_rgb_dir_ls]

    aruco_pose_dir_ls = []
    for x in cam_rgb_dir_ls:
        save_dir = x.replace(ext, 'aruco_2d')
        os.makedirs(save_dir, exist_ok=True)
        aruco_pose_dir_ls.append(save_dir)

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

    detect_aruco(cam_rgb_dir_ls, cam_K_ls, aruco_pose_dir_ls)
