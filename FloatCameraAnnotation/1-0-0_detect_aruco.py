import cv2
import numpy as np
import os
import natsort
import pickle
from scipy.spatial.transform import Rotation as R
import tqdm
import glob
import multiprocessing as mp

from lib.ArUco_utils import detect_markers, draw_markers, estimate_aruco_pose, PREDEFINED_DICT_5X5_100
from lib.camera_info import REALSENSE, AZURE_KINECT, SMART_PHONE, FISHEYE
from lib.viz_img import draw_frame
from lib.rt_utils import cat_rt
import pprint

def detect_one_aruco(args):
    rgb_path, save_dir, cam_K = args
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
                [-physics_size/2, physics_size/2, 0],
                [physics_size/2, physics_size/2, 0],
                [physics_size/2, -physics_size/2, 0],
                [-physics_size/2, -physics_size/2, 0],
            ], dtype=np.float64)

            if 'fisheye' not in rgb_path:
                ret, rvecs, tvecs = cv2.solvePnP(obj_pts[:, None], corner[0][:, None], cameraMatrix=cam_K, distCoeffs=np.zeros(5))

                # img = draw_frame(img, cam_K, rvecs, tvecs, text=f'{aruco_id}', size=20)

            else:
                ret, rvecs, tvecs = cv2.fisheye.solvePnP(obj_pts[:, None], corner[0][:, None], cameraMatrix=cam_K, distCoeffs=FISHEYE['INSTA360X4']['DISTORTION'])
                
            save_dt[aruco_id.item()] = {
                'rvecs': rvecs,
                'tvecs': tvecs,
                'obj_pts': obj_pts,
                'corner': corner,
            }

            img = draw_frame(img, cam_K, rvecs, tvecs, text=f'{aruco_id}', size=20)
    pprint.pprint(save_dt)
    exit()
    rgb_file = os.path.basename(rgb_path)
    save_p = os.path.join(save_dir, rgb_file.replace('.jpg', '.pkl'))
    print(len(save_dt), end='\r')
    with open(save_p, 'wb') as f:
        pickle.dump(save_dt, f)


def detect_aruco(rgb_dir_ls, cam_K_ls, save_dir_ls):

    for rgb_dir, save_dir, cam_K in zip(rgb_dir_ls, save_dir_ls, cam_K_ls):
        rgb_files = natsort.natsorted(os.listdir(rgb_dir))

        rgb_path_ls = []
        save_dir_i_ls = []
        cam_K_i_ls = []
        for rgb_file in rgb_files:
            rgb_path = os.path.join(rgb_dir, rgb_file)
            rgb_path_ls.append(rgb_path)
            save_dir_i_ls.append(save_dir)
            cam_K_i_ls.append(cam_K)

            detect_one_aruco((rgb_path, save_dir, cam_K))
    
        with mp.Pool(processes=mp.cpu_count()) as pool:
            pool.map(detect_one_aruco, zip(rgb_path_ls, save_dir_i_ls, cam_K_i_ls))
        # detect_one_aruco((rgb_path_ls[0], save_dir_i_ls[0], cam_K_i_ls[0]))
        # exit()
        # print()


if __name__ == "__main__":
    ext = '.rgb.sync.undistort.split*'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
    cam_rgb_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
    cam_rgb_dir_ls = [x for x in cam_rgb_dir_ls if x.split('.')[-1].startswith("split")]
    
    # cam_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'fisheye' in x]
    cam_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'k4a_000050215012' in x]
    # cam_rgb_dir_ls = [x for x in cam_rgb_dir_ls if 'smartphone' in x]
    aruco_pose_dir_ls = [x + '.aruco_5x5_pose' for x in cam_rgb_dir_ls]

    aruco_pose_dir_ls = []
    for x in cam_rgb_dir_ls:
        save_dir = x + '.aruco_5x5_pose'
        aruco_pose_dir_ls.append(save_dir)
        if os.path.exists(save_dir):
            os.system(f"rm -rf {save_dir}")
        os.makedirs(save_dir, exist_ok=True)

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

    # from lib.camera_transf import CamTransfRt
    # rotquat = np.array([  
    #     [-0.0413, -0.4191, -0.3101,  0.8522],
    #     [ 0.0193, -0.3091, -0.1686,  0.9360],
    #     [-0.0317, -0.2735, -0.1822,  0.9443],
    #     [ 0.0497, -0.2800, -0.2184,  0.9331],
    #     [ 0.0069, -0.3920, -0.2890,  0.8735]
    # ])
    # trans = np.array([
    #     [ 348.0091, -112.8366,  209.8444],
    #     [ 420.4649,  -52.6784,  113.7519],
    #     [ 409.5848,  -81.0805,  149.9245],
    #     [ 361.6638,  -65.3563,   67.9880],
    #     [ 388.9386, -187.1501,  169.3219]
    # ])

    # cam_Rt = CamTransfRt(rotquat, trans)

    # cam_E_ls = [np.eye(4)]
    # for i in range(rotquat.shape[0]):
    #     cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    # cam_E_ls = np.array(cam_E_ls)


    detect_aruco(cam_rgb_dir_ls, cam_K_ls, aruco_pose_dir_ls)
