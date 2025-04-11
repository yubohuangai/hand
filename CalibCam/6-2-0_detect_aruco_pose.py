import cv2
import numpy as np
import os
import natsort
import pickle
from scipy.spatial.transform import Rotation as R
import tqdm
import multiprocessing as mp
import glob

from lib.ArUco_utils import detect_markers, draw_markers, estimate_aruco_pose
from lib.camera_info import REALSENSE, SMART_PHONE
from lib.ChArUco_utils import ChArUcoBoard


ori_square_size = 40 * 5
ori_marker_size = 28 * 5
phy_square_size = 79.4444  #38.2857
ori2phy_ratio = phy_square_size / ori_square_size
shape = (6, 9) #(5, 7)
board = ChArUcoBoard(shape, ori_square_size, ori_marker_size, (480*10, 720*10))

def detect_corners(i, img_p, save_dir, cam_K, cam_dist):
    img = cv2.imread(img_p)
    ch_ids, ori_ch_3D_points, ch_2D_points = board.detect_markers(img)
    if ch_ids is not None and ch_ids.shape[0] > 5:
        print(i, ch_ids.shape, end="\r")
        phy_ch_3D_points = ori_ch_3D_points * ori2phy_ratio

        ret, rvec, tvec = cv2.solvePnP(
            objectPoints=phy_ch_3D_points,
            imagePoints=ch_2D_points,
            cameraMatrix=cam_K,
            distCoeffs=cam_dist,
        )
        if not ret:
            ch_ids = None
            phy_ch_3D_points = None
            ch_2D_points = None
            rvec = None
            tvec = None

        print(phy_ch_3D_points.shape, rvec.shape, tvec.shape)
        
    else:
        print(i, ch_ids, end="\r")
        ch_ids = None
        phy_ch_3D_points = None
        ch_2D_points = None
        rvec = None
        tvec = None


    data = {
        "img_p": img_p,
        "ch_ids": ch_ids,
        "ch_2D_points": ch_2D_points,
        "phy_ch_3D_points": phy_ch_3D_points,
        "rvec": rvec,
        "tvec": tvec,
    }

    name = os.path.basename(img_p).replace(".png", ".pkl")
    with open(os.path.join(save_dir, name), "wb") as f:
        pickle.dump(data, f)


def detect_charuco_for_imgdir(img_dir, save_dir, cam_K, cam_dist):
    img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, "*.png")))
    for i, img_p in enumerate(img_ls):
        detect_corners(i, img_p, save_dir, cam_K, cam_dist)

    
if __name__ == "__main__":
    rgb_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0-1_fisheye_calib/fisheye_INSTA360/PRO_VID_20250407_170400_00_010.rgb"
    save_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0-1_fisheye_calib/fisheye_INSTA360/PRO_VID_20250407_170400_00_010.rgb.aruco_pose"

    cam_K = SMART_PHONE["MI14PRO"]["1080P"]["INTRINSIC"]
    cam_dist = SMART_PHONE["MI14PRO"]["1080P"]["DISTORTION"]

    os.makedirs(save_dir, exist_ok=True)
    detect_charuco_for_imgdir(rgb_dir, save_dir, cam_K, cam_dist)

