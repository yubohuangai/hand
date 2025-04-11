import cv2
import numpy as np
import glob
import os
import natsort
import pickle
import multiprocessing as mp

from lib.ChArUco_utils import ChArUcoBoard

ori_square_size = 40 * 5
ori_marker_size = 28 * 5
phy_square_size = 79.4444  #38.2857
ori2phy_ratio = phy_square_size / ori_square_size
shape = (6, 9) #(5, 7)
board = ChArUcoBoard(shape, ori_square_size, ori_marker_size, (480*10, 720*10))


def detect_corners(img_p, save_dir):
    img = cv2.imread(img_p)
    ch_ids, ori_ch_3D_points, ch_2D_points = board.detect_markers(img)
    if ch_ids is not None and ch_ids.shape[0] > 5:
        print(ch_ids.shape, end="\r")
        phy_ch_3D_points = ori_ch_3D_points * ori2phy_ratio
        # print(phy_ch_3D_points.shape, ch_2D_points.shape)
        # rvec, tvec = cv2.solvePnP(
        #     objectPoints=phy_ch_3D_points,
        #     imagePoints=ch_2D_points,
        #     cameraMatrix=None,
        #     distCoeffs=None,
        # )
        
    else:
        print(ch_ids, end="\r")
        phy_ch_3D_points = None
        ch_2D_points = None


    data = {
        "img_p": img_p,
        "ch_ids": ch_ids,
        "ch_2D_points": ch_2D_points,
        "phy_ch_3D_points": phy_ch_3D_points
    }

    name = os.path.basename(img_p).replace(".jpg", ".pkl")
    with open(os.path.join(save_dir, name), "wb") as f:
        pickle.dump(data, f)

if __name__ == "__main__":
    img_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-0-1_calib_fisheye/fisheye_INSTA360/PRO_VID_20250409_161801_00_013.rgb"
    save_dir = f"{img_dir}.corners"
    img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, "*.jpg")))

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    with mp.Pool(processes=min(len(img_ls), os.cpu_count())) as pool:
        pool.starmap(detect_corners, zip(img_ls, [save_dir] * len(img_ls)))


