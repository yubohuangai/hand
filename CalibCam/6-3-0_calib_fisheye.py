import cv2
import numpy as np
import os
import glob
import tqdm
import pickle
from natsort import natsorted
from scipy.spatial.transform import Rotation as R
import torch

from lib.viz_img import draw_kpt2d
from lib.fisheye_utils import fisheye_project_points


# cv2 version should lower than 4.10.0
cv2_version = cv2.__version__.split(".")
assert int(cv2_version[0]) < 4 or (int(cv2_version[0]) == 4 and int(cv2_version[1]) < 10)

def run_calib_fisheye(img_dir, corners_dir):
    img_p_ls = natsorted(glob.glob(img_dir + "/*.png"))
    corner_p_ls = natsorted(glob.glob(corners_dir + "/*.pkl"))

    img_p_clean_ls = []
    ch_3d_ls = []
    ch_2d_ls = []
    ch_ids_ls = []
    for i, corner_p in enumerate(corner_p_ls):
        if i % 10 != 0:
            continue
        with open(corner_p, "rb") as f:
            data_ls = pickle.load(f)

        if data_ls["ch_ids"] is None or len(data_ls["ch_ids"]) < 6:
            continue
        else:
            img_p_clean_ls.append(img_p_ls[i])
            ch_3d_ls.append(data_ls["phy_ch_3D_points"])
            ch_2d_ls.append(data_ls["ch_2D_points"])
            ch_ids_ls.append(data_ls["ch_ids"])

    # ch_3d_ls = ch_3d_ls[:1]
    # ch_2d_ls = ch_2d_ls[:1]
    # ch_ids_ls = ch_ids_ls[:1]

    # # concatenate all the data
    # # ch_ids = np.concatenate(ch_ids_ls, axis=0)
    # # ori_ch_3D_points = np.concatenate(ori_ch_3D_points_ls, axis=0)
    # # ch_2D_points = np.concatenate(ch_2D_points_ls, axis=0)
    # # phy_ch_3D_points = np.concatenate(phy_ch_3D_points_ls, axis=0)

    # print(len(ori_ch_3D_points_ls))

    N_OK = len(ch_3d_ls)
    K = np.zeros((3, 3))
    D = np.zeros((4, 1))
    rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for i in range(N_OK)]
    tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for i in range(N_OK)]
    
    img = cv2.imread(img_p_ls[0])
    h, w = img.shape[:2]

    print(len(ch_3d_ls))

    calibration_flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC + cv2.fisheye.CALIB_CHECK_COND + cv2.fisheye.CALIB_FIX_SKEW
    criteria = (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    ret, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        objectPoints=ch_3d_ls,
        imagePoints=ch_2d_ls,
        image_size=(w, h),
        K=K,
        D=D,
        rvecs=rvecs,
        tvecs=tvecs,
        flags=calibration_flags,
        criteria=criteria,
    )
    print(K)
    print(D)

    # # exit()


    img = cv2.imread(img_p_clean_ls[0])
    phy_ch_3D_points = ch_3d_ls[0]
    ch_2D_points = ch_2d_ls[0]

    fisheye_pt = cv2.fisheye.projectPoints(phy_ch_3D_points, rvecs[0], tvecs[0], K, D)[0]
    fisheye_pt = fisheye_pt[:, 0]

    print(fisheye_pt[:4])

    img = draw_kpt2d(img, ch_2D_points[:, 0], color=(0, 255, 0), size=5)
    img = draw_kpt2d(img, fisheye_pt, color=(0, 0, 255), size=3)
    cv2.imwrite("tmp.jpg", img)

    img = undistort(img, K, D, (w, h), imshow=False)
    cv2.imwrite("tmp_2.jpg", img)
    
    # return K, D, intrinsic, distortion, rvecs, tvecs


def undistort(img, K, D, DIM, scale=1, imshow=False):
    dim1 = img.shape[:2][::-1]  #dim1 is the dimension of input image to un-distort
    assert dim1[0]/dim1[1] == DIM[0]/DIM[1], "Image to undistort needs to have same aspect ratio as the ones used in calibration"
    if dim1[0]!=DIM[0]:
        img = cv2.resize(img,DIM,interpolation=cv2.INTER_AREA)
    Knew = K.copy()
    if scale:#change fov
        Knew[(0,1), (0,1)] = scale * Knew[(0,1), (0,1)]
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Knew, DIM, cv2.CV_16SC2)
    undistorted_img = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if imshow:
        cv2.imshow("undistorted", undistorted_img)
    return undistorted_img


if __name__ == "__main__":
    img_dir = "/Users/jun/Downloads/TestFisheye/Instra_Mi14P.rgb.sync"
    corners_dir = img_dir + ".corners"
    run_calib_fisheye(img_dir, corners_dir)
