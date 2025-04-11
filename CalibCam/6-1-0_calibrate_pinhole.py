import os
import glob
import pickle
import natsort
import numpy as np
import cv2

def run_calib(corner_p_ls, h, w):
    ch_ids_ls = []
    ch_2D_points_ls = []
    phy_ch_3D_points_ls = []
    for i in range(len(corner_p_ls)):
        with open(corner_p_ls[i], "rb") as f:
            data = pickle.load(f)
        img_p = data["img_p"]
        ch_ids = data["ch_ids"]
        ch_2D_points = data["ch_2D_points"]
        phy_ch_3D_points = data["phy_ch_3D_points"]

        if ch_ids is None or ch_ids.shape[0] < 8:
            continue

        ch_ids_ls.append(ch_ids)
        ch_2D_points_ls.append(ch_2D_points)
        phy_ch_3D_points_ls.append(phy_ch_3D_points)


    # ch_ids = np.concatenate(ch_ids_ls, axis=0)
    # ch_2D_points = np.concatenate(ch_2D_points_ls, axis=0)
    # phy_ch_3D_points = np.concatenate(phy_ch_3D_points_ls, axis=0)

    # print(ch_ids.shape, ch_2D_points.shape, phy_ch_3D_points.shape)

    print(len(phy_ch_3D_points_ls), len(ch_2D_points_ls))
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objectPoints=phy_ch_3D_points_ls[::50],
        imagePoints=ch_2D_points_ls[::50],
        imageSize=(w, h),
        cameraMatrix=None,
        distCoeffs=None,
    )
    print(K, dist)


    np.savetxt(os.path.join(save_dir, "K.txt"), K)
    np.savetxt(os.path.join(save_dir, "dist.txt"), dist)

if __name__ == "__main__":
    img_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-0-2_calib_redmi/smartphone_REDMI40S/VID_20250409_170036.rgb"
    corner_dir = f"{img_dir}.corners"
    save_dir = os.path.dirname(img_dir)
    img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    img = cv2.imread(img_ls[0])
    h, w = img.shape[:2]
    corner_ls = natsort.natsorted(glob.glob(os.path.join(corner_dir, "*.pkl")))

    run_calib(corner_ls, h, w)



# Mi14P:
# K = np.array([
#     [1.65313694e+03, 0.00000000e+00, 9.63041839e+02],
#     [0.00000000e+00, 1.64840111e+03, 5.42395868e+02],
#     [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
# ])
# dist = np.array([0.05769561 -0.45078681 -0.00078084 -0.0013426   0.77723564])