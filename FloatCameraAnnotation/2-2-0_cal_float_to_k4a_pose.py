import os
import glob
import pickle
import numpy as np
import cv2


if __name__ == "__main__":
    ext = 'rgb'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
    save_ext = '.extrinsic'
    aruco_rel_pose_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/2-1_calib_Aruco/rel_aruco_pose.pkl"

    cam_rgb_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, '1-0_split', f"*/*/{ext}")))
    if len(cam_rgb_dir_ls) == 0:
        raise ValueError(f'No data found in {os.path.join(main_dir, "1-0_split", f"*/*/{ext}")}')
    