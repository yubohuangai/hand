import os
import glob
import pickle
import numpy as np
import cv2
import natsort
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm
from lib.avg_rot import average_quaternion_numpy
from lib.camera_transf import CamTransfRt

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir", type=str, required=True)
    parser.add_argument("--k4a_extrinsic_dir", type=str, required=True)
    args = parser.parse_args()

    main_dir = args.main_dir

    ext = 'desk2cam_rt'
    # main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"

    k4a_extrinsic_dir = args.k4a_extrinsic_dir
    k4a_extrinsic_rq = np.loadtxt(os.path.join(k4a_extrinsic_dir, 'k4a_extrinsic_rq.txt'))
    k4a_extrinsic_t = np.loadtxt(os.path.join(k4a_extrinsic_dir, 'k4a_extrinsic_t.txt'))
    k4a_cam_transf = CamTransfRt(k4a_extrinsic_rq, k4a_extrinsic_t)
    k4a_extrinsic_ls = [k4a_cam_transf.get_n2m_Rt(0, i) for i in range(6)]
    k4a_extrinsic_ls = np.array(k4a_extrinsic_ls)

    k4a_name_ls = [
        "k4a_000050215012", 
        "k4a_000619514412",
        "k4a_000623301312",
        "k4a_000756301312",
        "k4a_000757214012",
        "k4a_001512595012",
    ]

    for i, k4a_name in enumerate(k4a_name_ls):
        i_k4a_img_ls = glob.glob(os.path.join(main_dir, '1-0_split', '*', k4a_name, 'rgb', '*.jpg'))
        for img_p in tqdm(i_k4a_img_ls):
            cam_extr_p = img_p.replace('rgb', 'cam_extrinsic').replace('.jpg', '.txt')
            cam_extr = k4a_extrinsic_ls[i]
            np.savetxt(cam_extr_p, cam_extr)