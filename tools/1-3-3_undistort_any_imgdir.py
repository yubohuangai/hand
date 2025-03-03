import cv2
import os
import glob
import natsort
import numpy as np
import multiprocessing as mp
from tqdm import tqdm

from lib.camera_info import AZURE_KINECT, REALSENSE, SMART_PHONE

# def undistort_imgdir(img_dir: str, intrinsic: np.ndarray, distortion: np.ndarray):
#     img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, '*.png')))
#     for img_p in tqdm(img_ls):
#         img = cv2.imread(img_p, -1)
#         img = cv2.undistort(img, intrinsic, distortion)
#         cv2.imwrite(img_p, img)

def process_single_img(img_p, intrinsic, distortion, index):
    img = cv2.imread(img_p, -1)
    is_depth = len(img.shape) == 2
    h, w = img.shape[:2]
    map1, map2 = cv2.initUndistortRectifyMap(intrinsic, distortion, None, intrinsic, (w, h),cv2.CV_32FC1)

    if is_depth:
        img = cv2.remap(img, map1, map2, cv2.INTER_NEAREST)
    else:
        img = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
    cv2.imwrite(img_p, img)
    print(f'{index}', end='\r')


def undistort_imgdir(img_dir: str, intrinsic: np.ndarray, distortion: np.ndarray):
    img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, '*.png')))
    intrinsic_ls = [intrinsic] * len(img_ls)    
    distortion_ls = [distortion] * len(img_ls)
    index_ls = list(range(len(img_ls)))
    with mp.Pool(processes=24) as pool:
        pool.starmap(process_single_img, zip(img_ls, intrinsic_ls, distortion_ls, index_ls))

    # process_single_img(img_ls[0], intrinsic_ls[0], distortion_ls[0])
    # exit()
    os.rename(img_dir, f"{img_dir}.undistort")

if __name__ == '__main__':
    ext = '.rgb.sync'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/HandObject"
    img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
    img_dir_ls = [
        r"/Users/jun/Downloads/TestFisheye/Mi14P_Instra.rgb.sync",
    ]

    if len(img_dir_ls) == 0:
        raise ValueError(f'No image found in {main_dir}')
    
    intrinsic_ls = []
    distortion_ls = []
    for img_dir in img_dir_ls:
        intrinsic = SMART_PHONE['MI14PRO']['1080P']['INTRINSIC']
        distortion = SMART_PHONE['MI14PRO']['1080P']['DISTORTION']
        intrinsic_ls.append(intrinsic)
        distortion_ls.append(distortion)

    for i in range(len(img_dir_ls)):
        undistort_imgdir(img_dir_ls[i], intrinsic_ls[i], distortion_ls[i])
        




