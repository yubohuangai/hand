import cv2
import os
import glob
import natsort
import numpy as np
import multiprocessing as mp
from tqdm import tqdm

from lib.camera_info import AZURE_KINECT, REALSENSE

# def undistort_imgdir(img_dir: str, intrinsic: np.ndarray, distortion: np.ndarray):
#     img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, '*.png')))
#     for img_p in tqdm(img_ls):
#         img = cv2.imread(img_p, -1)
#         img = cv2.undistort(img, intrinsic, distortion)
#         cv2.imwrite(img_p, img)

def undistort_imgdir(img_dir: str, intrinsic: np.ndarray, distortion: np.ndarray):
    img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, '*.png')))
    for img_p in tqdm(img_ls):
        img = cv2.imread(img_p, -1)
        is_depth = len(img.shape) == 2
        h, w = img.shape[:2]
        map1, map2 = cv2.initUndistortRectifyMap(intrinsic, distortion, None, intrinsic, (w, h),cv2.CV_32FC1)

        if is_depth:
            img = cv2.remap(img, map1, map2, cv2.INTER_NEAREST)
        else:
            img = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
        cv2.imwrite(img_p, img)

if __name__ == '__main__':
    # img_dir_ls = [
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000050215012/2025-02-13_11-31-12.png",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000619514412/2025-02-13_11-31-12.png",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000623301312/2025-02-13_10-25-36.png",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000756301312/2025-02-13_10-25-36.png",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000757214012/2025-02-13_11-34-45.png",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/001512595012/2025-02-13_11-34-45.png",
    # ]
    
    img_dir_ls = [
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000050215012/2025-02-13_11-31-12.depth",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000619514412/2025-02-13_11-31-12.depth",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000623301312/2025-02-13_10-25-36.depth",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000756301312/2025-02-13_10-25-36.depth",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000757214012/2025-02-13_11-34-45.depth",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/001512595012/2025-02-13_11-34-45.depth",
    ]


    intrinsic_ls = []
    distortion_ls = []
    for img_dir in img_dir_ls:
        camera_id = img_dir.split('/')[-2]
        if camera_id in AZURE_KINECT:
            intrinsic = AZURE_KINECT[camera_id]['1080P']['INTRINSIC']
            distortion = AZURE_KINECT[camera_id]['1080P']['DISTORTION']
            intrinsic_ls.append(intrinsic)
            distortion_ls.append(distortion)

    # for i in range(len(img_dir_ls)):
    #     undistort_imgdir(img_dir_ls[i], intrinsic_ls[i], distortion_ls[i])
        
    with mp.Pool(processes=len(img_dir_ls)) as pool:
        pool.starmap(undistort_imgdir, zip(img_dir_ls, intrinsic_ls, distortion_ls))




