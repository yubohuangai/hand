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
    
    save_dir = os.path.dirname(img_p)
    save_name = os.path.basename(img_p)
    save_p = os.path.join(save_dir+'.undistort', save_name)
    cv2.imwrite(save_p, img)
    print(f'{index}', end='\r')

    if is_remove_src:
        os.system(f'rm -rf {img_p}')
    


def undistort_imgdir(img_dir: str, intrinsic: np.ndarray, distortion: np.ndarray, is_remove_src: bool = False):
    save_dir = img_dir + '.undistort'
    if os.path.exists(save_dir):
        os.system(f'rm -rf {save_dir}')
    os.makedirs(save_dir, exist_ok=True)
    
    img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, '*.png')))
    if len(img_ls) > 0:
        dtype = '.png'
    else:
        img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, '*.jpg')))
        dtype = '.jpg'

    intrinsic_ls = [intrinsic] * len(img_ls)    
    distortion_ls = [distortion] * len(img_ls)
    index_ls = list(range(len(img_ls)))
    with mp.Pool(processes=24) as pool:
        pool.starmap(process_single_img, zip(img_ls, intrinsic_ls, distortion_ls, index_ls))

    # os.rename(img_dir, f"{img_dir}.undistort")
    if is_remove_src:
        os.system(f'rm -rf {img_dir}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir", type=str, default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun")
    
    args = parser.parse_args()

    main_dir = args.main_dir
    ext_ls = ['.depth_aligned.sync', '.rgb.sync']

    img_dir_ls = []
    for ext in ext_ls:
        img_dir_ls.extend(natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}"))))
    is_remove_src = True

    if len(img_dir_ls) == 0:
        raise ValueError(f'No image found in {main_dir}')
    
    intrinsic_ls = []
    distortion_ls = []
    remove_index_ls = []
    for k, img_dir in enumerate(img_dir_ls):
        camera_name = img_dir.split('/')[-2]
        head = camera_name.split('_')[0]
        camera_id = camera_name.split('_')[-1]
        if head == 'k4a':
            if camera_id in AZURE_KINECT:
                intrinsic = AZURE_KINECT[camera_id]['1080P']['INTRINSIC']
                distortion = AZURE_KINECT[camera_id]['1080P']['DISTORTION']
                intrinsic_ls.append(intrinsic)
                distortion_ls.append(distortion)
        elif head == 'realsense':
            if camera_id in REALSENSE:
                intrinsic = REALSENSE[camera_id]['1080P']['INTRINSIC']
                distortion = REALSENSE[camera_id]['1080P']['DISTORTION']
                intrinsic_ls.append(intrinsic)
                distortion_ls.append(distortion)
        elif head == 'smartphone':
            if camera_id in SMART_PHONE:
                intrinsic = SMART_PHONE[camera_id]['1080P']['INTRINSIC']
                distortion = SMART_PHONE[camera_id]['1080P']['DISTORTION']
                intrinsic_ls.append(intrinsic)
                distortion_ls.append(distortion)
        elif head == 'fisheye':
            remove_index_ls.append(k)
        else:
            raise ValueError(f'Unknown camera type: {head}')
        
    img_dir_ls = [img_dir_ls[i] for i in range(len(img_dir_ls)) if i not in remove_index_ls]

    for i in range(len(img_dir_ls)):
        undistort_imgdir(img_dir_ls[i], intrinsic_ls[i], distortion_ls[i], is_remove_src)
        




