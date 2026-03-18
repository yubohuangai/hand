import numpy as np
import cv2
import av
import pickle
import tqdm
import multiprocessing as mp
import os
import natsort
import glob

from lib.ChArUco_utils import ChArUcoBoard
from lib.video import ImgDirReader

ori_square_size = 40 * 5
ori_marker_size = 28 * 5
phy_square_size = 79.4444  #38.2857
ori2phy_ratio = phy_square_size / ori_square_size
shape = (6, 9) #(5, 7)
board = ChArUcoBoard(shape, ori_square_size, ori_marker_size, (480*10, 720*10))


def detect_aruco_chboard(img):
    ch_ids, ori_ch_3D_points, ch_2D_points = board.detect_markers(img)
    if ch_ids is not None:
        phy_ch_3D_points = ori_ch_3D_points * ori2phy_ratio
    else:
        phy_ch_3D_points = None

    if ch_ids is not None:
        img = board.draw_markers(img, ch_ids, ch_2D_points)

    # print(ch_ids)
    # print(ch_2D_points)
    # print(phy_ch_3D_points)

    return img, ch_ids, ori_ch_3D_points, ch_2D_points, phy_ch_3D_points


def detect_aruco_chboard_from_video(video_path, save_path, intrinsic, distortion):

    data_ls = []
    container = av.open(video_path)

    bar = tqdm.tqdm(total=container.streams.video[0].frames, desc=f"Detect Aruco Chboard: {save_path}")
    for frame in container.decode(video=0):
        img = frame.to_ndarray(format='rgb24')
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        img = cv2.undistort(img, intrinsic, distortion)
        img, ch_ids, ori_ch_3D_points, ch_2D_points, phy_ch_3D_points = detect_aruco_chboard(img)
        data_ls.append((ch_ids, ori_ch_3D_points, ch_2D_points, phy_ch_3D_points))

        # cv2.imshow("img", img[::2, ::2])
        # cv2.waitKey(1)
        bar.update(1)

    with open(save_path, 'wb') as f:
        pickle.dump(data_ls, f)

    bar.close()
    container.close()

    return data_ls


def process_single_video(args):
    video_path, intrinsic, distortion = args
    save_path = video_path.replace('.mp4', '.pkl')
    return detect_aruco_chboard_from_video(video_path, save_path, intrinsic, distortion)


def detect_aruco_chboard_from_imgdir(img_dir, save_path, intrinsic, distortion):
    data_ls = []
    img_reader = ImgDirReader(img_dir)
    for img in tqdm.tqdm(img_reader, desc=f"Detect Aruco Chboard: {img_dir}"):
        if is_undistort:
            img = cv2.undistort(img, intrinsic, distortion)
        img, ch_ids, ori_ch_3D_points, ch_2D_points, phy_ch_3D_points = detect_aruco_chboard(img)
        data_ls.append((ch_ids, ori_ch_3D_points, ch_2D_points, phy_ch_3D_points))

    with open(save_path, 'wb') as f:
        pickle.dump(data_ls, f)

    return data_ls


def process_single_imgdir(args):
    img_dir, intrinsic, distortion = args
    save_path = img_dir + '.corners.pkl'
    return detect_aruco_chboard_from_imgdir(img_dir, save_path, intrinsic, distortion)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--main_dir",
        type=str,
        default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-0-0_calib_multi_k4a")
    args = parser.parse_args()

    main_dir = args.main_dir

    ext = '.rgb.sync.undistort'
    # main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-0-0_calib_multi_k4a"
    img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
    # img_dir_ls = [
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4_calibration/k4a_000050215012/2025-03-07_19-01-32.rgb.sync",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4_calibration/k4a_000619514412/2025-03-07_19-01-32.rgb.sync",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4_calibration/k4a_000623301312/2025-03-07_17-56-43.rgb.sync",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4_calibration/k4a_000756301312/2025-03-07_17-56-43.rgb.sync",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4_calibration/k4a_000757214012/2025-03-07_19-05-01.rgb.sync",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4_calibration/k4a_001512595012/2025-03-07_19-05-01.rgb.sync",
    # ]

    is_undistort = False

    from lib.camera_info import AZURE_KINECT

    process_args = []
    for img_dir in img_dir_ls:
        name = os.path.split(os.path.split(img_dir)[0])[-1]
        device_serial = name.split('_')[-1]
        intrinsic = AZURE_KINECT[device_serial]['1080P']['INTRINSIC']
        distortion = AZURE_KINECT[device_serial]['1080P']['DISTORTION']
        process_args.append((img_dir, intrinsic, distortion))

    # Use multiprocessing to process videos in parallel
    with mp.Pool(processes=min(mp.cpu_count(), len(img_dir_ls))) as pool:
        results = pool.map(process_single_imgdir, process_args)
