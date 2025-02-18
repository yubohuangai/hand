import numpy as np
import cv2
import av
import pickle
import tqdm
import multiprocessing as mp
import os

from lib.ChArUco_utils import ChArUcoBoard
from lib.video import ImgDirReader

ori_square_size = 40 * 5
ori_marker_size = 28 * 5
phy_square_size = 38.2857
ori2phy_ratio = phy_square_size / ori_square_size
shape = (5, 7)
board = ChArUcoBoard(shape, ori_square_size, ori_marker_size, (210*5, 297*5))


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
    video_path_ls = [
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-17_17-25-45.rgb_split_0",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000619514412/2025-02-17_17-25-45.rgb_split_0",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000623301312/2025-02-17_16-20-06.rgb_split_0",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000756301312/2025-02-17_16-20-06.rgb_split_0",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000757214012/2025-02-17_17-29-17.rgb_split_0",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/001512595012/2025-02-17_17-29-17.rgb_split_0",
    ]

    is_undistort = False

    from lib.camera_info import AZURE_KINECT

    process_args = []
    for video_path in video_path_ls:
        device_serial = os.path.split(os.path.split(video_path)[0])[-1]
        intrinsic = AZURE_KINECT[device_serial]['1080P']['INTRINSIC']
        distortion = AZURE_KINECT[device_serial]['1080P']['DISTORTION']
        process_args.append((video_path, intrinsic, distortion))

    # Use multiprocessing to process videos in parallel
    with mp.Pool(processes=min(mp.cpu_count(), len(video_path_ls))) as pool:
        results = pool.map(process_single_imgdir, process_args)
