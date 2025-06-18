import cv2
import numpy as np
import os
import natsort
import pickle
from scipy.spatial.transform import Rotation as R
import tqdm
import glob
import multiprocessing as mp

from lib.ArUco_utils import detect_markers, draw_markers, estimate_aruco_pose, PREDEFINED_DICT_4X4_50
from lib.camera_info import REALSENSE, AZURE_KINECT


def crop_one(args):
    rgb_path, save_dir, cam_K, cam_dist, physics_size = args
    img = cv2.imread(rgb_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rvec, tvec, obj_id, corners, obj_pt3d = estimate_aruco_pose(gray,
                                                                cam_K,
                                                                cam_dist,
                                                                physics_size,
                                                                dict_type=PREDEFINED_DICT_4X4_50)

    if rvec is not None:
        mask = obj_id[:, 0] <= 3
        obj_id = obj_id[mask]
        corners = np.array(corners)
        corners = corners[mask]

        if obj_id.shape[0] >= 3:
            rvec = rvec[:, 0]
            tvec = tvec[:, 0]
            obj_id = obj_id[:, 0]
            corners = np.array(corners)[:, 0]

            sort_idx = np.argsort(obj_id)
            obj_id = obj_id[sort_idx]
            corners = corners[sort_idx]

            crop_size = (80, 144)
            dst_corners = np.array([
                [0, 0],
                [crop_size[0], 0],
                [crop_size[0], crop_size[1]],
                [0, crop_size[1]],
            ],
                                   dtype=np.float32)

            idx_np = np.array([1, 2, 3, 0])
            idx_np = idx_np[obj_id]
            idx_np2 = np.arange(len(obj_id))

            corners = corners[idx_np2, idx_np]
            corners = corners.astype(np.float32)
            dst_corners = dst_corners[obj_id]

            # for i, c in enumerate(corners):
            #     cv2.circle(img, (int(c[0]), int(c[1])), 5, (0, 0, 255), -1)
            #     cv2.putText(img, str(i), (int(c[0]), int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            # for i, c in enumerate(dst_corners):
            #     cv2.circle(img, (int(c[0]), int(c[1])), 5, (0, 255, 0), -1)
            #     cv2.putText(img, str(i), (int(c[0]), int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            # cv2.imwrite("tmp.jpg", img)

            # print(corners.shape, dst_corners.shape)

            M = cv2.getAffineTransform(corners[:3], dst_corners[:3])
            cropped_img = cv2.warpAffine(img, M, crop_size)
            # print(cropped_img.shape)

            rgb_file = os.path.basename(rgb_path)
            # print(os.path.join(save_dir, rgb_file))

            cv2.imwrite(os.path.join(save_dir, rgb_file), cropped_img)


def crop_ROI(rgb_dir, cam_K, cam_dist, physics_size, save_dir):

    rgb_files = natsort.natsorted(os.listdir(rgb_dir))

    rgb_path_ls = []
    for i, rgb_file in enumerate(rgb_files):
        for frame_period in frame_period_ls:
            if i >= frame_period[0] and i <= frame_period[1]:
                rgb_path = os.path.join(rgb_dir, rgb_file)
                rgb_path_ls.append(rgb_path)
                break

    # for i, rgb_path in tqdm.tqdm(enumerate(rgb_path_ls)):
    #     crop_one(args=(rgb_path, save_dir, cam_K, cam_dist, physics_size))

    with mp.Pool(processes=mp.cpu_count()) as pool:
        pool.map(
            crop_one,
            zip(rgb_path_ls, [save_dir] * len(rgb_path_ls), [cam_K] * len(rgb_path_ls), [cam_dist] * len(rgb_path_ls),
                [physics_size] * len(rgb_path_ls)))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--main_dir",
        type=str,
        default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-1_subject_3/Arden/Arden")
    args = parser.parse_args()

    ext = ".rgb.sync.undistort"
    cam_name = "k4a_000619514412"
    # main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Alex_grasp"
    main_dir = args.main_dir
    rgb_dir = glob.glob(os.path.join(main_dir, f"{cam_name}/*{ext}"))[0]
    save_dir = rgb_dir + ".cropped_led"
    if os.path.exists(save_dir):
        os.system(f"rm -rf {save_dir}")
    os.makedirs(save_dir, exist_ok=True)

    # frame_period_ls = [
    #     (3805, 4219),
    #     (40959, 41268),
    # ]
    frame_period_ls = [
        (3805, 4219),
        (40459, 42268),
    ]

    camera_id = os.path.split(cam_name)[-1].split("_")[-1]

    cam_K = AZURE_KINECT[camera_id]["1080P"]["INTRINSIC"]
    cam_dist = AZURE_KINECT[camera_id]["1080P"]["DISTORTION"]
    physics_size = 50

    crop_ROI(rgb_dir, cam_K, cam_dist, physics_size, save_dir)
