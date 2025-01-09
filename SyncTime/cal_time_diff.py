import numpy as np
import os
import cv2
import matplotlib.pyplot as plt

from lib_timesync.QRCode import fast_detect_QRCode_in_video
from lib_timesync.detect_changing import detect_changing
from lib_timesync.validation import plot_error_hist

QRCODE_FPS = 120
PER_QRCODE_FRAMES = 12


def validation(video_path, x, y, time_period):
    qrcode_time_np, video_time_np = fast_detect_QRCode_in_video(video_path, time_period=time_period)
    t_base_ls, t_cam_ls = detect_changing(qrcode_time_np, video_time_np)
    t_base_ls = t_base_ls / QRCODE_FPS
    print('valid frames:', len(t_base_ls))

    error = np.abs(t_cam_ls*x[0] + x[1] - t_base_ls)
    path = os.path.splitext(video_path)[0] + f"_error_valid_{time_period[0]}-{time_period[1]}_hist1.jpg"
    plt.clf()
    plot_error_hist(error, path)

    error = np.abs(t_cam_ls*y[0] + y[1] - t_base_ls)
    path = os.path.splitext(video_path)[0] + f"_error_valid_{time_period[0]}-{time_period[1]}_hist2.jpg"
    plt.clf()
    plot_error_hist(error, path)
    return error

def calculation(video_path, time_period=(0, 0.1), mode="ax+b"):
    qrcode_time_np, video_time_np = fast_detect_QRCode_in_video(video_path, time_period=time_period)
    t_base_ls, t_cam_ls = detect_changing(qrcode_time_np, video_time_np)
    t_base_ls = t_base_ls / QRCODE_FPS 
    print('valid frames:', len(t_base_ls))

    if mode == "ax+b":
        A = np.ones_like(t_cam_ls)
        A = np.stack([t_cam_ls, A], axis=1)
        B = t_base_ls[:, None]
        x = np.linalg.inv(A.T @ A) @ A.T @ B
    elif mode == "b":
        A = np.ones_like(t_cam_ls)
        A = np.stack([A], axis=1)
        B = t_base_ls[:, None] - t_cam_ls[:, None]
        x = np.linalg.inv(A.T @ A) @ A.T @ B
        x = np.array([1, x[0][0]])

    error = np.abs(t_cam_ls*x[0] + x[1] - t_base_ls)
    name, ext = os.path.splitext(video_path)
    path = name + "_error_hist1.jpg"
    plot_error_hist(error, path)

    # remove outliers
    rank = np.argsort(error)
    keep_idx = rank[:int(len(rank) * 0.9)]
    
    t_base_ls = t_base_ls[keep_idx]
    t_cam_ls = t_cam_ls[keep_idx]
    if mode == "ax+b":
        A = np.ones_like(t_cam_ls)
        A = np.stack([t_cam_ls, A], axis=1)
        B = t_base_ls[:, None]
        y = np.linalg.inv(A.T @ A) @ A.T @ B
    elif mode == "b":
        A = np.ones_like(t_cam_ls)
        A = np.stack([A], axis=1)
        B = t_base_ls[:, None] - t_cam_ls[:, None]
        y = np.linalg.inv(A.T @ A) @ A.T @ B
        y = np.array([1, y[0][0]])

    error = np.abs(t_cam_ls*y[0] + y[1] - t_base_ls)
    path = name + "_error_hist2.jpg"
    plot_error_hist(error, path)

    x = x.flatten().tolist()
    y = y.flatten().tolist()
    return x, y

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", "-v", type=str)
    parser.add_argument("--mode", "-m", type=str, default="ax+b", choices=["ax+b", "b"])

    args = parser.parse_args()
    x, y = calculation(args.video_path, time_period=(0, 0.3), mode=args.mode)

    # validation(args.video_path, x, y, time_period=(0.1, 0.2))
    # validation(args.video_path, x, y, time_period=(0.2, 0.3))
    # validation(args.video_path, x, y, time_period=(0.3, 0.4))
    # validation(args.video_path, x, y, time_period=(0.4, 0.5))
    # validation(args.video_path, x, y, time_period=(0.5, 0.6))

    print(x)
    print(y)