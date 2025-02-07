import numpy as np
import os
import cv2
import matplotlib.pyplot as plt

from lib_timesync.QRCode import fast_detect_and_varify_QRCode_in_video
from lib_timesync.detect_changing import detect_changing_continue
from lib_timesync.validation import plot_error_hist, plot_error_scatter

FPS = 100
PER_FRAMES = 10

def validation(video_path, x, y, time_period):
    qrcode_time_np, video_time_np = fast_detect_and_varify_QRCode_in_video(video_path, time_period=time_period)
    t_base_ls, t_cam_ls = detect_changing_continue(qrcode_time_np, video_time_np)
    t_base_ls = t_base_ls / FPS
    print('valid frames:', len(t_base_ls))

    error = np.abs(t_cam_ls*x[0] + x[1] - t_base_ls)
    path = os.path.splitext(video_path)[0] + f"_error_valid_{time_period[0]:.3f}-{time_period[1]:.3f}_hist1.jpg"
    plt.clf()
    plot_error_hist(error, path)

    error = np.abs(t_cam_ls*y[0] + y[1] - t_base_ls)
    path = os.path.splitext(video_path)[0] + f"_error_valid_{time_period[0]:.3f}-{time_period[1]:.3f}_hist2.jpg"
    plt.clf()
    plot_error_hist(error, path)
    return error


def validation2(video_path, x, y, time_period_ls):
    t_base_ls = []
    t_cam_ls = []
    for time_period in time_period_ls:
        qrcode_time_np, video_time_np = fast_detect_and_varify_QRCode_in_video(video_path, 
                                                                    time_period=time_period)
        t_base, t_cam = detect_changing_continue(qrcode_time_np, video_time_np)
        t_base_ls.append(t_base)
        t_cam_ls.append(t_cam)
        print(f"time_period: ({time_period[0]:.3f}, {time_period[1]:.3f}), all frames: {len(qrcode_time_np)}", "valid frames:", len(t_base))

    t_base_ls = np.concatenate(t_base_ls)
    t_cam_ls = np.concatenate(t_cam_ls)

    t_base_ls = t_base_ls / FPS
    print('valid frames:', len(t_base_ls))

    error = np.abs(t_cam_ls*x[0] + x[1] - t_base_ls)
    path = os.path.splitext(video_path)[0] + f"_error_valid_{time_period_ls[0][0]:.3f}-{time_period_ls[-1][1]:.3f}_scatter1.jpg"
    plt.clf()
    plot_error_scatter(error, t_base_ls, path)

    error = np.abs(t_cam_ls*y[0] + y[1] - t_base_ls)
    path = os.path.splitext(video_path)[0] + f"_error_valid_{time_period_ls[0][0]:.3f}-{time_period_ls[-1][1]:.3f}_scatter2.jpg"
    plt.clf()
    plot_error_scatter(error, t_base_ls, path)
    return error


def calculation(video_path, time_period_ls=[(0, 0.1)], mode="ax+b"):
    t_base_ls = []
    t_cam_ls = []
    for time_period in time_period_ls:
        qrcode_time_np, video_time_np = fast_detect_and_varify_QRCode_in_video(video_path, 
                                                                    time_period=time_period)
        t_base, t_cam = detect_changing_continue(qrcode_time_np, video_time_np)
        t_base_ls.append(t_base)
        t_cam_ls.append(t_cam)
        print(f"time_period: ({time_period[0]:.3f}, {time_period[1]:.3f}), all frames: {len(qrcode_time_np)}", "valid frames:", len(t_base))
    
    t_base_ls = np.concatenate(t_base_ls)
    t_cam_ls = np.concatenate(t_cam_ls)

    t_base_ls = t_base_ls / FPS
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
    parser.add_argument("--video_path", "-v", type=str, help="path to video file")
    parser.add_argument("--mode", "-m", type=str, help="mode of calculation", choices=["ax+b", "b"], default="ax+b")
    args = parser.parse_args()

    time_period_ls = [
        (0, 0.003),
        # (0.5, 0.503),
        (0.98, 0.983),
    ]
    x, y = calculation(args.video_path, time_period_ls=time_period_ls, mode=args.mode)
    print(x)
    print(y)

    t_delta = 0.003
    t_ls = np.arange(0.1, 1, 0.1)

    # for t in t_ls:
    #     validation(args.video_path, x, y, time_period=(t, t+t_delta))

    # time_period_ls = [(t, t+t_delta) for t in t_ls]
    # validation2(args.video_path, x, y, time_period_ls)


    validation2(args.video_path, x, y, [(0, 1)])