import pickle
import os
import numpy as np
import matplotlib.pyplot as plt
import glob
from natsort import natsorted
from datetime import datetime
import time
from brokenaxes import brokenaxes

from sklearn.neighbors import NearestNeighbors


def detect_led_pulse(rel_red_ls):
    time_ls = rel_red_ls[:, 0]
    # change_th = rel_red_ls[:, 1].min() * 0.1
    change_th = rel_red_ls[:, 1].std() * 0.3

    change_mask = rel_red_ls[:, 1][1:] - rel_red_ls[:, 1][:-1] > change_th
    change_mask = np.concatenate([[False], change_mask])
    change_mask2 = rel_red_ls[:, 1] < change_th
    change_mask = np.logical_and(change_mask, change_mask2)
    change_mask = np.logical_xor(change_mask[1:], change_mask[:-1])
    change_mask = np.concatenate([[False], change_mask])

    return time_ls, change_mask

    # change_mask = rel_red_ls[:, 1] < change_th
    # change_mask = np.logical_xor(change_mask[1:], change_mask[:-1])
    # change_mask = np.concatenate([[False], change_mask])
    # return time_ls, change_mask


def detect_pressure_pulse(pressure_ls):
    change_th = 300
    change_mask = np.abs(pressure_ls) > change_th
    change_mask = np.logical_xor(change_mask[1:], change_mask[:-1])
    release_mask = pressure_ls[1:] > pressure_ls[:-1]
    mask = np.logical_and(change_mask, release_mask)
    mask = np.concatenate([[False], mask])
    return mask


def ICP_align(src_pts, tgt_pts, iter_num=1000, mode="b"):
    src_pts_ = src_pts.copy()
    y_ls = []
    for i in range(iter_num):
        indices = []
        for src_pt in src_pts_:
            dist = np.abs(tgt_pts - src_pt)
            idx = np.argmin(dist)
            indices.append(idx)
        indices = np.array(indices)

        src2tgt_pts = tgt_pts[indices]

        diff = np.abs(src2tgt_pts - src_pts_)
        # weight = (diff / diff.mean()) ** 2
        # weight = weight / weight.sum()
        # src_pts__ = src_pts_ * weight
        # src2tgt_pts__ = src2tgt_pts *

        top_k_idx = np.argsort(diff)[:int(len(diff) * 0.8)]
        src_pts__ = src_pts_[top_k_idx]
        src2tgt_pts__ = src2tgt_pts[top_k_idx]
        diff__ = diff[top_k_idx]
        print(diff__.mean(), end="\r")

        if mode == "ax+b":
            A = np.ones_like(src_pts__)
            A = np.stack([src_pts__, A], axis=1)
            B = src2tgt_pts__[:, None]

            y = np.linalg.inv(A.T @ A) @ A.T @ B
        elif mode == "b":
            A = np.ones_like(src_pts__)
            A = np.stack([A], axis=1)
            B = src2tgt_pts__[:, None] - src_pts__[:, None]
            y = np.linalg.inv(A.T @ A) @ A.T @ B
            y = np.array([1, y[0][0]])

        y_ls.append(y)

        src_pts_ = src_pts_ * y[0] + y[1]

    y_ = [1, 0]
    for y in y_ls:
        y_[0] = y_[0] * y[0]
        y_[1] = y_[1] * y[0] + y[1]

    return src_pts_, y_


def sync_cam_pressure(rel_red_ls, pressure_time_ls, pressure_ls, init_params):
    led_time_ls, led_change_mask = detect_led_pulse(rel_red_ls)
    pressure_change_mask = detect_pressure_pulse(pressure_ls)

    led_change_time_ls = led_time_ls[led_change_mask]
    pressure_change_time_ls = pressure_time_ls[pressure_change_mask]

    _pressure_change_time_ls = pressure_change_time_ls * init_params[0] + init_params[1]

    _, rectify_params = ICP_align(_pressure_change_time_ls, led_change_time_ls, mode="b")
    # _, rectify_params = ICP_align(_pressure_change_time_ls, led_change_time_ls, mode="ax+b")

    rectify_params[0] = rectify_params[0] * init_params[0]
    rectify_params[1] = rectify_params[1] * init_params[0] + init_params[1]

    aligned_pressure_time_ls = pressure_time_ls.copy()
    aligned_pressure_time_ls = aligned_pressure_time_ls * rectify_params[0] + rectify_params[1]

    plt.figure(figsize=(60, 5))
    plt.plot(aligned_pressure_time_ls, pressure_change_mask, label="pressure")
    plt.plot(led_time_ls, led_change_mask * 0.98, label="led_aligned")

    plt.legend()
    plt.savefig("tmp.jpg", dpi=600)
    return rectify_params


def rectify_time(main_dir, rectify_params):
    pressure_data_dir_ls = natsorted(glob.glob(os.path.join(main_dir, "pressure/*.improved.cat.scaled")))
    for pressure_data_dir in pressure_data_dir_ls:
        if '.revised' in pressure_data_dir:
            os.system(f"rm -rf {pressure_data_dir}")
            continue

        save_dir = pressure_data_dir.replace(".improved.cat.scaled", ".improved.cat.scaled.revised")
        if os.path.exists(save_dir):
            os.system(f"rm -rf {save_dir}")

        # pressure_time_ls, pressure_ls = read_all_pressure_data(pressure_data_dir)
        pressure_data = np.loadtxt(pressure_data_dir)

        pressure_time_ls = pressure_data[:, 0]
        pressure_ls = pressure_data[:, 1:]
        pressure_ls = np.array(pressure_ls)

        # pressure_time_ls = (pressure_time_ls - rectify_params[1]) / rectify_params[0]
        pressure_time_ls = pressure_time_ls * rectify_params[0] + rectify_params[1]
        pressure_time_ls = pressure_time_ls + init_time

        data_ls = []
        for i in range(len(pressure_time_ls)):
            data_i = [float(pressure_time_ls[i])] + pressure_ls[i].tolist()
            data_ls.append(data_i)

        np.savetxt(save_dir, data_ls, fmt="%.3f")


def read_calib_pressure_data(pressure_data_dir):
    with open(pressure_data_dir, "r", encoding="gbk") as f:
        pressure_data_ls = f.readlines()[1:]

    pressure_time_ls = []
    pressure_ls = []
    for p_data in pressure_data_ls:
        p_data = p_data.replace("\n", "")
        p_data = p_data.split(",")
        pressure = int(p_data[1])
        # dt = datetime.strptime(p_data[0], "%Y/%m/%d %H:%M:%S.%f")
        dt = datetime.strptime(p_data[0], "%Y/%m/%d %H:%M:%S")
        timestamp = dt.timestamp()
        pressure_time_ls.append(timestamp)
        pressure_ls.append(pressure)
    pressure_time_ls = np.array(pressure_time_ls)
    pressure_ls = np.array(pressure_ls)
    pressure_time_ls = pressure_time_ls - pressure_time_ls[0]
    return pressure_time_ls, pressure_ls


def read_all_pressure_data(pressure_data_dir):
    with open(pressure_data_dir, "r", encoding="gbk") as f:
        pressure_data_ls = f.readlines()[1:]

    pressure_time_ls = []
    pressure_ls = []
    for p_data in pressure_data_ls:
        p_data = p_data.replace("\n", "")
        p_data = p_data.split(",")
        pressure = [int(p) for p in p_data[1:]]
        # dt = datetime.strptime(p_data[0], "%Y/%m/%d %H:%M:%S.%f")
        timestamp = float(p_data[0])
        pressure_time_ls.append(timestamp)
        pressure_ls.append(pressure)
    pressure_time_ls = np.array(pressure_time_ls)
    pressure_ls = np.array(pressure_ls)
    pressure_time_ls = pressure_time_ls - pressure_time_ls[0]
    return pressure_time_ls, pressure_ls


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--main_dir",
        type=str,
        default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/subject_10/yi")
    parser.add_argument(
        "--draw_detail",
        action="store_true")
    args = parser.parse_args()

    cam_name = "k4a_000619514412"
    # main_dir = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"
    main_dir = args.main_dir
    cam_data_dir = glob.glob(os.path.join(main_dir, f"{cam_name}/*.cropped_led_pulse.pkl"))[0]
    
    for p in glob.glob(os.path.join(main_dir, f"pressure_1/*.txt")):
        if ".revised" in p:
            os.system(f"rm -rf {p}")
            continue

    # pressure_data_dir = glob.glob(os.path.join(main_dir, f"pressure_2/*.txt"))[0]
    # pressure_data_dir = f"{main_dir}/pressure/pressure_1.csv"
    pressure_data_dir = f"{main_dir}/pressure/pressure.improved.cat.scaled"

    with open(cam_data_dir, "rb") as f:
        cam_data = pickle.load(f)
    rel_red_ls = np.array(cam_data)
    init_time = rel_red_ls[0, 0].copy()
    rel_red_ls[:, 0] = rel_red_ls[:, 0] - init_time

    # pressure_time_ls, pressure_ls = read_calib_pressure_data(pressure_data_dir)
    pressure_data = np.loadtxt(pressure_data_dir)
    pressure_time_ls = pressure_data[:, 0]
    pressure_ls = pressure_data[:, 1]

    valid_maks = pressure_ls > 0
    pressure_ls[pressure_ls > 3000] = 3000

    pressure_ls[pressure_ls < 50] = 0
    
    index = np.where(valid_maks)[0]
    pressure_time_ls = pressure_time_ls[index[0]:index[-1]]
    pressure_ls = pressure_ls[index[0]:index[-1]]

    # init_params = np.array([0.994, -916])
    init_params = np.array([1, -200])
    rectify_params = sync_cam_pressure(rel_red_ls, pressure_time_ls, pressure_ls, init_params)
    print(rectify_params)

    rectify_params = np.array([0.99965, -204.5])
    # rectify_params = np.array([1.01, -375])
    # pressure_time_ls = (pressure_time_ls - rectify_params[1]) / rectify_params[0]
    pressure_time_ls = pressure_time_ls * rectify_params[0] + rectify_params[1]

    if not args.draw_detail:
        plt.figure(figsize=(100, 5))
        plt.plot(pressure_time_ls, pressure_ls, label="pressure")
        plt.plot(rel_red_ls[:, 0], rel_red_ls[:, 1] * 300 - 150, label="led")
        plt.legend()
        plt.savefig("tmp.jpg", dpi=600)
    else:
        mid_point = (pressure_time_ls[0] + pressure_time_ls[-1]) / 2
        first_perid_p = mid_point - pressure_time_ls[pressure_ls > 0]
        first_perid_p = pressure_time_ls[pressure_ls > 0][first_perid_p > 0][-1]
        first_perid_r = mid_point - rel_red_ls[:, 0]
        first_perid_r = rel_red_ls[:, 0][first_perid_r > 0][-1]
        first_perid = max(first_perid_p, first_perid_r)

        second_perid_p = pressure_time_ls[pressure_ls > 0] - mid_point
        second_perid_p = pressure_time_ls[pressure_ls > 0][second_perid_p > 0][0]
        second_perid_r = rel_red_ls[:, 0] - mid_point

        second_perid_r = rel_red_ls[:, 0][second_perid_r > 0][0]
        second_perid = min(second_perid_p, second_perid_r)

        plt.figure(figsize=(60, 5))
        bax = brokenaxes(xlims=((min(pressure_time_ls[0], rel_red_ls[0, 0]), first_perid),
                                (second_perid, max(pressure_time_ls[-1], rel_red_ls[-1, 0]))))
        bax.plot(pressure_time_ls, pressure_ls, label="pressure")
        bax.plot(rel_red_ls[:, 0], rel_red_ls[:, 1] * 300 - 150, label="led")
        plt.legend()
        plt.savefig("tmp.jpg", dpi=600)

    rectify_time(main_dir, rectify_params)

    # with open(save_dir, "wb") as f:
    #     pickle.dump(rectify_params, f)
