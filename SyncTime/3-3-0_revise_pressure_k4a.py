import pickle
import os
import numpy as np
import matplotlib.pyplot as plt
import glob
from natsort import natsorted

from sklearn.neighbors import NearestNeighbors


def detect_led_pulse(rel_red_ls):
    time_ls = rel_red_ls[:, 0]
    change_th = rel_red_ls[:, 1].min() * 0.1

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
    change_th = 50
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
        
        top_k_idx = np.argsort(diff)[:int(len(diff) * 0.7)]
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

    print()
    return src_pts_, y_



def sync_cam_pressure(rel_red_ls, pressure_time_ls, pressure_ls, init_params):
    led_time_ls, led_change_mask = detect_led_pulse(rel_red_ls)
    pressure_change_mask = detect_pressure_pulse(pressure_ls)

    led_change_time_ls = led_time_ls[led_change_mask]
    pressure_change_time_ls = pressure_time_ls[pressure_change_mask]

    _led_change_time_ls = led_change_time_ls * init_params[0] + init_params[1]

    _, rectify_params = ICP_align(_led_change_time_ls, pressure_change_time_ls, mode="ax+b")

    rectify_params[0] = rectify_params[0] * init_params[0]
    rectify_params[1] = rectify_params[1] * init_params[0] + init_params[1]

    aligned_led_off_time_ls = led_time_ls.copy()
    aligned_led_off_time_ls = aligned_led_off_time_ls * rectify_params[0] + rectify_params[1]


    plt.figure(figsize=(60, 5))
    plt.plot(pressure_time_ls, pressure_change_mask, label="pressure")
    plt.plot(aligned_led_off_time_ls, led_change_mask*0.98, label="led_aligned")

    plt.legend()
    plt.savefig("tmp.jpg", dpi=600)
    return rectify_params


def rectify_time(main_dir, rectify_params):
    pressure_data_dir_ls = natsorted(glob.glob(os.path.join(main_dir, "pressure_*/*.txt")))
    for pressure_data_dir in pressure_data_dir_ls:
        if '.revised' in pressure_data_dir:
            os.system(f"rm -rf {pressure_data_dir}")
            continue

        save_dir = pressure_data_dir.replace(".txt", ".revised.txt")
        if os.path.exists(save_dir):
            os.system(f"rm -rf {save_dir}")
        

        with open(pressure_data_dir, "r") as f:
            pressure_data_ls = f.readlines()
        time_ls = []
        pressure_ls = []
        last_line = []

        for line in pressure_data_ls:
            if line == last_line:
                continue
            last_line = line

            data = eval(line)
            time_ls.append(int(data[0]))
            pressure_ls.append(data[1:])

        time_ls = np.array(time_ls) / 1000
        pressure_ls = np.array(pressure_ls)

        time_ls = (time_ls - rectify_params[1]) / rectify_params[0]

        data_ls = []
        for i in range(len(time_ls)):
            data_i = [float(time_ls[i].item())] + pressure_ls[i].tolist()
            data_ls.append(data_i)

        np.savetxt(save_dir, data_ls)


if __name__ == "__main__":
    cam_name = "k4a_000619514412"
    main_dir = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices"
    cam_data_dir = glob.glob(os.path.join(main_dir, f"{cam_name}/*.rgb.sync.cropped_led_pulse.pkl"))[0]

    for p in glob.glob(os.path.join(main_dir, f"pressure_2/*.txt")):
        if ".revised" in p:
            os.system(f"rm -rf {p}")
            continue

    pressure_data_dir = glob.glob(os.path.join(main_dir, f"pressure_2/*.txt"))[0]
    
    # save_dir = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices/pressure_2/match_params.pkl"

    with open(cam_data_dir, "rb") as f:
        cam_data = pickle.load(f)
    rel_red_ls = np.array(cam_data)

    with open(pressure_data_dir, "r") as f:
        pressure_data_ls = f.readlines()
    time_ls = []
    pressure_ls = []
    last_line = []
    for line in pressure_data_ls:
        if line == last_line:
            continue
        last_line = line

        data = eval(line)
        time_ls.append(int(data[0]))
        pressure_ls.append(data[1])
    time_ls = np.array(time_ls) / 1000
    pressure_ls = np.array(pressure_ls)


    init_params = np.array([1, 5.5])
    rectify_params = sync_cam_pressure(rel_red_ls, time_ls, pressure_ls, init_params)

    print(rectify_params)
    # rectify_params = np.array([1, 5.5])
    # rel_red_ls[:, 0] = rel_red_ls[:, 0] * rectify_params[0] + rectify_params[1]
    # time_ls = (time_ls - rectify_params[1]) / rectify_params[0]


    plt.figure(figsize=(60, 5))
    plt.plot(time_ls, pressure_ls)
    plt.plot(rel_red_ls[:, 0], rel_red_ls[:, 1])
    plt.savefig("tmp.jpg", dpi=600)


    rectify_time(main_dir, rectify_params)





    # with open(save_dir, "wb") as f:
    #     pickle.dump(rectify_params, f)

