import pickle
import os
import numpy as np
import matplotlib.pyplot as plt


from sklearn.neighbors import NearestNeighbors


def detect_led_pulse(rel_red_ls):
    time_ls = np.arange(len(rel_red_ls)) * 1 / 30 * 1000
    change_th = rel_red_ls.min() * 0.5
    change_mask = rel_red_ls < change_th
    change_mask = np.logical_xor(change_mask[1:], change_mask[:-1])
    change_mask = np.concatenate([[False], change_mask])
    return time_ls, change_mask


def detect_pressure_pulse(pressure_ls):
    change_th = 50
    change_mask = np.abs(pressure_ls) > change_th
    change_mask = np.logical_xor(change_mask[1:], change_mask[:-1])
    change_mask = np.concatenate([[False], change_mask])
    return change_mask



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
        weight = (diff / diff.mean()) ** 2
        weight = weight / weight.sum()

        src_pts__ = src_pts_ * weight
        src2tgt_pts__ = src2tgt_pts * weight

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



def sync_cam_pressure(rel_red_ls, pressure_time_ls, pressure_ls):
    led_time_ls, led_change_mask = detect_led_pulse(rel_red_ls)
    pressure_change_mask = detect_pressure_pulse(pressure_ls)

    led_change_time_ls = led_time_ls[led_change_mask]
    pressure_change_time_ls = pressure_time_ls[pressure_change_mask]

    _, rectify_params = ICP_align(led_change_time_ls, pressure_change_time_ls)
    aligned_led_off_time_ls = led_time_ls.copy()
    aligned_led_off_time_ls = aligned_led_off_time_ls * rectify_params[0] + rectify_params[1]


    # plt.plot(led_time_ls, led_change_mask, label="led")
    plt.plot(pressure_time_ls, pressure_change_mask, label="pressure")
    plt.plot(aligned_led_off_time_ls, led_change_mask, label="led_aligned")

    plt.legend()
    plt.show()

    return rectify_params


if __name__ == "__main__":
    cam_data_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\cropped_led_pulse.pkl"
    pressure_data_dir = r"C:\JunZhou\project\data\device_pressure_4\calib_pressure_2\pressure_2\2025-02-07_17-43-15.pkl"
    save_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\cam_pressure_rectify_params.pkl"

    with open(cam_data_dir, "rb") as f:
        cam_data = pickle.load(f)
    rel_red_ls = np.array(cam_data)

    with open(pressure_data_dir, "rb") as f:
        save_data = pickle.load(f)
        time_ls = np.array(save_data["time_ls"])
        pressure_ls = np.array(save_data["pressure_ls"])

    rectify_params = sync_cam_pressure(rel_red_ls, time_ls, pressure_ls)

    with open(save_dir, "wb") as f:
        pickle.dump(rectify_params, f)

