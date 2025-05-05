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


def improve_time_ls(time_ls):
    t_unique = np.unique(time_ls)
    improved_time_ls = time_ls.copy().astype(np.float32)
    for i, t in enumerate(t_unique):
        mask = time_ls == t

        num = mask.sum()
        ms = 1 / num
        ms_ls = np.arange(num) * ms
        improved_time_ls[mask] += ms_ls
    return improved_time_ls


if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Alex_grasp"
    sync_line1 = [425, -1, 520]
    sync_line2 = [-1, 754, 810]

    pressure_dir = os.path.join(main_dir, "pressure")

    pressure_path_ls = natsorted(glob.glob(os.path.join(pressure_dir, "*.improved")))

    pressure_1 = np.loadtxt(pressure_path_ls[0])
    pressure_1_time_ls = pressure_1[:, 0]
    pressure_1_data = pressure_1[:, 1:]

    pressure_2 = np.loadtxt(pressure_path_ls[1])
    pressure_2_time_ls = pressure_2[:, 0]
    pressure_2_data = pressure_2[:, 1:]

    pressure_3 = np.loadtxt(pressure_path_ls[2])
    pressure_3_time_ls = pressure_3[:, 0]
    pressure_3_data = pressure_3[:, 1:]

    diff_13 = pressure_1_time_ls[sync_line1[0]] - pressure_3_time_ls[sync_line1[2]]
    pressure_3_time_ls = pressure_3_time_ls + diff_13

    diff_12 = pressure_3_time_ls[sync_line2[2]] - pressure_2_time_ls[sync_line2[1]]
    pressure_2_time_ls = pressure_2_time_ls + diff_12

    start_time = max(pressure_1_time_ls[0], pressure_2_time_ls[0], pressure_3_time_ls[0])
    end_time = min(pressure_1_time_ls[-1], pressure_2_time_ls[-1], pressure_3_time_ls[-1])

    t_ls = []
    p_ls = []
    t = start_time
    while 1:
        p1_close_idx = np.argmin(np.abs(pressure_1_time_ls - t))
        p2_close_idx = np.argmin(np.abs(pressure_2_time_ls - t))
        p3_close_idx = np.argmin(np.abs(pressure_3_time_ls - t))

        p1 = pressure_1_data[p1_close_idx]
        p2 = pressure_2_data[p2_close_idx]
        p3 = pressure_3_data[p3_close_idx]

        p = np.concatenate([p1, p2, p3], axis=0)
        t_ls.append(t)
        p_ls.append(p)

        t += 1 / 30.

        if t > end_time:
            break

    t_ls = np.array(t_ls)
    p_ls = np.array(p_ls)

    t_ls = t_ls - t_ls[0]
    data_cat = np.concatenate([t_ls.reshape(-1, 1), p_ls], axis=1)
    np.savetxt(os.path.join(main_dir, "pressure/pressure.improved.cat"), data_cat, fmt="%.3f")
