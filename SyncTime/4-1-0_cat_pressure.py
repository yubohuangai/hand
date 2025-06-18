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


def sync_pressure(
    sync_line1,
    sync_line2,
    pressure_1_time_ls,
    pressure_1_data,
    pressure_2_time_ls,
    pressure_2_data,
    pressure_3_time_ls,
    pressure_3_data,
):
    sync_line1 = np.array(sync_line1)
    sync_line2 = np.array(sync_line2)
    device_idx = np.arange(len(sync_line1))

    pressure_time_ls = [pressure_1_time_ls, pressure_2_time_ls, pressure_3_time_ls]
    pressure_data = [pressure_1_data, pressure_2_data, pressure_3_data]

    sync_line1_mask = sync_line1 != -1
    sync_line2_mask = sync_line2 != -1

    common_idx = np.logical_and(sync_line1_mask, sync_line2_mask)
    common_idx = device_idx[common_idx][0]

    other_1_idx = device_idx[sync_line1_mask]
    other_1_idx = other_1_idx[other_1_idx != common_idx][0]
    other_2_idx = device_idx[sync_line2_mask]
    other_2_idx = other_2_idx[other_2_idx != common_idx][0]

    common_time_ls = pressure_time_ls[common_idx]
    common_data = pressure_data[common_idx]
    other_1_time_ls = pressure_time_ls[other_1_idx]
    other_1_data = pressure_data[other_1_idx]
    other_2_time_ls = pressure_time_ls[other_2_idx]
    other_2_data = pressure_data[other_2_idx]

    other_1_to_common_time_ls = pressure_time_ls[common_idx][sync_line1[common_idx]] - pressure_time_ls[other_1_idx][sync_line1[other_1_idx]]
    other_2_to_common_time_ls = pressure_time_ls[common_idx][sync_line2[common_idx]] - pressure_time_ls[other_2_idx][sync_line2[other_2_idx]]

    other_1_sync_time_ls = other_1_time_ls + other_1_to_common_time_ls
    other_2_sync_time_ls = other_2_time_ls + other_2_to_common_time_ls

    start_time = max(common_time_ls[0], other_1_sync_time_ls[0], other_2_sync_time_ls[0])
    end_time = min(common_time_ls[-1], other_1_sync_time_ls[-1], other_2_sync_time_ls[-1])


    recover_index = np.array([common_idx, other_1_idx, other_2_idx])
    recover_index = np.argsort(recover_index)

    t = start_time
    t_ls = []
    p_ls = []
    while 1:
        common_close_idx = np.argmin(np.abs(common_time_ls - t))
        other_1_close_idx = np.argmin(np.abs(other_1_sync_time_ls - t))
        other_2_close_idx = np.argmin(np.abs(other_2_sync_time_ls - t))

        common_data = pressure_data[common_idx][common_close_idx]
        other_1_data = pressure_data[other_1_idx][other_1_close_idx]
        other_2_data = pressure_data[other_2_idx][other_2_close_idx]

        t_data = np.stack([common_data, other_1_data, other_2_data], axis=0)
        t_data = t_data[recover_index].reshape(-1)
        t_ls.append(t)
        p_ls.append(t_data)
        
        t += 1 / 30.
        
        if t > end_time:
            break
    
    t_ls = np.array(t_ls)
    p_ls = np.array(p_ls)
    return t_ls, p_ls

if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-1_subject_3/Arden/Arden"
    sync_line1 = [248, 278, -1]
    sync_line2 = [586, -1, 699]
    # sync_line1 = [319, -1, 736]
    # sync_line2 = [637, 359, -1]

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

    t_ls, p_ls = sync_pressure(
        sync_line1,
        sync_line2,
        pressure_1_time_ls,
        pressure_1_data,
        pressure_2_time_ls,
        pressure_2_data,
        pressure_3_time_ls,
        pressure_3_data,
    )
    # exit()

    # diff_13 = pressure_1_time_ls[sync_line1[0]] - pressure_3_time_ls[sync_line1[2]]
    # pressure_3_time_ls = pressure_3_time_ls + diff_13

    # diff_12 = pressure_3_time_ls[sync_line2[2]] - pressure_2_time_ls[sync_line2[1]]
    # pressure_2_time_ls = pressure_2_time_ls + diff_12

    # start_time = max(pressure_1_time_ls[0], pressure_2_time_ls[0], pressure_3_time_ls[0])
    # end_time = min(pressure_1_time_ls[-1], pressure_2_time_ls[-1], pressure_3_time_ls[-1])

    # t_ls = []
    # p_ls = []
    # t = start_time
    # while 1:
    #     p1_close_idx = np.argmin(np.abs(pressure_1_time_ls - t))
    #     p2_close_idx = np.argmin(np.abs(pressure_2_time_ls - t))
    #     p3_close_idx = np.argmin(np.abs(pressure_3_time_ls - t))

    #     p1 = pressure_1_data[p1_close_idx]
    #     p2 = pressure_2_data[p2_close_idx]
    #     p3 = pressure_3_data[p3_close_idx]

    #     p = np.concatenate([p1, p2, p3], axis=0)
    #     t_ls.append(t)
    #     p_ls.append(p)

    #     t += 1 / 30.

    #     if t > end_time:
    #         break

    t_ls = np.array(t_ls)
    p_ls = np.array(p_ls)

    t_ls = t_ls - t_ls[0]
    data_cat = np.concatenate([t_ls.reshape(-1, 1), p_ls], axis=1)
    np.savetxt(os.path.join(main_dir, "pressure/pressure.improved.cat"), data_cat, fmt="%.3f")
