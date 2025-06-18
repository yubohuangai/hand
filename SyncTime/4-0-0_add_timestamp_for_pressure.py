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


def read_pressure_data(pressure_data_dir):
    with open(pressure_data_dir, "r", encoding="gbk") as f:
        pressure_data_ls = f.readlines()[1:]

    pressure_time_ls = []
    pressure_ls = []
    for p_data in pressure_data_ls:
        p_data = p_data.replace("\n", "")
        p_data = p_data.split(",")
        pressure = p_data[1:]
        pressure = [float(p) for p in pressure]
        # dt = datetime.strptime(p_data[0], "%Y/%m/%d %H:%M:%S.%f")
        dt = datetime.strptime(p_data[0], "%Y/%m/%d %H:%M:%S")
        timestamp = dt.timestamp()
        pressure_time_ls.append(timestamp)
        pressure_ls.append(pressure)
    pressure_time_ls = np.array(pressure_time_ls, dtype=np.int32)
    pressure_ls = np.array(pressure_ls)
    return pressure_time_ls, pressure_ls


def improve_time_ls(time_ls):
    t_unique = np.unique(time_ls)
    improved_time_ls = time_ls.copy().astype(np.float64)
    for i, t in enumerate(t_unique):
        mask = time_ls == t

        num = mask.sum()
        ms = 1 / num
        ms_ls = np.arange(num) * ms
        improved_time_ls[mask] += ms_ls
    return improved_time_ls


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir",
                        type=str,
                        default=r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-1_subject_3/Arden/Arden")
    args = parser.parse_args()
    main_dir = args.main_dir

    # main_dir = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"

    pressure_dir = os.path.join(main_dir, "pressure")

    pressure_csv_ls = natsorted(glob.glob(os.path.join(pressure_dir, "*.csv")))
    for pressure_csv in pressure_csv_ls:
        pressure_init_time_ls, pressure_ls = read_pressure_data(pressure_csv)
        pressure_time_ls = improve_time_ls(pressure_init_time_ls)

        improved_data = np.concatenate([pressure_time_ls.reshape(-1, 1), pressure_ls], axis=1)
        save_path = pressure_csv.replace(".csv", ".improved")
        np.savetxt(save_path, improved_data, fmt="%.3f")
