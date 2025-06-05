import os
import shutil
from tqdm import tqdm
from natsort import natsorted
import glob
import natsort
import numpy as np


def split_pressure(sync_pressure_path, split_dt, main_timestamp):
    pressure_data = np.loadtxt(sync_pressure_path)
    pressure_timestamp = pressure_data[:, 0]
    pressure = pressure_data[:, 1:]

    for split_dt_name, split_id in split_dt.items():
        split_start, split_end = split_id
        split_start_ts = main_timestamp[split_start]
        split_end_ts = main_timestamp[split_end]
        
        mask = (pressure_timestamp >= split_start_ts) & (pressure_timestamp <= split_end_ts)

        split_pressure = pressure_data[mask]
        
        save_path = os.path.join(main_dir, '1-0_split', split_dt_name, 'pressure.txt')
        np.savetxt(save_path, split_pressure, fmt='%3f')


if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"
    main_camera = "k4a_000050215012"
    sync_pressure_p = os.path.join(main_dir, "pressure", "pressure.improved.cat.revised.denoise.reorder")
    sync_pressure = np.loadtxt(sync_pressure_p)

    split_dir_ls = natsorted(glob.glob(os.path.join(main_dir, '1-0_split', '*')))
    for split_dir in split_dir_ls:
        split_timestamp_p = os.path.join(split_dir, main_camera, 'timestamp.txt')
        split_timestamp = np.loadtxt(split_timestamp_p)
        start_time = split_timestamp[0]
        end_time = split_timestamp[-1]

        mask1 = (sync_pressure[:, 0] >= start_time) 
        mask2 = (sync_pressure[:, 0] <= end_time)
        mask = mask1 & mask2
        split_pressure = sync_pressure[mask]
        
        split_pressure_time = split_pressure[:, 0]
        split_pressure = split_pressure[:, 1:]
        split_pressure = split_pressure.astype(np.int32)

        save_timestamp_path = split_timestamp_p.replace(main_camera, "pressure")
        save_pressure_path = split_timestamp_p.replace(main_camera, "pressure").replace("timestamp", "pressure")
        os.makedirs(os.path.dirname(save_timestamp_path), exist_ok=True)
        print(save_timestamp_path, save_pressure_path)
        np.savetxt(save_timestamp_path, split_pressure_time, fmt='%3f')
        np.savetxt(save_pressure_path, split_pressure, fmt='%04d')

