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
    # ext = '.depth_aligned.sync.undistort'
    ext = 'pressure.improved.cat.revised.denoise.reorder'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"
    main_camera = "k4a_000050215012"
    sync_pressure = os.path.join(main_dir, "pressure", ext)

    if not os.path.exists(sync_pressure):
        raise ValueError(f'No sync pressure found in {main_dir}')

    split_dt = {
        'split_0_cylinder_1': [3471, 5444],
        'split_1_cylinder_3': [5711, 7499],
        'split_2_cylinder_4': [7707, 9237],
        'split_3_tenderflake': [9587, 11057],
        'split_4_mustard': [11368, 13095],
        'split_5_shampool': [13454, 15137],
        "split_6_tablesalt": [15574, 17124],
        "split_7_cheezit": [17636, 19547],
        "split_8_hungryjack": [19716, 21557],
        "split_9_drill": [20085, 24623],
        "split_10_tide": [25268, 26990],
    }
    for k, v in split_dt.items(): ##########
        split_dt[k] = [v[0], v[1]]
    is_rm_origin = False

    main_timestamp = glob.glob(os.path.join(main_dir, main_camera, '*.timestamp.sync.revised'))[0]
    main_timestamp = np.loadtxt(main_timestamp)

    split_pressure(sync_pressure, split_dt, main_timestamp)
