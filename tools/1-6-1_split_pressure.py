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

        split_pressure = pressure[mask]
        split_timestamp = pressure_timestamp[mask]

        os.makedirs(os.path.join(main_dir, '1-0_split', split_dt_name, 'pressure'), exist_ok=True)

        save_path = os.path.join(main_dir, '1-0_split', split_dt_name, 'pressure', 'pressure.txt')
        np.savetxt(save_path, split_pressure, fmt='%3f')

        save_path = os.path.join(main_dir, '1-0_split', split_dt_name, 'pressure', 'timestamp.txt')
        np.savetxt(save_path, split_timestamp, fmt='%3f')


if __name__ == "__main__":
    # ext = '.depth_aligned.sync.undistort'
    ext = 'pressure.improved.cat.scaled.revised.denoise.reorder'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-1_subject_3/Arden/Arden"
    main_camera = "k4a_000050215012"
    sync_pressure = os.path.join(main_dir, "pressure", ext)

    if not os.path.exists(sync_pressure):
        raise ValueError(f'No sync pressure found in {main_dir}')

    split_dt = {
        'split_0_cylinder_1': [5328, 6454],
        'split_1_cylinder_3': [6674, 7958],
        'split_2_cylinder_4': [8210, 9403],
        'split_3_juice': [13446, 14815],
        'split_4_tenderflake': [15072, 16294],
        'split_5_mustard': [18156, 19464],
        'split_6_shampool': [20632, 21929],
        "split_7_tablesalt": [25445, 27069],
        "split_8_cheezit": [27728, 28858],
        "split_9_drill": [29291, 30623],
        "split_10_hungryjack": [31096, 32102],
        "split_11_tide": [32427, 33641],
    }
    for k, v in split_dt.items():  ##########
        split_dt[k] = [v[0], v[1]]
    is_rm_origin = False

    main_timestamp = glob.glob(os.path.join(main_dir, main_camera, '*.timestamp.sync.revised'))[0]
    main_timestamp = np.loadtxt(main_timestamp)

    split_pressure(sync_pressure, split_dt, main_timestamp)
