import os
import shutil
from tqdm import tqdm
from natsort import natsorted
import glob
import natsort
import numpy as np


def split_pressure(sync_pressure_path, split_dt):
    pressure_data = np.loadtxt(sync_pressure_path)
    for split_dt_name, split_id in split_dt.items():
        split_start, split_end = split_id
        split_pressure = pressure_data[split_start:split_end+1]
        print(sync_pressure_path.replace('.txt', f'.{split_dt_name}.txt'), split_pressure)
        print(split_pressure.shape)
        np.savetxt(sync_pressure_path.replace('.txt', f'.{split_dt_name}.txt'), split_pressure)


if __name__ == "__main__":
    # ext = '.depth_aligned.sync.undistort'
    ext = '.txt'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices"
    sync_pressure = os.path.join(main_dir, "pressure_sync.txt")

    if not os.path.exists(sync_pressure):
        raise ValueError(f'No sync pressure found in {main_dir}')

    split_dt = {
        'split_0_cheezit': [5300, 6900],
        'split_1_drill': [7200, 9900],
    }
    is_rm_origin = False


    split_dt_ls = [split_dt]
    is_rm_origin_ls = [is_rm_origin]

    split_pressure(sync_pressure, split_dt)
