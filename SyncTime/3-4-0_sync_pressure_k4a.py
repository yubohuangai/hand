import os
import glob
import numpy as np
import natsort



def sync_pressure_k4a(k4a_timestamp_path, pressure_timestamp_path_ls, save_dir):
    k4a_timestamp = np.loadtxt(k4a_timestamp_path)
    pressure_timestamp_ls = []
    for pressure_timestamp_path in pressure_timestamp_path_ls:
        pressure_timestamp = np.loadtxt(pressure_timestamp_path)
        pressure_timestamp_ls.append(pressure_timestamp)

    pressure_sync = []
    for k4a_ts in k4a_timestamp:
        k4a_ts = k4a_ts

        pressure_sync_i = []
        for pressure_timestamp in pressure_timestamp_ls:
            diff = np.abs(k4a_ts - pressure_timestamp[:, 0])
            min_idx = np.argmin(diff)
            min_diff = diff[min_idx]
            if min_diff < 0.03:
                pressure_sync_i.extend(pressure_timestamp[min_idx][1:])
            else:
                pressure_sync_i.extend(np.zeros(12))

        pressure_sync.append(pressure_sync_i)

    pressure_sync = np.array(pressure_sync).astype(np.int32)
    np.savetxt(save_dir, pressure_sync, fmt="%d")

            

if __name__ == "__main__":
    k4a_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4-1_all_device_2/k4a_000050215012"
    k4a_ext = "timestamp.sync"
    k4a_timestamp = glob.glob(os.path.join(k4a_dir, f"*{k4a_ext}"))[0]

    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4-1_all_device_2"
    pressure_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, "pressure/*.revised.txt")))


    save_dir = os.path.join(main_dir, "pressure_sync.txt")
    sync_pressure_k4a(k4a_timestamp, pressure_dir_ls, save_dir)