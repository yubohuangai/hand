import os
import natsort
import glob
from collections import defaultdict
import threading


def run_cmd(mask_ext, mask_dir, device, i):
    cmd = f"python 4-0-0_optim_obj_pose.py --mask_ext '{mask_ext}' --main_dir '{main_dir}' --device 'cuda:{device}'"
    print('\t', cmd)
    os.system(cmd)


if __name__ == "__main__":

    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
    max_load = 10
    device_ls = [0, 1, 2]

    device_dt = defaultdict(list)
    for i in range(100):
        mask_ext = f".rgb.sync.undistort.split_{i}_*.obj_mask"
        mask_dir = glob.glob(os.path.join(main_dir, f"k4a_000050215012/*{mask_ext}"))

        if len(mask_dir) == 0:
            continue

        mask_dir = mask_dir[0]
        if 'drill_1' in mask_dir:
            continue
        mask_ext = mask_dir.split('.rgb')
        mask_ext = '.rgb' + mask_ext[1]

        device_i = i % len(device_ls)
        if len(device_dt[device_ls[device_i]]) < max_load:
            thread = threading.Thread(target=run_cmd, args=(mask_ext, mask_dir, device_ls[device_i], i))
            thread.start()
            device_dt[device_ls[device_i]].append(thread)
        else:
            print(f"Device {device_ls[device_i]} is busy, waiting for task {device_dt[device_ls[device_i]][0]} to finish...")
            device_dt[device_ls[device_i]][0].join()
            device_dt[device_ls[device_i]].pop(0)

            print(f"Device {device_ls[device_i]} is free, running task...")
            thread = threading.Thread(target=run_cmd, args=(mask_ext, mask_dir, device_ls[device_i], i))
            thread.start()
            device_dt[device_ls[device_i]].append(thread)
    

    for device in device_dt:
        for thread in device_dt[device]:
            thread.join()
