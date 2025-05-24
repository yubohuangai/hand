import os
import glob
import natsort
import cv2
import numpy as np
import threading
import time


def wait_device(thread_manager):
    while True:
        for thread_id in thread_manager:
            if thread_manager[thread_id] is None:
                return thread_id
            else:
                if not thread_manager[thread_id].is_alive():
                    return thread_id
        else:
            time.sleep(1)


def parallel_run(cmd_ls, device_ls):
    thread_manager = {}
    for i in range(len(device_ls)):
        thread_manager[i] = None

    for t in range(len(cmd_ls)):
        thread_id = wait_device(thread_manager)
        device_id = device_ls[thread_id]
        thread_manager[thread_id] = threading.Thread(target=run_cmd, args=(device_id, cmd_ls[t]))
        thread_manager[thread_id].start()


def run_cmd(device_id, cmd):
    cmd_i = f"CUDA_VISIBLE_DEVICES={device_id} {cmd}"
    print(f"Running command: \n\t{cmd_i}")
    os.system(cmd_i)


if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Alex_grasp"
    camera_name = "k4a_000050215012"
    device_ls = [2]

    split_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, "1-0_split", "*")))

    cmd_ls = []
    for i, split_dir in enumerate(split_dir_ls):
        img_dir = os.path.dirname(split_dir)
        split_name = os.path.basename(split_dir)
        cam_dir = os.path.join(split_dir, camera_name)

        cmd = f"python 3-0-0_viz_camera.py --cam_dir {cam_dir}"

        cmd_ls.append(cmd)
        print(cmd)
        exit()

    parallel_run(cmd_ls, device_ls)
