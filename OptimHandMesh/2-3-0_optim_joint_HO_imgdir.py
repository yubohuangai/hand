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
        thread_manager[thread_id] = threading.Thread(target=run_cmd,
                                                     args=(device_id,
                                                           cmd_ls[t]))
        thread_manager[thread_id].start()


def run_cmd(device_id, cmd):
    cmd_i = f"CUDA_VISIBLE_DEVICES={device_id} {cmd}"
    print(f"Running command: \n\t{cmd_i}")
    os.system(cmd_i)


if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/subject_10/yi"
    # mano_betas_path = os.path.join(main_dir, "2-1_global_data", "mano_betas.txt")
    # mano_betas_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-2_optimized_hand_shape/Jun.txt"

    device_ls = [1, 2]

    split_dir_ls = natsort.natsorted(
        glob.glob(os.path.join(main_dir, "1-0_split", "*")))

    cmd_ls = []
    for i, split_dir in enumerate(split_dir_ls):
        img_dir = os.path.dirname(split_dir)
        split_name = os.path.basename(split_dir)
        obj_name = split_name.split("_")
        if len(obj_name) == 3:
            obj_name = obj_name[2]
        else:
            obj_name = obj_name[2] + "_" + obj_name[3]

        obj_name = obj_name + "_align.obj_fps_2048.npy"
        obj_path = os.path.join(
            "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/XElement_3D_Scanner",
            obj_name)
        cmd = f"python 2-2-3_optim_joint_HO.py --img_dir {split_dir}"
        cmd_ls.append(cmd)
    
    # _cmd_ls = []
    # for cmd in cmd_ls:
    #     if "split_11" in cmd:
    #         _cmd_ls.append(cmd)
    # cmd_ls = _cmd_ls

    parallel_run(cmd_ls, device_ls)
