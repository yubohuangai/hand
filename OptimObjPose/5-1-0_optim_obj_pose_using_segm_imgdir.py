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
    print("Consider add time offset for other cameras! " * 3)
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun"
    device_ls = [0]
    
    split_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, "1-0_split", "*")))

    init_pose_ls = {
        "split_0_cylinder_1":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -5.00556958e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  7.85749815e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.37197283e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_1_cylinder_3":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -6.14693289e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  7.30876227e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.51709963e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_2_cylinder_4":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -5.44517601e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  7.63249529e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.49013035e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_3_tenderflake":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -5.71775606e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  1.16119987e+02],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.63363130e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_4_mustard":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -4.44736530e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  5.74606821e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.64197786e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_5_shampool":
        [[ 3.75267790e-01, -9.26440902e-01, -2.96873806e-02, -5.75506252e+01],
        [-2.39702151e-01, -6.60564529e-02, -9.68596626e-01,  4.21909214e+01],
        [ 8.95386489e-01,  3.70599245e-01, -2.46858736e-01,  5.51516019e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_6_tablesalt":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -5.22716906e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  6.63551530e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.51987995e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_7_cheezit":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -6.11546183e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  6.51138377e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.49631571e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_8_hungryjack":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -4.91897749e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  3.64843017e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.46769370e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_9_drill_2":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -6.10847499e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  2.02889242e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.30119466e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_10_tide":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -6.93572323e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  4.49152933e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.44087572e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
    }


    cmd_ls = []
    for split_dir in split_dir_ls:
        img_dir = os.path.dirname(split_dir)
        split_name = os.path.basename(split_dir)
        init_pose = init_pose_ls[split_name]
        init_pose = str(init_pose)
        cmd = f"python 5-0-0_optim_obj_pose_using_segm.py --img_dir {split_dir} --init_pose \"{init_pose}\""
        cmd_ls.append(cmd)

    parallel_run(cmd_ls, device_ls)
