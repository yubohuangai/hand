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
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Alex/Alex_grasp"
    device_ls = [2] # only one GPU is fast
    
    split_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, "1-0_split", "*")))

    init_pose_ls = {
        "split_0_cylinder_1":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -6.21793125e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  8.04598327e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.12733733e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_1_cylinder_3":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -7.37597091e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  8.72824671e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  4.96352461e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_2_cylinder_4":
        [[-3.96969153e-01,  9.17300582e-01, -3.12271250e-02, -5.73769895e+01],
        [ 2.32223326e-01,  6.74644658e-02, -9.70319985e-01,  8.05508598e+01],
        [-8.87968366e-01, -3.92438769e-01, -2.39799904e-01,  5.17923089e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_3_mustard":
        [[ 8.73404020e-01,  4.86184668e-01, -2.81049073e-02, -6.15068568e+01],
        [ 7.56914645e-02, -1.92532082e-01, -9.78367109e-01,  6.95654846e+01],
        [-4.81078184e-01,  8.52382465e-01, -2.04958324e-01,  5.03630932e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_4_tenderflake":
        [[ 8.63551016e-01,  5.03245866e-01, -3.19881263e-02, -5.66570334e+01],
        [ 8.98526019e-02, -2.15983662e-01, -9.72253860e-01,  1.23328142e+02],
        [-4.96191648e-01,  8.36716592e-01, -2.31730861e-01,  5.44448280e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_5_shampool":
        [[ 9.10496895e-01,  4.12911539e-01, -2.23487265e-02, -6.68617557e+01],
        [ 9.38565274e-02, -2.58990360e-01, -9.61308975e-01,  5.44525044e+01],
        [-4.02723673e-01,  8.73171263e-01, -2.74564361e-01,  4.98252932e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_7_juice":
        [[-9.56256896e-01, -2.91912122e-01, -1.89752898e-02, -7.43677232e+01],
        [-4.78588968e-02,  2.20110857e-01, -9.74300127e-01,  3.92362913e+01],
        [ 2.88586684e-01, -9.30773079e-01, -2.24453117e-01,  4.96794402e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_8_tablesalt":
        [[-9.59005589e-01, -2.83044978e-01,  1.39219367e-02, -5.42184405e+01],
        [-8.10595306e-02,  2.26906635e-01, -9.70537342e-01,  6.32868090e+01],
        [ 2.71546741e-01, -9.31879241e-01, -2.40548224e-01,  5.52879864e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_9_cheezit":
        [[ 8.95933468e-01,  4.43548578e-01, -2.38302431e-02, -5.24438809e+01],
        [ 9.26342038e-02, -2.39044653e-01, -9.66579825e-01,  6.45495360e+01],
        [-4.34421599e-01,  8.63783719e-01, -2.55255874e-01,  5.31945288e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_10_hungryjack":
        [[ 8.13924260e-01,  5.80725540e-01, -1.68862619e-02, -7.40327508e+01],
        [ 1.13446977e-01, -1.87374972e-01, -9.75715329e-01,  5.11706262e+01],
        [-5.69786874e-01,  7.92242682e-01, -2.18390592e-01,  5.04946668e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_11_drill":
        [[-8.08390906e-01, -5.84265664e-01, -7.16782861e-02, -6.29000175e+01],
        [-7.11680762e-02,  2.17883067e-01, -9.73376635e-01,  2.86090251e+01],
        [ 5.84328031e-01, -7.81767615e-01, -2.17715753e-01,  4.93112970e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
        "split_12_tide":
        [[-8.04484000e-01, -5.90407465e-01,  6.49962980e-02, -5.63780362e+01],
        [-2.11575857e-01,  1.82590707e-01, -9.60154306e-01,  4.95884053e+01],
        [ 5.55014550e-01, -7.86180424e-01, -2.71807268e-01,  5.15614734e+02],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]],
    }


    cmd_ls = []
    for i, split_dir in enumerate(split_dir_ls):
        # if i not in [2, 10]:
        if i not in [10]:
            continue
        img_dir = os.path.dirname(split_dir)
        split_name = os.path.basename(split_dir)
        init_pose = init_pose_ls[split_name]
        init_pose = str(init_pose)
        cmd = f"python 6-0-0_optim_obj_pose_using_segm.py --img_dir {split_dir} --init_pose \"{init_pose}\""
        cmd_ls.append(cmd)

    parallel_run(cmd_ls, device_ls)
