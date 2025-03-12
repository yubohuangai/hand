import numpy as np
import os
import natsort
import glob
import tqdm
import shutil

def run_imgdir(ms_imgdir, sub_imgdir_ls, is_rm_origin=True):
    ms_img_p_ls = natsort.natsorted(glob.glob(os.path.join(ms_imgdir, "*.jpg")))
    if len(ms_img_p_ls) == 0:
        ms_img_p_ls = natsort.natsorted(glob.glob(os.path.join(ms_imgdir, "*.png")))
    ms_timestamp_ls = np.loadtxt(ms_imgdir.replace('.rgb.sync', '.timestamp.sync.revised'))

    ms_min, ms_max = ms_timestamp_ls.min(), ms_timestamp_ls.max()
    sub_timestamp_ls_ls = []
    sub_img_p_ls_ls = []
    for sub_imgdir in sub_imgdir_ls:
        sub_img_p_ls = natsort.natsorted(glob.glob(os.path.join(sub_imgdir, "*.jpg")))
        if len(sub_img_p_ls) == 0:
            sub_img_p_ls = natsort.natsorted(glob.glob(os.path.join(sub_imgdir, "*.png")))
        sub_timestamp_ls = np.loadtxt(sub_imgdir.replace('.rgb', '.timestamp.revised').replace('.depth', '.timestamp.revised'))

        sub_timestamp_ls_ls.append(sub_timestamp_ls)
        sub_img_p_ls_ls.append(sub_img_p_ls)



    for ms_t, ms_img_p in zip(ms_timestamp_ls, ms_img_p_ls):
        for sub_timestamp_ls, sub_img_p_ls in zip(sub_timestamp_ls_ls, sub_img_p_ls_ls):
            diff = np.abs(sub_timestamp_ls - ms_t)
            ind = np.argmin(diff)
            diff = diff[ind]
            if diff < 0.008:
                sub_img_p = sub_img_p_ls[ind]
                sub_img_dir = os.path.dirname(sub_img_p)+'.sync'
                sub_img_n = os.path.basename(ms_img_p)
                new_sub_img_p = os.path.join(sub_img_dir, sub_img_n)
                os.makedirs(sub_img_dir, exist_ok=True)
                shutil.copy(sub_img_p, new_sub_img_p)
                # shutil.move(sub_img_p, new_sub_img_p)

    if is_rm_origin:
        for sub_imgdir in sub_imgdir_ls:
            os.system(f"rm -rf {sub_imgdir}")


if __name__ == "__main__":
    ms_imgdir = '/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices/k4a_000623301312/2025-03-06_11-00-53.rgb.sync'
    sub_imgdir_ls = [
        # '/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices/smartphone_MI14PRO/VID_20250306_120329.rgb',
        # '/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices/realsense_817412070379/2025-12-04_12-10-25.rgb',
        # '/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices/realsense_817412070379/2025-12-04_12-10-25.depth',
        '/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices/fisheye_INSTA360X4/PRO_VID_20250306_130450_00_026.rgb'
    ]
    is_rm_origin = False

    for sub_imgdir in sub_imgdir_ls:
        save_dir = sub_imgdir+'.sync'
        if os.path.exists(save_dir):
            os.system(f"rm -rf {save_dir}")
        os.makedirs(save_dir, exist_ok=True)
    run_imgdir(ms_imgdir, sub_imgdir_ls, is_rm_origin=is_rm_origin)