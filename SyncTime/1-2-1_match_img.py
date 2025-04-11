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

    if '.rgb.sync.undistort' in ms_imgdir:
        ms_timestamp_ls = np.loadtxt(ms_imgdir.replace('.rgb.sync.undistort', '.timestamp.sync.revised'))
    elif '.rgb.sync' in ms_imgdir:
        ms_timestamp_ls = np.loadtxt(ms_imgdir.replace('.rgb.sync', '.timestamp.sync.revised'))
    elif '.rgb.undistort' in ms_imgdir:
        ms_timestamp_ls = np.loadtxt(ms_imgdir.replace('.rgb.undistort', '.timestamp.revised'))
    else:
        ms_timestamp_ls = np.loadtxt(ms_imgdir.replace('.rgb', '.timestamp.revised'))

    ms_min, ms_max = ms_timestamp_ls.min(), ms_timestamp_ls.max()
    sub_timestamp_ls_ls = []
    sub_img_p_ls_ls = []
    for sub_imgdir in sub_imgdir_ls:
        sub_img_p_ls = natsort.natsorted(glob.glob(os.path.join(sub_imgdir, "*.jpg")))
        if len(sub_img_p_ls) == 0:
            sub_img_p_ls = natsort.natsorted(glob.glob(os.path.join(sub_imgdir, "*.png")))

        timestamp_path = sub_imgdir.replace('.rgb', '.timestamp.revised').replace('.depth', '.timestamp.revised')
        if not os.path.exists(timestamp_path):
            timestamp_path = sub_imgdir.replace('.rgb.undistort', '.timestamp.revised')
        sub_timestamp_ls = np.loadtxt(timestamp_path)

        sub_timestamp_ls_ls.append(sub_timestamp_ls)
        sub_img_p_ls_ls.append(sub_img_p_ls)

    for sub_timestamp_ls, sub_img_p_ls in zip(sub_timestamp_ls_ls, sub_img_p_ls_ls):
        print(sub_img_p_ls[0])
        for j, (ms_t, ms_img_p) in enumerate(zip(ms_timestamp_ls, ms_img_p_ls)):
            print(j, end='\r')
            diff = sub_timestamp_ls - ms_t
            diff_abs = np.abs(diff)
            ind = np.argmin(diff_abs)
            diff_abs_min = diff_abs[ind]
            diff_min = diff[ind]

            if diff_abs_min < 0.033:
                time_offset = diff_min
                time_offset_format = f"{int(time_offset*1000):03d}"
                sub_img_p = sub_img_p_ls[ind]
                sub_img_dir = os.path.dirname(sub_img_p)+'.sync'
                sub_img_n = os.path.basename(ms_img_p)
                new_n = sub_img_n.replace('.jpg', f'_{time_offset_format}.jpg')
                new_sub_img_p = os.path.join(sub_img_dir, new_n)
                os.makedirs(sub_img_dir, exist_ok=True)
                if os.path.exists(sub_img_p):
                    # shutil.copy(sub_img_p, new_sub_img_p)
                    shutil.move(sub_img_p, new_sub_img_p)
                else:
                    print(f"Already used path: {sub_img_p}")

    if is_rm_origin:
        for sub_imgdir in sub_imgdir_ls:
            os.system(f"rm -rf {sub_imgdir}")


if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
    k4a_name = "k4a_000050215012"
    k4a_imgdir = glob.glob(os.path.join(main_dir, k4a_name, "*.rgb.sync.undistort"))[0]
    fisheye_imgdir = glob.glob(os.path.join(main_dir, "fisheye_INSTA360/*.rgb"))[0]
    realsense_imgdir = glob.glob(os.path.join(main_dir, "realsense_817412070379/*.rgb"))[0]
    realsense_depth_imgdir = glob.glob(os.path.join(main_dir, "realsense_817412070379/*.depth"))[0]
    smartphone_imgdir = glob.glob(os.path.join(main_dir, "smartphone_MI14PRO*/*.rgb.undistort"))[0]
    
    ms_imgdir = k4a_imgdir
    sub_imgdir_ls = [
        realsense_imgdir,
        realsense_depth_imgdir,
        smartphone_imgdir,
        fisheye_imgdir,
    ]
    is_rm_origin = True

    for sub_imgdir in sub_imgdir_ls:
        save_dir = sub_imgdir+'.sync'
        if os.path.exists(save_dir):
            os.system(f"rm -rf {save_dir}")
        os.makedirs(save_dir, exist_ok=True)
    run_imgdir(ms_imgdir, sub_imgdir_ls, is_rm_origin=is_rm_origin)