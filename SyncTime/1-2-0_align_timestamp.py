import numpy as np
import os
import natsort
import glob
import tqdm


def run_imgdir(ms_imgdir, sub_imgdir_ls):
    ms_img_p_ls = natsort.natsorted(glob.glob(os.path.join(ms_imgdir, "*.png")))
    ms_timestamp_ls = np.loadtxt(ms_imgdir.replace('.rgb', '.timestamp_revised'))

    ms_min, ms_max = ms_timestamp_ls.min(), ms_timestamp_ls.max()
    sub_timestamp_ls_ls = []
    sub_img_p_ls_ls = []
    sub_min_ls = []
    sub_max_ls = []
    for sub_imgdir in sub_imgdir_ls:
        sub_img_p_ls = natsort.natsorted(glob.glob(os.path.join(sub_imgdir, "*.png")))
        sub_timestamp_ls = np.loadtxt(sub_imgdir.replace('.rgb', '.timestamp_revised'))

        sub_timestamp_ls_ls.append(sub_timestamp_ls)
        sub_img_p_ls_ls.append(sub_img_p_ls)
        sub_min_ls.append(sub_timestamp_ls.min())
        sub_max_ls.append(sub_timestamp_ls.max())

    time_start = max(ms_min, *sub_min_ls)
    time_end = min(ms_max, *sub_max_ls)
    
    i = 0
    for ms_i, ms_t in tqdm.tqdm(enumerate(ms_timestamp_ls)):
        if ms_t > time_start and ms_t < time_end:
            ms_img_p = ms_img_p_ls[ms_i]
            new_dir_name = os.path.dirname(ms_img_p).replace('.rgb', '.rgb.sync')
            os.makedirs(new_dir_name, exist_ok=True)
            new_ms_img_p = os.path.join(new_dir_name, f"{i:06d}.png")
            os.system(f"cp {ms_img_p} {new_ms_img_p}")
            for sub_i, sub_timestamp_ls in enumerate(sub_timestamp_ls_ls):
                diff = np.abs(sub_timestamp_ls - ms_t)
                ind = np.argmin(diff)
                sub_img_p = sub_img_p_ls_ls[sub_i][ind]
                new_dir_name = os.path.dirname(sub_img_p).replace('.rgb', '.rgb.sync')
                new_sub_img_p = os.path.join(new_dir_name, f"{i:06d}.png")
                os.makedirs(new_dir_name, exist_ok=True)
                os.system(f"cp {sub_img_p} {new_sub_img_p}")
            i += 1


if __name__ == "__main__":
    ms_imgdir = '/Users/jun/Downloads/TestFisheye/Mi14P_Instra.rgb'
    sub_imgdir_ls = [
        '/Users/jun/Downloads/TestFisheye/Instra_Mi14P.rgb',
    ]
    run_imgdir(ms_imgdir, sub_imgdir_ls)