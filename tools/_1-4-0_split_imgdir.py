import os
import shutil
from tqdm import tqdm
from natsort import natsorted
import glob
import natsort
import multiprocessing as mp


def split_imgdir(imgdir, split_dt, is_rm_origin=True):
    for split_dt_name, split_id in split_dt.items():
        if split_id is None:
            continue

        split_start, split_end = split_id
        sep = imgdir.split('/')

        if '.rgb' in imgdir:
            mod = 'rgb'
        elif '.depth' in imgdir:
            mod = 'depth'
        else:
            raise ValueError(f'Unknown image type: {imgdir}')

        split_img_dir = '/'+os.path.join(*sep[:-2], '1-0_split', f'{split_dt_name}', sep[-2], mod)

        if os.path.exists(split_img_dir):
            os.system(f'rm -rf {split_img_dir}')
        os.makedirs(split_img_dir, exist_ok=True)
        for i in range(split_start, split_end+1):
            print(i)
            # if os.path.exists(os.path.join(imgdir, f"{i:06d}.png")):
            #     name = f"{i:06d}.png"
            # elif os.path.exists(os.path.join(imgdir, f"{i:06d}.jpg")):
            #     name = f"{i:06d}.jpg"
            # else:
            #     continue
            
            _src = os.path.join(imgdir, f"{i:06d}*.png")
            src_p = glob.glob(_src) + glob.glob(_src.replace('.png', '.jpg'))
            if len(src_p) == 0:
                continue
            src_p = src_p[0]
            name = os.path.basename(src_p)

            src_p = os.path.join(imgdir, name)
            dst_p = os.path.join(split_img_dir, name)
            # shutil.move(src_p, dst_p)
            shutil.copy(src_p, dst_p)

    if is_rm_origin:
        shutil.rmtree(imgdir)


if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
    k4a_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a*/*.rgb.sync.undistort")))
    k4a_depth_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a*/*.depth_aligned.sync.undistort")))
    fisheye_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"fisheye*/*.rgb.sync")))
    realsense_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"realsense*/*.rgb.sync")))
    realsense_depth_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"realsense*/*.depth.sync")))
    smartphone_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"smartphone*/*.rgb.sync")))
    img_dir_ls = k4a_img_dir_ls + k4a_depth_img_dir_ls + fisheye_img_dir_ls + realsense_img_dir_ls + realsense_depth_img_dir_ls + smartphone_img_dir_ls

    for img_dir in img_dir_ls:
        print(img_dir)
    print('total: ', len(img_dir_ls))

    if len(img_dir_ls) == 0:
        raise ValueError(f'No image found in {main_dir}')

    split_dt = {
        'split_0_cylinder_1': [3509, 3871],
        'split_1_cylinder_1': [3872, 4218],
        'split_2_cylinder_1': [4219, 4549],
        'split_3_cylinder_1': [4550, 5227],


        'split_4_cylinder_2': [5474, 5838],
        'split_5_cylinder_2': [5839, 6174],
        'split_6_cylinder_2': [6175, 6454],
        'split_7_cylinder_2': [6455, 6756],
        'split_8_cylinder_2': [6757, 7121],

        'split_9_cylinder_3': [7418, 7740],
        'split_10_cylinder_3': [7741, 8029],
        'split_11_cylinder_3': [8116, 8412],
        'split_12_cylinder_3': [8413, 8726],
        'split_13_cylinder_3': [8727, 9140],

        'split_14_cylinder_4': [9419, 9753],
        'split_15_cylinder_4': [9754, 10115],
        'split_16_cylinder_4': [10116, 10412],
        'split_17_cylinder_4': [10413, 10715],
        'split_18_cylinder_4': [10716, 11079],

        'split_19_can': [11387, 11730],
        'split_20_can': [11731, 12072],
        'split_21_can': [12073, 12673],
        'split_22_can': [12674, 13101],

        'split_23_tenderflake': [15562, 15933],
        'split_24_tenderflake': [15934, 16215],
        'split_25_tenderflake': [16216, 16562],
        'split_26_tenderflake': [16563, 16938],

        'split_27_tablesalt': [17332, 17693],
        'split_28_tablesalt': [17694, 18082],
        'split_29_tablesalt': [18083, 18412],
        'split_30_tablesalt': [18413, 18729],
        'split_31_tablesalt': [18730, 19172],
        
        'split_32_cheezit': [21574, 21938],
        'split_33_cheezit': [21939, 22330],
        'split_34_cheezit': [22331, 22642],
        'split_35_cheezit': [22643, 22941],
        'split_36_cheezit': [22942, 23292],

        'split_37_hungryjack': [23596, 23988],
        'split_38_hungryjack': [23989, 24316],
        'split_39_hungryjack': [24317, 24737],

        'split_40_juice': [25117, 25476],
        'split_41_juice': [25477, 25804],
        'split_42_juice': [25805, 26112],
        'split_43_juice': [26113, 26436],
        'split_44_juice': [26437, 26896],

        'split_45_mustard': [27210, 27569],
        'split_46_mustard': [27570, 27914],
        'split_47_mustard': [27998, 28343],
        'split_48_mustard': [28344, 28709],

        'split_49_shampool': [29110, 29467],
        'split_50_shampool': [29468, 29841],
        'split_51_shampool': [29842, 30189],
        'split_52_shampool': [30190, 30514],
        'split_53_shampool': [30515, 30833],

        'split_54_drill_1': [31252, 31802],
        'split_55_drill_1': [31803, 32165],
        'split_56_drill_1': [32166, 32597],

        'split_57_drill_2': [33055, 33486],
        'split_58_drill_2': [33487, 33849],
        'split_59_drill_2': [33850, 34282],

        'split_60_tide': [34746, 35202],
        'split_61_tide': [35203, 35498],
        'split_62_tide': [35499, 35856],
    }
    for k, v in split_dt.items(): ##########
        split_dt[k] = [v[0] - 27, v[1] - 27]
    is_rm_origin = False


    split_dt_ls = [split_dt] * len(img_dir_ls)
    is_rm_origin_ls = [is_rm_origin] * len(img_dir_ls)

    with mp.Pool(processes=len(img_dir_ls)) as pool:
        pool.starmap(split_imgdir, zip(img_dir_ls, split_dt_ls, is_rm_origin_ls))

    # split_imgdir(img_dir_ls[0], split_dt, is_rm_origin)