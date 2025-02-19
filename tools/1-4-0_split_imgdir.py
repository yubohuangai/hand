import os
import shutil
from tqdm import tqdm
from natsort import natsorted
import multiprocessing as mp


def split_imgdir(imgdir, split_id_ls, is_rm_origin=True):
    img_dir_ls = natsorted(os.listdir(imgdir))
    for i, split_id in enumerate(split_id_ls):
        split_img_dir = imgdir + f'_split_{i}'

        shutil.rmtree(split_img_dir, ignore_errors=True)
        os.makedirs(split_img_dir, exist_ok=True)
        
        for img_dir in img_dir_ls[split_id[0]:split_id[1]]:
            shutil.move(os.path.join(imgdir, img_dir), os.path.join(split_img_dir, img_dir))

    if is_rm_origin:
        shutil.rmtree(imgdir)


if __name__ == "__main__":
    # imgdir_ls = [
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-18_11-52-40.rgb",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000619514412/2025-02-18_11-52-40.rgb",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000623301312/2025-02-18_10-47-00.rgb",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000756301312/2025-02-18_10-47-00.rgb",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000757214012/2025-02-18_11-56-12.rgb",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/001512595012/2025-02-18_11-56-12.rgb",
    # ]

    imgdir_ls = [
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-18_11-52-40.depth_origin",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000619514412/2025-02-18_11-52-40.depth_origin",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000623301312/2025-02-18_10-47-00.depth_origin",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000756301312/2025-02-18_10-47-00.depth_origin",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000757214012/2025-02-18_11-56-12.depth_origin",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/001512595012/2025-02-18_11-56-12.depth_origin",
    ]

    split_id_ls = [
        [750, 4844],
        [5258, 7000],
        [7200, 9769],
    ]
    is_rm_origin = True


    split_id_ls = [split_id_ls] * len(imgdir_ls)
    is_rm_origin = [is_rm_origin] * len(imgdir_ls)

    with mp.Pool(processes=len(imgdir_ls)) as pool:
        pool.starmap(split_imgdir, zip(imgdir_ls, split_id_ls, is_rm_origin))
