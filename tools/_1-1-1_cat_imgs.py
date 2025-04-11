import os
import glob
import natsort
import cv2
import numpy as np
import tqdm
import multiprocessing as mp



def cat_one_img(img_p_ls, save_dir, i, h, w, num_w, num_h):
    img_i = np.zeros((h * num_h, w * num_w, 3), dtype=np.uint8)
    for j in range(len(img_p_ls)):
        w_start = w * (j % num_w)
        h_start = h * (j // num_w)
        img_j = cv2.imread(img_p_ls[j])[::2, ::2]
        img_i[h_start:h_start + h, w_start:w_start + w] = img_j

    cv2.imwrite(os.path.join(save_dir, f'{i:06d}.png'), img_i)



def cat_imgs(img_dir_ls: list, frame_end: int, frame_start: int, num_process: int):
    img_ls_ls = [natsort.natsorted(glob.glob(os.path.join(img_dir, '*'))) for img_dir in img_dir_ls]

    _img = cv2.imread(img_ls_ls[0][0])[::2, ::2]
    h, w, c = _img.shape

    num_w = np.floor(np.sqrt(len(img_dir_ls))).astype(np.int32)
    num_h = np.ceil(len(img_dir_ls) / num_w).astype(np.int32)

    
    # Create arguments list for multiprocessing
    args_list = []
    for i in range(frame_start, frame_end):
        img_p_ls = []
        for j in range(len(img_dir_ls)):
            img_p_ls.append(img_ls_ls[j][i])
        args_list.append((img_p_ls, save_dir, i, h, w, num_w, num_h))
    
    # Use multiprocessing pool to process images in parallel
    with mp.Pool(processes=num_process) as pool:
        list(tqdm.tqdm(pool.starmap(cat_one_img, args_list), total=len(args_list)))


        
if __name__ == "__main__":
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/HOI-P"
    img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, "k4a_*/*.rgb")))
    
    save_dir = f"{main_dir}/tmp/cat2check_sync"
    os.makedirs(save_dir, exist_ok=True)

    frame_start = 85
    frame_end = 902
    num_process = 24

    cat_imgs(img_dir_ls, frame_end, frame_start, num_process)
    

