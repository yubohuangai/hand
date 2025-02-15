import os
import glob
import natsort
import numpy as np


def sync_k4a(img_dir_ls, time_delay_ls, start_frame, end_frame):
    img_ls_ls = [natsort.natsorted(glob.glob(os.path.join(img_dir, '*.png'))) for img_dir in img_dir_ls]
    if start_frame < 0:
        start_frame = 0
    if end_frame < 0:
        end_frame = np.min([len(img_ls) for img_ls in img_ls_ls]) - np.max(time_delay_ls) - 1

    frame_ind_ls = [np.arange(len(img_ls)) - time_delay_ls[i] for i, img_ls in enumerate(img_ls_ls)]

    actual_start_frame = max(np.array([frame_ind_ls[i][0] for i in range(len(frame_ind_ls))]))
    actual_end_frame = min(np.array([frame_ind_ls[i][-1] for i in range(len(frame_ind_ls))]))

    if actual_start_frame > start_frame:
        raise ValueError(f'actual_start_frame {actual_start_frame} is greater than start_frame {start_frame}')

    if actual_end_frame < end_frame:
        raise ValueError(f'actual_end_frame {actual_end_frame} is less than end_frame {end_frame}')
    
    for i in range(len(img_dir_ls)):
        img_ls = img_ls_ls[i]
        frame_ind = frame_ind_ls[i]
        for j in range(len(img_ls)):
            if frame_ind[j] < start_frame or frame_ind[j] > end_frame:
                os.remove(img_ls[j])

        new_img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir_ls[i], '*.png')))
        for j in range(len(new_img_ls)):
            os.rename(new_img_ls[j], f"{img_dir_ls[i]}/sync_{j:06d}.png")

    


if __name__ == "__main__":
    # img_dir_ls = [
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000050215012/2025-02-13_11-31-12.png",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000619514412/2025-02-13_11-31-12.png",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000623301312/2025-02-13_10-25-36.png",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000756301312/2025-02-13_10-25-36.png",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000757214012/2025-02-13_11-34-45.png",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/001512595012/2025-02-13_11-34-45.png",
    # ]
    img_dir_ls = [
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000050215012/2025-02-13_11-31-12.depth",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000619514412/2025-02-13_11-31-12.depth",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000623301312/2025-02-13_10-25-36.depth",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000756301312/2025-02-13_10-25-36.depth",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/000757214012/2025-02-13_11-34-45.depth",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/hand_shape/hand_shape/001512595012/2025-02-13_11-34-45.depth",
    ]

    time_delay_ls = [0, 2, 2, 2, 2, 2]
    # start_frame = -1
    # end_frame = -1

    # time_delay_ls = [0] * len(img_dir_ls)
    start_frame = 1043
    end_frame = 1589

    sync_k4a(img_dir_ls, time_delay_ls, start_frame, end_frame)