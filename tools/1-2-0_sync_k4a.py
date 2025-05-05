import os
import glob
import natsort
import numpy as np


def sync_k4a(img_dir_ls, timestamp_dir_ls, time_delay_ls, start_frame, end_frame):
    img_ls_ls = [natsort.natsorted(glob.glob(os.path.join(img_dir, '*.png'))) for img_dir in img_dir_ls]
    if len(img_ls_ls[0]) > 0:
        dtype = '.png'
    else:
        img_ls_ls = [natsort.natsorted(glob.glob(os.path.join(img_dir, '*.jpg'))) for img_dir in img_dir_ls]
        dtype = '.jpg'

    if start_frame < 0:
        start_frame = 0
    if end_frame < 0:
        end_frame = np.min([len(img_ls) for img_ls in img_ls_ls]) - np.max(time_delay_ls) - 1

    frame_ind_ls = [np.arange(len(img_ls)) - time_delay_ls[i] for i, img_ls in enumerate(img_ls_ls)]

    actual_start_frame = max(np.array([frame_ind_ls[i][0] for i in range(len(frame_ind_ls))]))
    actual_end_frame = min(np.array([frame_ind_ls[i][-1] for i in range(len(frame_ind_ls))]))

    if actual_start_frame > start_frame:
        start_frame = actual_start_frame
    #     raise ValueError(f'actual_start_frame {actual_start_frame} is greater than start_frame {start_frame}')

    if actual_end_frame < end_frame:
        end_frame = actual_end_frame
    #     raise ValueError(f'actual_end_frame {actual_end_frame} is less than end_frame {end_frame}')

    time_begin = 0
    for i in range(len(img_dir_ls)):
        img_ls = img_ls_ls[i]
        frame_ind = frame_ind_ls[i]

        timestamp_dir = timestamp_dir_ls[i]
        timestamp_ls = np.loadtxt(timestamp_dir)
        new_timestamp_ls = []

        for j in range(len(img_ls)):
            if frame_ind[j] < start_frame or frame_ind[j] > end_frame:
                os.remove(img_ls[j])
            else:
                if '.rgb' in img_dir_ls[i]:
                    new_timestamp_ls.append(timestamp_ls[j])

        if i == 0:
            if '.rgb' in img_dir_ls[i]:
                time_begin = new_timestamp_ls[0]

        if '.rgb' in img_dir_ls[i]:
            timestamp_ls = np.array(new_timestamp_ls)
            timestamp_ls = timestamp_ls - timestamp_ls[0]  #+ time_begin
            np.savetxt(timestamp_dir + '.sync', timestamp_ls)

        new_img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir_ls[i], f'*{dtype}')))
        for j in range(len(new_img_ls)):
            os.rename(new_img_ls[j], f"{img_dir_ls[i]}/{j:06d}{dtype}")

        if os.path.exists(f"{img_dir_ls[i]}.sync"):
            os.system(f"rm -rf {img_dir_ls[i]}.sync")
        os.rename(img_dir_ls[i], f"{img_dir_ls[i]}.sync")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir",
                        type=str,
                        default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun")
    # parser.add_argument("--time_delay_ls", type=str, default="[0, 2, 3, 3, 3, 2]")
    parser.add_argument("--time_delay_ls", type=str, default="[0, 2, 2, 2, 2, 2]")
    args = parser.parse_args()

    main_dir = args.main_dir
    time_delay_ls = eval(args.time_delay_ls)
    # time_delay_ls = [0, 2, 2, 2, 2, 2]
    # time_delay_ls = [0, 2, 2, 2, -27, -27]
    # time_delay_ls = [0, 3, 3, 3, 3, 3]

    ext_ls = ['.depth_aligned', '.rgb']
    for ext in ext_ls:
        img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
        timestamp_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*.timestamp")))

        start_frame = -1
        end_frame = -1

        if len(img_dir_ls) == 0:
            continue
        sync_k4a(img_dir_ls, timestamp_dir_ls, time_delay_ls, start_frame, end_frame)
