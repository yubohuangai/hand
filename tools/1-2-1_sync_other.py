import os
import glob
import natsort
import numpy as np
import shutil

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
            os.rename(new_img_ls[j], f"{img_dir_ls[i]}/{j:06d}.png")

        os.rename(img_dir_ls[i], f"{img_dir_ls[i]}.sync")

    
def sync_other(other_img_dir_ls, refer_cam_delay, refer_cam_img_dir, is_rm_origin=False):
    refer_cam_img_ls = natsort.natsorted(glob.glob(os.path.join(refer_cam_img_dir, '*.png')))

    for ref_img_p in refer_cam_img_ls:
        ref_n = os.path.basename(ref_img_p)
        ref_ind = int(ref_n.split('.')[0])
        revized_ind = ref_ind + refer_cam_delay

        for other_img_dir in other_img_dir_ls:
            other_img_p = os.path.join(other_img_dir, f"{revized_ind:06d}.png")
            if not os.path.exists(other_img_p):
                continue
            else:
                src_p = other_img_p
                dst_p = os.path.join(other_img_dir.replace('.align_k4a', '.sync'), ref_n)
                shutil.move(src_p, dst_p)
                # shutil.copy(src_p, dst_p)

    
    if is_rm_origin:
        for other_img_dir in other_img_dir_ls:
            os.system(f"rm -rf {other_img_dir}")


if __name__ == "__main__":
    # run 1-2-0_sync_k4a.py first
    ext = '.rgb.align_k4a'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices"
    refer_cam = "000050215012"
    is_rm_origin = True

    refer_cam_dir = os.path.join(main_dir, f"k4a_{refer_cam}", "*.rgb.sync")
    refer_cam_img_dir = glob.glob(refer_cam_dir)[0]
    
    k4a_img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
    img_dir_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, f"*/*{ext}")))
    other_img_dir_ls = [o for o in img_dir_ls if o not in k4a_img_dir_ls]

    for other_img_dir in other_img_dir_ls:
        other_img_dir = other_img_dir.replace('.align_k4a', '.sync')
        if os.path.exists(other_img_dir):
            os.system(f"rm -rf {other_img_dir}")
        os.makedirs(other_img_dir, exist_ok=True)
        

    refer_cam_delay = 2

    sync_other(other_img_dir_ls, refer_cam_delay, refer_cam_img_dir, is_rm_origin=is_rm_origin)