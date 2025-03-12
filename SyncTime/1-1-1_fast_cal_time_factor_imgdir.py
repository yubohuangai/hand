import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
import glob
import natsort
import multiprocessing as mp

from lib_timesync.QRCode import save_detect_QRCode
from lib_timesync.detect_changing import detect_changing_continue
from lib_timesync.validation import plot_error_hist, plot_error_scatter

FPS = 100
PER_FRAMES = 10


def validation2(save_path, x, qrcode_time_np, video_time_np):
    t_base_ls, t_cam_ls = detect_changing_continue(qrcode_time_np, video_time_np)

    t_base_ls = t_base_ls / FPS

    error = np.abs(t_cam_ls*x[0] + x[1] - t_base_ls)
    plt.clf()
    plot_error_scatter(error, t_base_ls, save_path)

    return error


def fn(img_p):
    if img_p == -1 or len(img_p) < 5:
        output = -1
    else:
        img = cv2.imread(img_p)
        output = save_detect_QRCode(img)

    return output


# def run_imgdir(imgdir, time_period_ls=None, frame_period_ls=None, mode="ax+b"):
#     t_base_ls = []
#     t_cam_ls = []

#     timestamp_path = os.path.join(imgdir.replace('.rgb', '.timestamp'))
#     video_time_np = np.loadtxt(timestamp_path)

#     def cal_timecode():
#         img_p_ls = natsort.natsorted(glob.glob(os.path.join(imgdir, "*.png")))
#         if len(img_p_ls) == 0:
#             img_p_ls = natsort.natsorted(glob.glob(os.path.join(imgdir, "*.jpg")))
#         img_num = len(img_p_ls)

#         inputs = []
#         for i, img_p in enumerate(img_p_ls):
#             flag = False
#             if time_period_ls is not None:
#                 for time_period in time_period_ls:
#                     if i > time_period[0] * img_num and i < time_period[1] * img_num:
#                         inputs.append(img_p)
#                         flag = True
#                         break
#             elif frame_period is not None:
#                 for frame_period in frame_period_ls:
#                     if i > frame_period[0] and i < frame_period[1]:
#                         inputs.append(img_p)
#                         flag = True
#                         break
#             else:
#                 raise ValueError("time_period_ls or frame_period_ls is not set")
#             if not flag:
#                 inputs.append(-1)

#         with mp.Pool(mp.cpu_count()) as pool:
#             qrcode_time_np = pool.map(fn, inputs)
#         qrcode_time_np = np.array(qrcode_time_np)
#         return qrcode_time_np

#     timecode_path = timestamp_path.replace('.timestamp', '.timecode')
#     if os.path.exists(timecode_path):
#         qrcode_time_np = np.loadtxt(timecode_path)
#         if qrcode_time_np.shape[0] != video_time_np.shape[0]:
#             qrcode_time_np = cal_timecode()
#             np.savetxt(timestamp_path.replace('.timestamp', '.timecode'), qrcode_time_np)
#     else:
#         qrcode_time_np = cal_timecode()
#         np.savetxt(timestamp_path.replace('.timestamp', '.timecode'), qrcode_time_np)


#     t_base, t_cam = detect_changing_continue(qrcode_time_np, video_time_np)
#     t_base_ls.append(t_base)
#     t_cam_ls.append(t_cam)
#     print(f"all frames: {len(qrcode_time_np)}", "valid frames:", len(t_base))
    
#     t_base_ls = np.concatenate(t_base_ls)
#     t_cam_ls = np.concatenate(t_cam_ls)

#     t_base_ls = t_base_ls / FPS
#     print('valid frames:', len(t_base_ls))

#     if mode == "ax+b":
#         A = np.ones_like(t_cam_ls)
#         A = np.stack([t_cam_ls, A], axis=1)
#         B = t_base_ls[:, None]
#         x = np.linalg.inv(A.T @ A) @ A.T @ B
#     elif mode == "b":
#         A = np.ones_like(t_cam_ls)
#         A = np.stack([A], axis=1)
#         B = t_base_ls[:, None] - t_cam_ls[:, None]
#         x = np.linalg.inv(A.T @ A) @ A.T @ B
#         x = np.array([1, x[0][0]])

#     error = np.abs(t_cam_ls*x[0] + x[1] - t_base_ls)
    
#     path = imgdir.replace('.rgb', '.time_align_hist.jpg')
#     plot_error_hist(error, path)

#     valid_path = imgdir.replace('.rgb', '.time_align_valid.jpg')
#     error = validation2(valid_path, x, qrcode_time_np, video_time_np)
#     print(f"validation error: {error.mean()}")

#     factor_path = imgdir.replace('.rgb', '.time_align_factor.txt')
#     np.savetxt(factor_path, x)


#     revised_timestamp = video_time_np*x[0] + x[1]
#     revised_timestamp_path = timestamp_path.replace('.timestamp', '.timestamp_revised')
#     np.savetxt(revised_timestamp_path, revised_timestamp)

#     return x



def run_fast_imgdir(imgdir, time_period_ls=None, frame_period_ls=None, mode="ax+b"):
    t_base_ls = []
    t_cam_ls = []

    timestamp_path = os.path.join(imgdir.replace('.rgb', '.timestamp.sync'))
    if not os.path.exists(timestamp_path):
        timestamp_path = os.path.join(imgdir.replace('.rgb', '.timestamp'))

    video_time_np = np.loadtxt(timestamp_path)
    # save_timecode_path = timestamp_path.replace('.timestamp', '.timecode')
    # if os.path.exists(save_timecode_path):
    #     os.system(f"rm -rf {save_timecode_path}")

    def cal_timecode():
        img_p_ls = natsort.natsorted(glob.glob(os.path.join(imgdir, "*.png")))
        if len(img_p_ls) == 0:
            img_p_ls = natsort.natsorted(glob.glob(os.path.join(imgdir, "*.jpg")))
        img_num = len(img_p_ls)

        inputs = []
        for i, img_p in enumerate(img_p_ls):
            flag = False
            if time_period_ls is not None:
                for time_period in time_period_ls:
                    if i > time_period[0] * img_num and i < time_period[1] * img_num:
                        inputs.append(img_p)
                        flag = True
                        break
            elif frame_period_ls is not None:
                for frame_period in frame_period_ls:
                    if i > frame_period[0] and i < frame_period[1]:
                        inputs.append(img_p)
                        flag = True
                        break
            else:
                raise ValueError("time_period_ls or frame_period_ls is not set")
            if not flag:
                inputs.append(-1)

        step = 10
        sub_inputs = inputs[step::step]
        print(len(sub_inputs))
        with mp.Pool(mp.cpu_count()) as pool:
            sub_time_np = pool.map(fn, sub_inputs)
        sub_time_np = np.array(sub_time_np)
        sub_flag = sub_time_np != -1

        mask = np.zeros(len(inputs), dtype=bool)
        for i, sub in enumerate(sub_time_np):
            if sub_flag[i]:
                start_i = step * i + 1 - 15
                end_i = step * i + 1 + 15
                mask[start_i:end_i] = True

        focus_inputs = np.array(inputs)[mask]
        final_output = np.ones(len(inputs)) * -1

        with mp.Pool(mp.cpu_count()) as pool:
            qrcode_time_np = pool.map(fn, focus_inputs)
        qrcode_time_np = np.array(qrcode_time_np)
        final_output[mask] = qrcode_time_np
        
        return final_output

    timecode_path = timestamp_path + '.timecode'
    # if os.path.exists(timecode_path):
    #     qrcode_time_np = np.loadtxt(timecode_path)
    #     if qrcode_time_np.shape[0] != video_time_np.shape[0]:
    #         qrcode_time_np = cal_timecode()
    #         np.savetxt(timecode_path, qrcode_time_np)
    # else:
    #     qrcode_time_np = cal_timecode()
    #     np.savetxt(timecode_path, qrcode_time_np)

    qrcode_time_np = cal_timecode()
    np.savetxt(timecode_path, qrcode_time_np)

    t_base, t_cam = detect_changing_continue(qrcode_time_np, video_time_np)
    t_base_ls.append(t_base)
    t_cam_ls.append(t_cam)
    print(f"all frames: {len(qrcode_time_np)}", "valid frames:", len(t_base))
    
    t_base_ls = np.concatenate(t_base_ls)
    t_cam_ls = np.concatenate(t_cam_ls)

    t_base_ls = t_base_ls / FPS
    print('valid frames:', len(t_base_ls))

    if mode == "ax+b":
        A = np.ones_like(t_cam_ls)
        A = np.stack([t_cam_ls, A], axis=1)
        B = t_base_ls[:, None]
        x = np.linalg.inv(A.T @ A) @ A.T @ B
    elif mode == "b":
        A = np.ones_like(t_cam_ls)
        A = np.stack([A], axis=1)
        B = t_base_ls[:, None] - t_cam_ls[:, None]
        x = np.linalg.inv(A.T @ A) @ A.T @ B
        x = np.array([1, x[0][0]])

    error = np.abs(t_cam_ls*x[0] + x[1] - t_base_ls)
    
    path = timecode_path + '.hist.jpg'
    plot_error_hist(error, path)

    valid_path = timecode_path + '.valid.jpg'
    error = validation2(valid_path, x, qrcode_time_np, video_time_np)
    print(f"validation error: {error.mean()}")

    factor_path = timecode_path + '.time_align_factor.txt'
    np.savetxt(factor_path, x)

    revised_timestamp = video_time_np*x[0] + x[1]
    revised_timestamp_path = timestamp_path + '.revised'
    np.savetxt(revised_timestamp_path, revised_timestamp)

    return x

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgdir", type=str, help="path to image directory")
    parser.add_argument("--mode", type=str, help="mode of calculation", choices=["ax+b", "b"], default="ax+b")
    parser.add_argument("--time_period_ls", type=str, help="time period of calculation", default=None)
    parser.add_argument("--frame_period_ls", type=str, help="frame period of calculation", default=None)
    args = parser.parse_args()

    # time_period_ls = [
    #     (0, 0.3),
    #     (0.8, 1),
    # ]
    # frame_period_ls = [
    #     (1400, 100000),
    # ]
    
    # frame_period_ls = [
    #     (4300, 8000),
    #     (27000, 30000),
    # ]

    # frame_period_ls = [
    #     (1490, 2500),
    #     (12800, 15000),
    # ]
    frame_period_ls = [
        (4345, 8000),
        (25000, 29000),
    ]
    x = run_fast_imgdir(args.imgdir, 
                #    time_period_ls=time_period_ls, 
                   frame_period_ls=frame_period_ls, 
                   mode=args.mode)