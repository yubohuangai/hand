import numpy as np


def detect_changing_continue(qrcode_time_np, video_time_np, n_neighbor=2):
    t_base_ls = []
    t_cam_ls = []
    for i in range(n_neighbor, len(qrcode_time_np) - n_neighbor):
        cur_qr_time = qrcode_time_np[i]
        fut_qr_time = qrcode_time_np[i+1: i + n_neighbor+1]
        pre_qr_time = qrcode_time_np[i - n_neighbor: i]

        # check changing
        is_changing = pre_qr_time[-1] != fut_qr_time[0]

        if is_changing:
            # check stablibity
            # if all the furture and previous time are not -1 and the same, then the current time is stable
            is_stable = True
            is_stable = is_stable and np.all(pre_qr_time != -1) and np.all(fut_qr_time != -1)
            is_stable = is_stable and np.all((pre_qr_time - pre_qr_time.max()) == 0) and np.all((fut_qr_time - fut_qr_time.min()) == 0)
            if is_stable:

                t_base = fut_qr_time[0]
                if cur_qr_time == -1:
                    t_cam = video_time_np[i]
                    # t_cam = (video_time_np[i] + video_time_np[i-1]*2)/3
                elif cur_qr_time == pre_qr_time[-1]:
                    t_cam = (video_time_np[i] + video_time_np[i+1])/2
                elif cur_qr_time == fut_qr_time[0]:
                    t_cam = (video_time_np[i] + video_time_np[i-1])/2
                
                t_base_ls.append(t_base)
                t_cam_ls.append(t_cam)
    return np.array(t_base_ls), np.array(t_cam_ls)
