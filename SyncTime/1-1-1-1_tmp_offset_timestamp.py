import numpy as np
import os
import torch
import time

from lib_timesync.detect_changing import detect_changing_continue


def cal_time_factor(t_base_ls, t_cam_ls, mode="ax+b"):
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
    return x


def rum_optim(
    time_factor_pth,
    k4a_base_ls,
    k4a_cam_ls,
    k4a_mark_ts_ls,

    fisheye_base_ls,
    fisheye_cam_ls,
    fisheye_mark_ts_ls,

    mi14pro_base_ls,
    mi14pro_cam_ls,
    mi14pro_mark_ts_ls,

    redmi40s_base_ls,
    redmi40s_cam_ls,
    redmi40s_mark_ts_ls,
):
    a = time_factor_pth[:, 0].clone().requires_grad_(True)
    b = time_factor_pth[:, 1].clone().requires_grad_(True)
    optimizer = torch.optim.Adam([
        {
            'params': a,
            'lr': 0.0001,
        },
        {
            'params': b,    
            'lr': 0.0003,
        },
    ], lr=0.0001)


    for i in range(10000):
        loss_k4a_tc = torch.abs(a[0] * k4a_cam_ls + b[0] - k4a_base_ls).mean()
        loss_fisheye_tc = torch.abs(a[1] * fisheye_cam_ls + b[1] - fisheye_base_ls).mean()
        loss_mi14pro_tc = torch.abs(a[2] * mi14pro_cam_ls + b[2] - mi14pro_base_ls).mean()
        loss_redmi40s_tc = torch.abs(a[3] * redmi40s_cam_ls + b[3] - redmi40s_base_ls).mean()
        
        k4a_marker_time = a[0] * k4a_mark_ts_ls + b[0]
        fisheye_marker_time = a[1] * fisheye_mark_ts_ls + b[1]
        mi14pro_marker_time = a[2] * mi14pro_mark_ts_ls + b[2]
        redmi40s_marker_time = a[3] * redmi40s_mark_ts_ls + b[3]
        
        mean_marker_time = (k4a_marker_time + fisheye_marker_time + mi14pro_marker_time + redmi40s_marker_time) / 4
        # mean_marker_time = mean_marker_time.detach()

        loss_k4a_marker = torch.abs(k4a_marker_time - mean_marker_time).mean()
        loss_fisheye_marker = torch.abs(fisheye_marker_time - mean_marker_time).mean()
        loss_mi14pro_marker = torch.abs(mi14pro_marker_time - mean_marker_time).mean()
        loss_redmi40s_marker = torch.abs(redmi40s_marker_time - mean_marker_time).mean()
        
        loss = loss_k4a_tc + loss_fisheye_tc + loss_mi14pro_tc + loss_redmi40s_tc + loss_k4a_marker + loss_fisheye_marker + loss_mi14pro_marker + loss_redmi40s_marker
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        info = f"{i} | timecode:[{loss_k4a_tc:.4f}, {loss_fisheye_tc:.4f}, {loss_mi14pro_tc:.4f}, {loss_redmi40s_tc:.4f}] | marker:[{loss_k4a_marker:.4f}, {loss_fisheye_marker:.4f}, {loss_mi14pro_marker:.4f}, {loss_redmi40s_marker:.4f}]"
        if i % 100 == 0:
            print(info)

    return a, b

        
    
    

if __name__ == "__main__":

    k4a_timecode_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/k4a_000050215012/2025-04-09_14-34-25.timestamp.sync.timecode"
    k4a_timestamp_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/k4a_000050215012/2025-04-09_14-34-25.timestamp.sync"

    fisheye_timecode_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/fisheye_INSTA360/PRO_VID_20250409_143230_00_012.timestamp.timecode"
    fisheye_timestamp_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/fisheye_INSTA360/PRO_VID_20250409_143230_00_012.timestamp"

    rs_timecode_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/realsense_817412070379/2023-12-08_18-14-01.timestamp.timecode"
    rs_timestamp_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/realsense_817412070379/2023-12-08_18-14-01.timestamp"

    mi14pro_timecode_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/smartphone_MI14PRO/VID_20250409_143225.timestamp.timecode"
    mi14pro_timestamp_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/smartphone_MI14PRO/VID_20250409_143225.timestamp"

    redmi40s_timecode_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/smartphone_REDMI40S/VID_20250409_143225.timestamp.timecode"
    redmi40s_timestamp_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/5-1-0_Jun/smartphone_REDMI40S/VID_20250409_143225.timestamp"

    k4a_timecode_np = np.loadtxt(k4a_timecode_path)
    k4a_timestamp_np = np.loadtxt(k4a_timestamp_path)

    fisheye_timecode_np = np.loadtxt(fisheye_timecode_path)
    fisheye_timestamp_np = np.loadtxt(fisheye_timestamp_path)
    
    rs_timecode_np = np.loadtxt(rs_timecode_path)
    rs_timestamp_np = np.loadtxt(rs_timestamp_path)

    mi14pro_timecode_np = np.loadtxt(mi14pro_timecode_path)
    mi14pro_timestamp_np = np.loadtxt(mi14pro_timestamp_path)

    redmi40s_timecode_np = np.loadtxt(redmi40s_timecode_path)
    redmi40s_timestamp_np = np.loadtxt(redmi40s_timestamp_path)


    k4a_mark_idx = [3590, 5479, 5643, 7358, 7638, 9273, 9761, 11095][:7]
    fisheye_mark_idx = [6679, 10455, 10785, 14211, 14774, 18039, 19015, 21683][:7]
    mi14pro_mark_idx = [3092, 6874, 7204, 10637, 11198, 14468, 15438, 11815][:7]
    redmi40s_mark_idx = [6856, 10637, 10965, 14398, 14960, 18231, 19208, 28193][:7]
    

    k4a_base_ls, k4a_cam_ls = detect_changing_continue(k4a_timecode_np, k4a_timestamp_np)
    k4a_base_ls = k4a_base_ls / 100
    k4a_time_factor = cal_time_factor(k4a_base_ls, k4a_cam_ls)
    
    fisheye_base_ls, fisheye_cam_ls = detect_changing_continue(fisheye_timecode_np, fisheye_timestamp_np)
    fisheye_base_ls = fisheye_base_ls / 100
    fisheye_time_factor = cal_time_factor(fisheye_base_ls, fisheye_cam_ls)
    
    rs_base_ls, rs_cam_ls = detect_changing_continue(rs_timecode_np, rs_timestamp_np)
    rs_base_ls = rs_base_ls / 100
    rs_time_factor = cal_time_factor(rs_base_ls, rs_cam_ls)

    mi14pro_base_ls, mi14pro_cam_ls = detect_changing_continue(mi14pro_timecode_np, mi14pro_timestamp_np)
    mi14pro_base_ls = mi14pro_base_ls / 100
    mi14pro_time_factor = cal_time_factor(mi14pro_base_ls, mi14pro_cam_ls)

    redmi40s_base_ls, redmi40s_cam_ls = detect_changing_continue(redmi40s_timecode_np, redmi40s_timestamp_np)
    redmi40s_base_ls = redmi40s_base_ls / 100
    redmi40s_time_factor = cal_time_factor(redmi40s_base_ls, redmi40s_cam_ls)

    time_factor_ls = np.stack([k4a_time_factor, fisheye_time_factor, mi14pro_time_factor, redmi40s_time_factor], axis=0)

    time_factor_pth = torch.from_numpy(time_factor_ls).float()


    k4a_timestamp_np = torch.from_numpy(k4a_timestamp_np).float()
    k4a_mark_ts_ls = k4a_timestamp_np[k4a_mark_idx]

    fisheye_timestamp_np = torch.from_numpy(fisheye_timestamp_np).float()
    fisheye_mark_ts_ls = fisheye_timestamp_np[fisheye_mark_idx]

    mi14pro_timestamp_np = torch.from_numpy(mi14pro_timestamp_np).float()
    mi14pro_mark_ts_ls = mi14pro_timestamp_np[mi14pro_mark_idx]

    redmi40s_timestamp_np = torch.from_numpy(redmi40s_timestamp_np).float()
    redmi40s_mark_ts_ls = redmi40s_timestamp_np[redmi40s_mark_idx]


    k4a_base_ls = torch.from_numpy(k4a_base_ls).float()
    k4a_cam_ls = torch.from_numpy(k4a_cam_ls).float()

    fisheye_base_ls = torch.from_numpy(fisheye_base_ls).float()
    fisheye_cam_ls = torch.from_numpy(fisheye_cam_ls).float()

    mi14pro_base_ls = torch.from_numpy(mi14pro_base_ls).float()
    mi14pro_cam_ls = torch.from_numpy(mi14pro_cam_ls).float()
    
    redmi40s_base_ls = torch.from_numpy(redmi40s_base_ls).float()
    redmi40s_cam_ls = torch.from_numpy(redmi40s_cam_ls).float()


    print(time_factor_pth.shape)
    print(k4a_base_ls.shape)
    print(k4a_cam_ls.shape)
    print(k4a_mark_ts_ls.shape)
    error = (k4a_cam_ls * time_factor_pth[0,0] + time_factor_pth[0,1] - k4a_base_ls).abs().mean()
    print(error)
    print('**')
    print(fisheye_base_ls.shape)
    print(fisheye_cam_ls.shape)
    print(fisheye_mark_ts_ls.shape)
    error = (fisheye_cam_ls * time_factor_pth[1,0] + time_factor_pth[1,1] - fisheye_base_ls).abs().mean()
    print(error)
    print('**')
    print(mi14pro_base_ls.shape)
    print(mi14pro_cam_ls.shape)
    print(mi14pro_mark_ts_ls.shape)
    error = (mi14pro_cam_ls * time_factor_pth[2,0] + time_factor_pth[2,1] - mi14pro_base_ls).abs().mean()
    print(error)
    print('**')
    print(redmi40s_base_ls.shape)
    print(redmi40s_cam_ls.shape)
    print(redmi40s_mark_ts_ls.shape)
    error = (redmi40s_cam_ls * time_factor_pth[3,0] + time_factor_pth[3,1] - redmi40s_base_ls).abs().mean()
    print(error)

    print('****')
    a, b = rum_optim(
        time_factor_pth,
        k4a_base_ls,
        k4a_cam_ls,
        k4a_mark_ts_ls,

        fisheye_base_ls,
        fisheye_cam_ls,
        fisheye_mark_ts_ls,

        mi14pro_base_ls,
        mi14pro_cam_ls,
        mi14pro_mark_ts_ls,

        redmi40s_base_ls,
        redmi40s_cam_ls,
        redmi40s_mark_ts_ls,
    )

    for i in range(time_factor_pth.shape[0]):
        print(time_factor_pth[i,0], a[i].item(), time_factor_pth[i,1], b[i].item())
