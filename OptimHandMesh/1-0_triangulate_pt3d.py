import numpy as np
import os
import pickle
from natsort import natsorted

from lib.MV_trianglulation import weighted_triangulate_multi_view_batch, triangulate_with_topK
from lib.viz_pcl import visualize_3d_data



def cal_pt3d_dir(dir_ls, save_dir):
    pt3d_ls = []

    data_dir_p_ls = natsorted(os.listdir(dir_ls[0]))
    for data_dir_p in data_dir_p_ls:
        data_ls = []
        
        valid_num = 0
        for dir_p in dir_ls:
            data_p = os.path.join(dir_p, data_dir_p)
            if not os.path.exists(data_p):
                data = None
                print(data_p)
            else:
                with open(data_p, "rb") as f:
                    data = pickle.load(f)
                valid_num += 1
            data_ls.append(data)
        
        if valid_num < 4:
            continue


        pt2d_ls = []
        pt_w_ls = []
        for data in data_ls:
            if data is None:
                pt2d_ls.append(np.zeros((21, 2)))
                pt_w_ls.append(np.zeros((21)))
            else:
                pt2d_ls.append(data["kpts_2d"])
                pt_w_ls.append(np.ones((21)))
        pt2d_ls = np.array(pt2d_ls)
        pt_w_ls = np.array(pt_w_ls)
        
        # pt3d = weighted_triangulate_multi_view_batch(
        #     cam_K_ls,
        #     cam_E_ls,
        #     pt2d_ls,
        #     pt_w_ls
        # )

        pt3d = triangulate_with_topK(
            cam_K_ls,
            cam_E_ls,
            pt2d_ls,
            pt_w_ls,
            topK=TOPK,
        )
    
        pt3d_ls = np.array(pt3d_ls)
        save_dir_p = os.path.join(save_dir, os.path.splitext(os.path.basename(data_p))[0]+'.pkl')
        with open(save_dir_p, "wb") as f:
            pickle.dump(pt3d, f)

    # visualize_3d_data([pt3d_ls[0]], frames=[np.eye(4)], frames_color=[[1, 0, 0]])

if __name__ == "__main__":
    dir_ls = [
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000050215012/2025-02-15_10-18-14.HandDetect_split_1",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000619514412/2025-02-15_10-18-14.HandDetect_split_1",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000623301312/2025-02-15_09-12-37.HandDetect_split_1",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000756301312/2025-02-15_09-12-37.HandDetect_split_1",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/000757214012/2025-02-15_10-21-47.HandDetect_split_1",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/001512595012/2025-02-15_10-21-47.HandDetect_split_1",
    ]
    save_dir = "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/calib_and_hand_shape/trianglulation_pt3d"
    os.makedirs(save_dir, exist_ok=True)

    TOPK = 5

    from lib.camera_info import AZURE_KINECT
    cam_K_ls = []
    for dir_p in dir_ls:
        cam_name = dir_p.split("/")[-2]
        cam_K_ls.append(AZURE_KINECT[cam_name]["1080P"]["INTRINSIC"])
    cam_K_ls = np.array(cam_K_ls)


    from lib.camera_transf import CamTransfRt
    rotquat = np.array([
        [-0.0411, -0.4198, -0.3099,  0.8518],
        [ 0.0203, -0.3070, -0.1679,  0.9351],
        [-0.0314, -0.2741, -0.1811,  0.9437],
        [ 0.0505, -0.2824, -0.2179,  0.9331],
        [ 0.0083, -0.3815, -0.2758,  0.8824]
    ])
    trans = np.array([
        [ 348.5165, -112.9065,  211.7710],
        [ 418.9209,  -51.1630,  112.7252],
        [ 410.1252,  -80.4089,  150.6835],
        [ 364.1458,  -64.8224,   69.5887],
        [ 394.6428, -175.4034,  159.0797]
    ])
    cam_Rt = CamTransfRt(rotquat, trans)

    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    cam_E_ls = np.array(cam_E_ls)


    cal_pt3d_dir(dir_ls, save_dir)