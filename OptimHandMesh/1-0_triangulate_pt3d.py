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
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-18_11-52-40.rgb_split_1.HandDetect",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000619514412/2025-02-18_11-52-40.rgb_split_1.HandDetect",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000623301312/2025-02-18_10-47-00.rgb_split_1.HandDetect",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000756301312/2025-02-18_10-47-00.rgb_split_1.HandDetect",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000757214012/2025-02-18_11-56-12.rgb_split_1.HandDetect",
        r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/001512595012/2025-02-18_11-56-12.rgb_split_1.HandDetect",
    ]
    save_dir = r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/trianglulation_pt3d"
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
        [-0.0414, -0.4195, -0.3100,  0.8522],
        [ 0.0193, -0.3098, -0.1683,  0.9359],
        [-0.0316, -0.2729, -0.1819,  0.9447],
        [ 0.0497, -0.2804, -0.2185,  0.9331],
        [ 0.0086, -0.3808, -0.2762,  0.8823]
    ])
    trans = np.array([
        [ 347.6060, -112.8394,  210.1160],
        [ 420.9037,  -52.6485,  114.2834],
        [ 408.8622,  -80.6919,  149.5288],
        [ 362.1079,  -65.4247,   68.1538],
        [ 393.9197, -175.1349,  158.4570]
    ])
    cam_Rt = CamTransfRt(rotquat, trans)

    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    cam_E_ls = np.array(cam_E_ls)


    cal_pt3d_dir(dir_ls, save_dir)