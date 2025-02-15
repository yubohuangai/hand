import torch
import numpy as np
import os




if __name__ == "__main__":
    dir_ls = [
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/000050215012/2025-02-13_11-31-12.HandDetect",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/000619514412/2025-02-13_11-31-12.HandDetect",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/000623301312/2025-02-13_10-25-36.HandDetect",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/000756301312/2025-02-13_10-25-36.HandDetect",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/000757214012/2025-02-13_11-34-45.HandDetect",
        "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/001512595012/2025-02-13_11-34-45.HandDetect",
    ]
    save_dir = "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/data/hand_shape/trianglulation_pt3d"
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