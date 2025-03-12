import numpy as np
import os
import pickle
from natsort import natsorted
import glob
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
    
        # pt3d_ls = np.array(pt3d_ls)
        save_dir_p = os.path.join(save_dir, os.path.splitext(os.path.basename(data_p))[0]+'.pkl')
        os.makedirs(os.path.dirname(save_dir_p), exist_ok=True)
        print(save_dir_p, pt3d.shape)
        with open(save_dir_p, "wb") as f:
            pickle.dump(pt3d, f)

    # visualize_3d_data([pt3d_ls[0]], frames=[np.eye(4)], frames_color=[[1, 0, 0]])

if __name__ == "__main__":
    ext = '.rgb.sync.undistort.split_1_drill.WiLoR'
    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-3_all_devices"
    optimized_shape = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-1_optimized_hand_shape/JunZhou.pkl"

    detection_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
    ext_sep = ext.split(".")
    trangl_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl"
    init_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl.mano"
    op_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl.mano.optim"
    os.makedirs(os.path.dirname(trangl_dir), exist_ok=True)
    os.makedirs(os.path.dirname(init_mano_dir), exist_ok=True)
    os.makedirs(os.path.dirname(op_mano_dir), exist_ok=True)

    TOPK = 4

    from lib.camera_info import AZURE_KINECT
    cam_K_ls = []
    for dir_p in detection_dir_ls:
        camera_name = dir_p.split('/')[-2]
        head = camera_name.split('_')[0]
        camera_id = camera_name.split('_')[-1]
        if head == 'k4a':
            if camera_id in AZURE_KINECT:
                cam_K_ls.append(AZURE_KINECT[camera_id]["1080P"]["INTRINSIC"])
            else:
                raise ValueError(f"Camera {camera_id} not found in AZURE_KINECT")
    cam_K_ls = np.array(cam_K_ls)


    from lib.camera_transf import CamTransfRt
    rotquat = np.array([
        [-0.0413, -0.4191, -0.3101,  0.8522],
        [ 0.0193, -0.3091, -0.1686,  0.9360],
        [-0.0317, -0.2735, -0.1822,  0.9443],
        [ 0.0497, -0.2800, -0.2184,  0.9331],
        [ 0.0069, -0.3920, -0.2890,  0.8735]
    ])
    trans = np.array([
        [ 348.0091, -112.8366,  209.8444],
        [ 420.4649,  -52.6784,  113.7519],
        [ 409.5848,  -81.0805,  149.9245],
        [ 361.6638,  -65.3563,   67.9880],
        [ 388.9386, -187.1501,  169.3219]
    ])

    cam_Rt = CamTransfRt(rotquat, trans)

    cam_E_ls = [np.eye(4)]
    for i in range(rotquat.shape[0]):
        cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
    cam_E_ls = np.array(cam_E_ls)


    cal_pt3d_dir(detection_dir_ls, trangl_dir)