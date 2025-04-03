import numpy as np
import os
import pickle
from natsort import natsorted
import glob
from lib.MV_trianglulation import weighted_triangulate_multi_view_batch, triangulate_with_topK_with_score, triangulate_with_topK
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
                pt_w_ls.append(data["kpts_2d_score"])
        pt2d_ls = np.array(pt2d_ls)
        pt_w_ls = np.array(pt_w_ls)

        pt3d, _ = triangulate_with_topK_with_score(
            cam_K_ls,
            cam_E_ls,
            pt2d_ls,
            pt_w_ls,
            topK=TOPK,
        )
        # pt3d_ls = np.array(pt3d_ls)
        # print(reliable_mask)
        # if pt3d.max() > 2000:
        #     print(data_dir_p)
        #     print(pt3d)
        #     print(reliable_mask)
        #     exit()
        save_dir_p = os.path.join(save_dir, os.path.splitext(os.path.basename(data_p))[0]+'.pkl')
        os.makedirs(os.path.dirname(save_dir_p), exist_ok=True)
        with open(save_dir_p, "wb") as f:
            pickle.dump(pt3d, f)

    # visualize_3d_data([pt3d_ls[0]], frames=[np.eye(4)], frames_color=[[1, 0, 0]])

if __name__ == "__main__":
    for i in range(100):
        ext = f'.rgb.sync.undistort.split_{i}_*.mmpose'
        main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0_Jun"
        optimized_shape = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-1_optimized_hand_shape/JunZhou.pkl"

        detection_dir_ls = natsorted(glob.glob(os.path.join(main_dir, f"k4a_*/*{ext}")))
        print(i, len(detection_dir_ls))
        if len(detection_dir_ls) == 0:
            print('****')
            print(f"No detection dir found for {ext}")
            continue
        ext_sep = detection_dir_ls[0].split(".")
        trangl_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl"
        init_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl.mano"
        op_mano_dir = f"{main_dir}/0-0_tmp/hand/{ext_sep[-2]}.{ext_sep[-1]}.triangl.mano.optim"
        os.makedirs(os.path.dirname(trangl_dir), exist_ok=True)
        os.makedirs(os.path.dirname(init_mano_dir), exist_ok=True)
        os.makedirs(os.path.dirname(op_mano_dir), exist_ok=True)

        TOPK = 3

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
            [-0.1374, -0.4858, -0.2506,  0.8258],
            [ 0.1612, -0.2583, -0.1068,  0.9469],
            [-0.1577, -0.3911, -0.2162,  0.8801],
            [ 0.1015, -0.1771, -0.0907,  0.9753],
            [-0.0813, -0.4397, -0.2064,  0.8706]
        ])
        trans = np.array([
            [ 347.9003, -249.0916,  137.5535],
            [ 258.6821,   51.5804,  243.1439],
            [ 390.0245, -213.0262,  119.6181],
            [ 296.5571,   78.0992,  115.3964],
            [ 268.6212, -205.3658,   70.3195]
        ])

        cam_Rt = CamTransfRt(rotquat, trans)

        cam_E_ls = [np.eye(4)]
        for i in range(rotquat.shape[0]):
            cam_E_ls.append(cam_Rt.get_n2m_Rt(0, i+1))
        cam_E_ls = np.array(cam_E_ls)


        cal_pt3d_dir(detection_dir_ls, trangl_dir)