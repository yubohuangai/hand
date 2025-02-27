import torch
import cv2
import av
import numpy as np
from scipy.spatial.transform import Rotation as R
from lib.camera_transf import CamTransfRt
from lib.camera_info import AZURE_KINECT
from lib.ChArUco_utils import ChArUcoBoard


ori_square_size = 40 * 5
ori_marker_size = 28 * 5
phy_square_size = 38.2857
ori2phy_ratio = phy_square_size / ori_square_size
shape = (5, 7)
board = ChArUcoBoard(shape, ori_square_size, ori_marker_size, (210*5, 297*5))

def detect_aruco_chboard(img):
    
    ch_ids, ori_ch_3D_points, ch_2D_points = board.detect_markers(img)
    if ch_ids is not None:
        phy_ch_3D_points = ori_ch_3D_points * ori2phy_ratio
    else:
        phy_ch_3D_points = None
    
    return ch_ids, ori_ch_3D_points, ch_2D_points, phy_ch_3D_points

def viz_cam_transf(video_path_ls, device_serial_ls, cam_transf, viz_video_idx=3, save_path="tmp.mp4"):
    intrinsic_ls = []
    distortion_ls = []
    for i, video_path in enumerate(video_path_ls):
        device_serial = device_serial_ls[i]
        intrinsic = AZURE_KINECT[device_serial]['1080P']['INTRINSIC']
        distortion = AZURE_KINECT[device_serial]['1080P']['DISTORTION']
        intrinsic_ls.append(intrinsic)
        distortion_ls.append(distortion)

    container_ls = [av.open(vp) for vp in video_path_ls]
    frame_iter_ls = [iter(container.decode(video=0)) for container in container_ls]

    is_create_video = True

    num_cam = len(video_path_ls)
    counter = 0
    while True:
        counter += 1
        print(counter, end='\r')
        pts_2d_ls = []
        viz_img = None
        try:
            for i in range(num_cam):
                frame_i = next(frame_iter_ls[i])
                if counter < 1500:
                    pts_2d_ls.append([])
                    continue
                img_i = frame_i.to_ndarray(format='rgb24')
                img_i = cv2.cvtColor(img_i, cv2.COLOR_RGB2BGR)
                img_i = cv2.undistort(img_i, intrinsic_ls[i], distortion_ls[i])
                if i == viz_video_idx:
                    viz_img = img_i
                    if is_create_video:
                        output_container = av.open(save_path, mode="w")
                        output_rgb_stream = output_container.add_stream("h264", rate=30)
                        output_rgb_stream.width = img_i.shape[1]
                        output_rgb_stream.height = img_i.shape[0]
                        output_rgb_stream.pix_fmt = "yuv420p"
                        output_rgb_stream.options = {"crf": "16"}
                        is_create_video = False

                ch_ids, ori_ch_3D_points, ch_2D_points, phy_ch_3D_points = detect_aruco_chboard(img_i)
                if ch_ids is not None:
                    distortion = np.zeros_like(distortion_ls[i])
                    if len(ch_ids) > 12:
                        flag, _rvec, _tvec = cv2.solvePnP(phy_ch_3D_points, ch_2D_points, intrinsic_ls[i], distortion)
                    else:
                        flag = False
                    if flag:
                        _rvec = _rvec.squeeze()
                        _tvec = _tvec.squeeze()
                        w2i_R = R.from_rotvec(_rvec).as_matrix()
                        w2i_t = _tvec
                        w2i_Rt = np.eye(4)
                        w2i_Rt[:3, :3] = w2i_R
                        w2i_Rt[:3, 3] = w2i_t

                        ch_2D_points = ch_2D_points[:, 0]
                        phy_ch_3D_points = phy_ch_3D_points[:, 0]

                        if i != viz_video_idx:
                            cam_i_pt3d = phy_ch_3D_points @ w2i_Rt[:3, :3].T + w2i_Rt[:3, 3]
                            i2v_cam_transf = cam_transf.get_n2m_Rt(i, viz_video_idx)
                            cam_i2v_pt3d = cam_i_pt3d @ i2v_cam_transf[:3, :3].T + i2v_cam_transf[:3, 3]
                            cam_i2v_pt2d = cam_i2v_pt3d @ intrinsic_ls[viz_video_idx].T
                            cam_i2v_pt2d = cam_i2v_pt2d[:, :2] / cam_i2v_pt2d[:, 2:3]
                            pts_2d_ls.append(cam_i2v_pt2d)
                        else:
                            pts_2d_ls.append(ch_2D_points)

                    else:
                        pts_2d_ls.append([])
                else:
                    pts_2d_ls.append([])
        except:
            break

        color_ls = [(0, 0, 255), (0, 255, 0), (255, 255, 0), (255, 255, 255), (0, 255, 255), (255, 0, 255)]
        is_viz = False
        if len(pts_2d_ls) == num_cam:
            for j in range(num_cam):
                for pt in pts_2d_ls[j]:
                    is_viz = True
                    x, y = pt.astype(int)
                    viz_img = cv2.circle(viz_img, (x, y), 2*j+1, color_ls[j], 1)
        
        if is_viz and viz_img is not None:
            viz_img = cv2.cvtColor(viz_img, cv2.COLOR_BGR2RGB)
            new_frame = av.VideoFrame.from_ndarray(viz_img, format="rgb24")
            for packet in output_rgb_stream.encode(new_frame):
                output_container.mux(packet)

    for packet in output_rgb_stream.encode(new_frame):
        output_container.mux(packet)
    output_container.close()
    [container.close() for container in container_ls]
    

if __name__ == '__main__':
    video_path_ls = [
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\Calib_MV\000757214012\2025-01-21_10-18-30.mp4',
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\Calib_MV\001512595012\2025-01-21_10-18-30.mp4',
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\Calib_MV\000623301312\2025-01-21_10-17-57.mp4',
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\Calib_MV\000756301312\2025-01-21_10-17-57.mp4',
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\Calib_MV\000050215012\2025-01-21_10-17-57.mp4',
        r'C:\JunZhou\code\HandForceCollection\CalibCam\data\Calib_MV\000619514412\2025-01-21_10-17-57.mp4',
    ]
    device_serial_ls = [vp.split('\\')[-2] for vp in video_path_ls]

    cam_R = torch.tensor([
        [ 0.3114, -0.2473, -0.0994,  0.9112],
        [-0.2908, -0.4846, -0.1564,  0.8117],
        [ 0.2416,  0.0176, -0.0039,  0.9716],
        [-0.1644, -0.6754, -0.1717,  0.6994],
        [ 0.2856,  0.2507,  0.0988,  0.9190]
    ]).numpy()
    cam_t = torch.tensor([
        [ 246.7619,  169.1679,  269.0822],
        [ 612.7037, -281.3830,  373.7264],
        [ -26.5140,  226.7916,  299.3635],
        [ 795.0771, -338.1583,  523.4328],
        [-213.5233,  145.0266,  293.8071]
    ]).numpy()
    cam_R = np.array([
        [ 0.3115, -0.2467, -0.0993,  0.9116],
        [-0.2891, -0.4849, -0.1578,  0.8114],
        [ 0.2413,  0.0172, -0.0034,  0.9723],
        [-0.1634, -0.6752, -0.1719,  0.6986],
        [ 0.2845,  0.2498,  0.0979,  0.9193]
    ])
    cam_t = np.array([
        [ 246.5281,  169.4384,  269.4589],
        [ 612.7301, -281.2508,  373.4725],
        [ -26.2571,  227.0212,  299.0391],
        [ 795.1174, -338.1841,  523.4467],
        [-213.2548,  145.1228,  293.5271]
    ])
    cam_transf = CamTransfRt(cam_R, cam_t)

    viz_cam_transf(video_path_ls, device_serial_ls, cam_transf, viz_video_idx=3, save_path="viz_cam_transf_all_to_3_fix.mp4")
