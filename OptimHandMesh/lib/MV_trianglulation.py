import numpy as np
import copy

def weighted_triangulate_multi_view_batch(cam_K, cam_E, o_pt2d, o_pt_w):
    """
    加权多相机三角测量函数
    :param cam_K: 相机内参，形状为 (6, 3, 3)
    :param cam_E: 相机外参，形状为 (6, 4, 4)
    :param o_pt2d: 2D关键点位置，形状为 (6, 21, 2)，最后一维是 [x, y]
    :param o_pt_w: 2D关键点权重，形状为 (6, 21)
    :return: 3D关键点位置，形状为 (21, 3)
    """
    num_cameras = cam_K.shape[0]
    num_points = o_pt2d.shape[1]
    
    # 从外参中提取旋转矩阵 R 和平移向量 t
    R = cam_E[:, :3, :3]  # 形状为 (6, 3, 3)
    t = cam_E[:, :3, 3]   # 形状为 (6, 3)
    
    # 构建投影矩阵 P = K [R | t]
    P = np.zeros((num_cameras, 3, 4), dtype=np.float32)
    for i in range(num_cameras):
        P[i] = np.dot(cam_K[i], np.hstack((R[i], t[i].reshape(3, 1))))
    
    # 初始化存储3D关键点的数组
    points_3d = np.zeros((num_points, 3), dtype=np.float32)
    
    # 对每个关键点进行加权三角测量
    for pt_idx in range(num_points):
        A = []
        b = []
        for cam_idx in range(num_cameras):
            x, y = o_pt2d[cam_idx, pt_idx]  # 提取2D点坐标
            w = o_pt_w[cam_idx, pt_idx]     # 提取权重
            
            # 构建加权投影方程
            A.append(w * (x * P[cam_idx, 2] - P[cam_idx, 0]))
            A.append(w * (y * P[cam_idx, 2] - P[cam_idx, 1]))
        
        A = np.array(A, dtype=np.float32)
        
        # 使用SVD求解加权最小二乘问题
        _, _, Vt = np.linalg.svd(A)
        point_4d_hom = Vt[-1]  # 取最后一个奇异向量
        point_3d = point_4d_hom[:3] / (point_4d_hom[3] + 1e-6)  # 齐次坐标归一化
        points_3d[pt_idx] = point_3d
    
    return points_3d


def triangulate_with_topK(cam_K, cam_E, o_pt2d, o_pt_w, topK=4):
    pt3d = weighted_triangulate_multi_view_batch(cam_K, cam_E, o_pt2d, o_pt_w)
    proj_pt2d_cam_ls = []
    for i, cam_E_i in enumerate(cam_E):
        pt3d_cam_i = pt3d @ cam_E_i[:3, :3].T + cam_E_i[:3, 3]
        pt2d_cam_i = pt3d_cam_i @ cam_K[i].T
        pt2d_cam_i = pt2d_cam_i[:, :2] / pt2d_cam_i[:, 2:3]
        proj_pt2d_cam_ls.append(pt2d_cam_i)
    proj_pt2d_cam_ls = np.array(proj_pt2d_cam_ls)
    
    error_2d = np.linalg.norm(proj_pt2d_cam_ls - o_pt2d, axis=-1).transpose(1, 0)
    
    new_pt3d = []
    for i in range(error_2d.shape[0]):
        topK_idx = np.argsort(error_2d[i])[:topK]
        _pt2d_ls = o_pt2d[topK_idx, i][:, None]
        _cam_K_ls = cam_K[topK_idx]
        _cam_E_ls = cam_E[topK_idx]
        _o_pt_w_ls = o_pt_w[topK_idx, i][:, None]
        _pt3d = weighted_triangulate_multi_view_batch(_cam_K_ls, _cam_E_ls, _pt2d_ls, _o_pt_w_ls)
        new_pt3d.append(_pt3d)
    new_pt3d = np.concatenate(new_pt3d, axis=0)

    return new_pt3d


def triangulate_with_topK_with_score(cam_K, cam_E, o_pt2d, o_pt_w, topK=3):
    new_pt3d = []
    reliable_mask_ls = []
    for i in range(o_pt_w.shape[1]):
        reliable_mask = (o_pt_w[:, i] >= 0.35)
        # unreliable_mask = o_pt_w[:, i] < 0.35

        topK_i = reliable_mask.sum()
        if topK_i < topK:
            topK_i = copy.deepcopy(topK)
            is_reliable = False
        else:
            is_reliable = True

        topK_idx = np.argsort(o_pt_w[:, i])[-topK_i:]
        _pt2d_ls = o_pt2d[topK_idx, i][:, None]
        _cam_K_ls = cam_K[topK_idx]
        _cam_E_ls = cam_E[topK_idx]
        _o_pt_w_ls = o_pt_w[topK_idx, i][:, None]
        weight = np.ones_like(_o_pt_w_ls)
        # weight[reliable_mask] = _o_pt_w_ls[reliable_mask]
        _pt3d = weighted_triangulate_multi_view_batch(_cam_K_ls, _cam_E_ls, _pt2d_ls, weight)
        new_pt3d.append(_pt3d)
        reliable_mask_ls.append(is_reliable)
    new_pt3d = np.concatenate(new_pt3d, axis=0)

    reliable_mask_ls = np.array(reliable_mask_ls)
    return new_pt3d, reliable_mask_ls

if __name__ == "__main__":
    
    cam_K = np.random.rand(6, 3, 3).astype(np.float32)  # 6个相机的内参
    cam_E = np.random.rand(6, 4, 4).astype(np.float32)  # 6个相机的外参
    o_pt2d = np.random.rand(6, 21, 2).astype(np.float32)  # 6个相机下的2D关键点
    o_pt_w = np.random.rand(6, 21).astype(np.float32)  # 2D关键点的权重

    # 计算3D关键点
    points_3d = weighted_triangulate_multi_view_batch(cam_K, cam_E, o_pt2d, o_pt_w)
    print("3D关键点位置：\n", points_3d)