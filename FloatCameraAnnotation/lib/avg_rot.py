import numpy as np
from scipy.spatial.transform import Rotation as R
import torch


def average_quaternion_numpy(Q, weights=None):
    if weights is None:
        weights = np.ones(len(Q)) / len(Q)
    A = np.zeros((4, 4))
    weight_sum = np.sum(weights)

    oriented_Q = ((Q[:, 0:1] > 0).astype(float) - 0.5) * 2 * Q
    A = np.einsum('bi,bk->bik', oriented_Q, oriented_Q)
    A = np.sum(np.einsum('bij,b->bij', A, weights), axis=0)
    A /= weight_sum

    eigenvalues, eigenvectors = np.linalg.eigh(A)
    q_avg = eigenvectors[:, -1]
    if q_avg[0] < 0:
        return -q_avg
    return q_avg


def average_quaternion_torch(Q, weights=None):
    if weights is None:
        weights = torch.ones(len(Q), device=Q.device) / len(Q)
    A = torch.zeros((4, 4), device=Q.device)
    weight_sum = torch.sum(weights)

    oriented_Q = ((Q[:, 0:1] > 0).float() - 0.5) * 2 * Q
    A = torch.einsum("bi,bk->bik", (oriented_Q, oriented_Q))
    A = torch.sum(torch.einsum("bij,b->bij", (A, weights)), 0)
    A /= weight_sum

    q_avg = torch.linalg.eigh(A)[1][:, -1]
    if q_avg[0] < 0:
        return -q_avg
    return q_avg


def average_rt_top_ratio(rt_ls, top_ratio=0.7):
    rmat_ls = rt_ls[:, :3, :3]
    rquat_ls = R.from_matrix(rmat_ls).as_quat()
    rquat_mean = average_quaternion_numpy(rquat_ls)
    rvec_mean = R.from_quat(rquat_mean).as_rotvec()

    rvec_ls = R.from_matrix(rmat_ls).as_rotvec()
    rvec_diff = np.linalg.norm(rvec_ls - rvec_mean[None, :], axis=1)
    top_idx = np.argsort(rvec_diff)[:int(top_ratio * len(rvec_diff))]

    rquat_top_ls = rquat_ls[top_idx]
    rquat_top_mean = average_quaternion_numpy(rquat_top_ls)
    rmat_top_mean = R.from_quat(rquat_top_mean).as_matrix()

    t_ls = rt_ls[:, :3, 3]
    t_mean = np.mean(t_ls, axis=0)
    t_diff = np.linalg.norm(t_ls - t_mean[None, :], axis=1)
    top_idx = np.argsort(t_diff)[:int(top_ratio * len(t_diff))]

    t_top_ls = t_ls[top_idx]
    t_top_mean = np.mean(t_top_ls, axis=0)
    
    rt_top_mean = np.concatenate([rmat_top_mean, t_top_mean[:, None]], axis=1)
    rt_top_mean = np.concatenate([rt_top_mean, np.array([0, 0, 0, 1])[None]], axis=0)

    return rt_top_mean
