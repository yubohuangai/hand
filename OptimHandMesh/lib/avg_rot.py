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

def average_quaternion_batch(Q, weights=None):
    # Q: (B, n, 4)
    # weights: (B, n)
    # return: (B, 4)
    if weights is None:
        weights = torch.ones(Q.shape[0], Q.shape[1], device=Q.device) / Q.shape[1]
        
    q_avg_ls = []
    for i in range(Q.shape[0]):
        q_avg = average_quaternion_torch(Q[i], weights[i])
        q_avg_ls.append(q_avg)
    q_avg = torch.stack(q_avg_ls, dim=0)
    return q_avg

