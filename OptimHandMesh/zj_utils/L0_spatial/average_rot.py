import numpy as np
from .rotation_transform import *


def average_quaternion_numpy(Q, weights=None):
    """
    Compute the weighted average of a set of quaternions.

    Args:
        Q (np.ndarray): Nx4 array of quaternions (w, x, y, z).
        weights (np.ndarray, optional): N array of weights. If None, equal weights are used.

    Returns:
        np.ndarray: The average quaternion (w, x, y, z).
    """
    Q = np.asarray(Q)
    if weights is None:
        weights = np.ones(Q.shape[0])
    else:
        weights = np.asarray(weights)
        assert weights.shape[0] == Q.shape[0], "Mismatch in number of weights and quaternions."

    # Normalize weights
    weights = weights / np.sum(weights)

    # Ensure all quaternions are on the same hemisphere
    # Flip quaternions if w < 0 to keep them in the same orientation
    Q = np.where(Q[:, 0:1] < 0, -Q, Q)

    # Compute the weighted outer product matrix
    A = np.zeros((4, 4))
    for q, w in zip(Q, weights):
        A += w * np.outer(q, q)

    # Compute the eigenvector corresponding to the largest eigenvalue
    eigenvalues, eigenvectors = np.linalg.eigh(A)
    q_avg = eigenvectors[:, np.argmax(eigenvalues)]

    # Ensure the average quaternion has a positive scalar component
    if q_avg[0] < 0:
        q_avg = -q_avg

    return q_avg


def average_rotvec_numpy(Rvecs, weights=None):
    """
    Compute the weighted average of a set of rotation vectors.

    Args:
        Rvecs (np.ndarray): Nx3 array of rotation vectors.
        weights (np.ndarray, optional): N array of weights. If None, equal weights are used.

    Returns:
        np.ndarray: The average rotation vector.
    """
    Q = rotvec_to_quat(Rvecs)
    avg_Q = average_quaternion_numpy(Q, weights)
    avg_Rvec = rotmat_to_rotvec(quat_to_rotmat(avg_Q))
    return avg_Rvec


def average_rotmat_numpy(Rmat, weights=None):
    """
    Compute the weighted average of a set of rotation matrices.

    Args:
        Rmat (np.ndarray): Nx3x3 array of rotation matrices.
        weights (np.ndarray, optional): N array of weights. If None, equal weights are used.

    Returns:
        np.ndarray: The average rotation matrix.
    """
    Q = rotmat_to_quat(Rmat)
    avg_Q = average_quaternion_numpy(Q, weights)
    avg_Rmat = quat_to_rotmat(avg_Q)
    return avg_Rmat


def average_Rt_numpy(Rt, weights=None):
    """
    Compute the weighted average of a set of rotation matrices and translation vectors.
    Args:
        Rt (np.ndarray): Nx4x4 array of rotation matrices and translation vectors.
        weights (np.ndarray, optional): N array of weights. If None, equal weights are used.

    Returns:
        np.ndarray: The average rotation matrix and translation vector.
    """
    R = Rt[:, :3, :3]
    t = Rt[:, :3, 3]
    avg_R = average_rotmat_numpy(R, weights)
    # avg_t = average_translation_numpy(t, weights)
    avg_t = t * weights[:, None]
    avg_t = np.mean(avg_t, axis=0)
    avg_Rt = np.concatenate([avg_R, avg_t[:, :, None]], axis=2)
    padding = np.array([0, 0, 0, 1])[None, None, :].repeat(avg_Rt.shape[0], axis=0)
    avg_Rt = np.concatenate([avg_Rt, padding], axis=1)
    return avg_Rt


def average_quaternion_numpy_batch(Q, weights=None):
    """
    Compute the weighted average of a set of quaternions.
    Args:
        Q (np.ndarray): BxNx4 array of quaternions.
        weights (np.ndarray, optional): BxN array of weights. If None, equal weights are used.

    Returns:
        np.ndarray: The average quaternion.
    """
    B, N, _ = Q.shape
    
    avg_Q = np.zeros((B, 4))
    for b in range(B):
        b_weight = weights[b] if weights is not None else None
        avg_Q[b] = average_quaternion_numpy(Q[b], b_weight)
    return avg_Q


def average_rotvec_numpy_batch(Rvecs, weights=None):
    """
    Compute the weighted average of a set of rotation vectors.
    Args:
        Rvecs (np.ndarray): BxNx3 array of rotation vectors.
        weights (np.ndarray, optional): BxN array of weights. If None, equal weights are used.

    Returns:
        np.ndarray: The average rotation vector.
    """
    B, N, _ = Rvecs.shape
    avg_Rvecs = np.zeros((B, 3))
    for b in range(B):
        b_weight = weights[b] if weights is not None else None
        avg_Rvecs[b] = average_rotvec_numpy(Rvecs[b], b_weight)
    return avg_Rvecs


def average_rotmat_numpy_batch(Rmat, weights=None):
    """
    Compute the weighted average of a set of rotation matrices.
    Args:
        Rmat (np.ndarray): BxNx3x3 array of rotation matrices.
        weights (np.ndarray, optional): BxN array of weights. If None, equal weights are used.

    Returns:
        np.ndarray: The average rotation matrix.
    """
    B, N, _, _ = Rmat.shape
    avg_Rmat = np.zeros((B, 3, 3))
    for b in range(B):
        b_weight = weights[b] if weights is not None else None
        avg_Rmat[b] = average_rotmat_numpy(Rmat[b], b_weight)
    return avg_Rmat


def average_Rt_numpy_batch(Rt, weights=None):
    """
    Compute the weighted average of a set of rotation matrices and translation vectors.
    Args:
        Rt (np.ndarray): BxNx4x4 array of rotation matrices and translation vectors.
        weights (np.ndarray, optional): BxN array of weights. If None, equal weights are used.

    Returns:
        np.ndarray: The average rotation matrix and translation vector.
    """
    B, N, _, _ = Rt.shape

    avg_Rt = np.zeros((B, 4, 4))
    for b in range(B):
        avg_Rt[b, :3, :3] = average_rotmat_numpy(Rt[b, :, :3, :3], weights[b])
        avg_Rt[b, :3, 3] = np.sum(Rt[b, :, :3, 3] * weights[b], axis=0)
    return avg_Rt



