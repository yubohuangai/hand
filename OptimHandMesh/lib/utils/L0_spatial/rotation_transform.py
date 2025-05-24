import numpy as np
from scipy.spatial.transform import Rotation as R


def rotvec_to_quat(rotvec):
    """
    Convert a rotation vector to a quaternion.
    Args:
        rotvec: numpy array of shape (:, 3)
    Returns:
        numpy array of shape (:, 4)
    """
    return R.from_rotvec(rotvec).as_quat()

def quat_to_rotvec(quat):
    """
    Convert a quaternion to a rotation vector.
    Args:
        quat: numpy array of shape (:, 4)
    Returns:
        numpy array of shape (:, 3)
    """
    return R.from_quat(quat).as_rotvec()


def rotmat_to_quat(rotmat):
    """
    Convert a rotation matrix to a quaternion.
    Args:
        rotmat: numpy array of shape (:, 3, 3)
    Returns:
        numpy array of shape (:, 4)
    """
    return R.from_matrix(rotmat).as_quat()


def quat_to_rotmat(quat):
    """
    Convert a quaternion to a rotation matrix.
    Args:
        quat: numpy array of shape (:, 4)
    Returns:
        numpy array of shape (:, 3, 3)
    """
    return R.from_quat(quat).as_matrix()


def rotmat_to_rotvec(rotmat):
    """
    Convert a rotation matrix to a rotation vector.
    Args:
        rotmat: numpy array of shape (:, 3, 3)
    Returns:
        numpy array of shape (:, 3)
    """
    return R.from_matrix(rotmat).as_rotvec()


def rotvec_to_rotmat(rotvec):
    """
    Convert a rotation vector to a rotation matrix.
    Args:
        rotvec: numpy array of shape (:, 3)
    Returns:
        numpy array of shape (:, 3, 3)
    """
    return R.from_rotvec(rotvec).as_matrix()


def rotmat_to_rot6d(rotmat):
    """
    Convert a rotation matrix to a 6D rotation matrix.
    Args:
        rotmat: numpy array of shape (:, 3, 3)
    Returns:
        numpy array of shape (:, 6)
    """
    return rotmat[..., :2].swapaxes(-1, -2).reshape(-1, 6)


def rot6d_to_rotmat(rot6d):
    """
    Convert a 6D rotation matrix to a rotation matrix.
    Args:
        rot6d: numpy array of shape (:, 6)
    Returns:
        numpy array of shape (:, 3, 3)
    """
    x = rot6d[..., 0:3]
    y = rot6d[..., 3:6]
    z = np.cross(x, y)
    z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    y = np.cross(z, x)
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    rotmat = np.stack([x, y, z], axis=-1)
    return rotmat


def rotvec_to_rot6d(rotvec):
    """
    Convert a rotation vector to a 6D rotation matrix.
    Args:
        rotvec: numpy array of shape (:, 3)
    Returns:
        numpy array of shape (:, 6)
    """
    rotmat = rotvec_to_rotmat(rotvec)
    rot6d = rotmat_to_rot6d(rotmat)
    return rot6d


def rot6d_to_rotvec(rot6d):
    """
    Convert a 6D rotation matrix to a rotation vector.
    """
    rotmat = rot6d_to_rotmat(rot6d)
    rotvec = rotmat_to_rotvec(rotmat)
    return rotvec


