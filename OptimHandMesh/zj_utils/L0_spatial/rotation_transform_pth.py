import torch
import roma


#! not tested
def rotvec_to_quat_pth(rotvec):
    """
    Convert a rotation vector to a quaternion.
    Args:
        rotvec: torch.Tensor of shape (..., 3)
    Returns:
        torch.Tensor of shape (..., 4)
    """
    return roma.rotvec_to_unitquat(rotvec)


def quat_to_rotvec_pth(quat):
    """
    Convert a quaternion to a rotation vector.
    Args:
        quat: torch.Tensor of shape (..., 4)
    Returns:
        torch.Tensor of shape (..., 3)
    """
    return roma.unitquat_to_rotvec(quat)


def rotmat_to_quat_pth(rotmat):
    """
    Convert a rotation matrix to a quaternion.
    Args:
        rotmat: torch.Tensor of shape (..., 3, 3)
    Returns:
        torch.Tensor of shape (..., 4)
    """
    return roma.rotmat_to_unitquat(rotmat)


def quat_to_rotmat_pth(quat):
    """
    Convert a quaternion to a rotation matrix.
    Args:
        quat: torch.Tensor of shape (..., 4)
    Returns:
        torch.Tensor of shape (..., 3, 3)
    """
    return roma.unitquat_to_rotmat(quat)


def rotmat_to_rotvec_pth(rotmat):
    """
    Convert a rotation matrix to a rotation vector.
    Args:
        rotmat: torch.Tensor of shape (..., 3, 3)
    Returns:
        torch.Tensor of shape (..., 3)
    """
    return roma.rotmat_to_rotvec(rotmat)

def rotvec_to_rotmat_pth(rotvec):
    """
    Convert a rotation vector to a rotation matrix.
    Args:
        rotvec: torch.Tensor of shape (..., 3)
    Returns:
        torch.Tensor of shape (..., 3, 3)
    """
    return roma.rotvec_to_rotmat(rotvec)


def rotmat_to_rot6d_pth(rotmat):
    """
    Convert a rotation matrix to a 6D rotation matrix.
    Args:
        rotmat: torch.Tensor of shape (..., 3, 3)
    Returns:
        torch.Tensor of shape (..., 6)
    """
    return rotmat[..., :2].swapaxes(-1, -2).reshape(-1, 6)

def rot6d_to_rotmat_pth(rot6d):
    """
    Convert a 6D rotation matrix to a rotation matrix.
    Args:
        rot6d: torch.Tensor of shape (..., 6)
    Returns:
        torch.Tensor of shape (..., 3, 3)
    """
    x = rot6d[..., 0:3]
    y = rot6d[..., 3:6]
    z = torch.cross(x, y, dim=-1)
    z = z / torch.norm(z, dim=-1, keepdim=True)
    y = torch.cross(z, x, dim=-1)
    y = y / torch.norm(y, dim=-1, keepdim=True)
    rotmat = torch.stack([x, y, z], dim=-1)
    return rotmat


def rotvec_to_rot6d_pth(rotvec):
    """
    Convert a rotation vector to a 6D rotation matrix.
    Args:
        rotvec: torch.Tensor of shape (..., 3)
    Returns:
        torch.Tensor of shape (..., 6)
    """
    rotmat = rotvec_to_rotmat_pth(rotvec)
    rot6d = rotmat_to_rot6d_pth(rotmat)
    return rot6d