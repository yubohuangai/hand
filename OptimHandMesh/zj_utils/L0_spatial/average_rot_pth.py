import torch
from .rotation_transform_pth import *


def average_quaternion_torch(Q: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    Compute the weighted average of a set of unit quaternions using PyTorch.
    Args:
        Q (torch.Tensor): Tensor of shape (N, 4) containing quaternions in (w, x, y, z) format.
        weights (torch.Tensor, optional): Tensor of shape (N,) containing non-negative weights.

    Returns:
        torch.Tensor: Tensor of shape (4,) representing the averaged quaternion (w, x, y, z).
    """
    assert Q.ndim == 2 and Q.shape[1] == 4, "Q must be a Nx4 tensor"
    N = Q.shape[0]
    if weights is None:
        weights = torch.ones(N, dtype=Q.dtype, device=Q.device)
    else:
        assert weights.shape[0] == N, "Weights must have shape (N,)"
        weights = weights.to(Q.dtype)

    # Normalize weights to sum to 1
    weights = weights / torch.sum(weights)

    # Ensure all quaternions are on the same hemisphere
    signs = torch.where(Q[:, 0] < 0, -1.0, 1.0).unsqueeze(1)  # Shape: (N, 1)
    Q = Q * signs  # Flip quaternions where w < 0

    # Create the accumulator matrix A (4x4)
    A = torch.zeros((4, 4), dtype=Q.dtype, device=Q.device)
    for i in range(N):
        q = Q[i].unsqueeze(1)  # Shape: (4, 1)
        A = A + weights[i] * (q @ q.T)

    # Compute the eigenvector corresponding to the largest eigenvalue
    eigenvalues, eigenvectors = torch.linalg.eigh(A)  # Returns ascending order
    q_avg = eigenvectors[:, -1]  # Eigenvector with largest eigenvalue

    # Ensure final quaternion has positive scalar part (w > 0)
    sign = torch.where(q_avg[0] < 0, -1.0, 1.0)
    q_avg = q_avg * sign

    return q_avg


def average_rotvec_torch(rotvec: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    Compute the weighted average of a set of rotation vectors using PyTorch.
    Args:
        rotvec: torch.Tensor of shape (N, 3) containing rotation vectors.
        weights: torch.Tensor of shape (N,) containing non-negative weights.
    Returns:
        torch.Tensor of shape (3,) representing the averaged rotation vector.
    """
    assert rotvec.ndim == 2 and rotvec.shape[1] == 3, "rotvec must be a Nx3 tensor"
    N = rotvec.shape[0]
    Q = rotvec_to_quat_pth(rotvec)
    q_avg = average_quaternion_torch(Q, weights)
    rotvec_avg = quat_to_rotvec_pth(q_avg)
    return rotvec_avg


def average_rotmat_torch(rotmat: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    Compute the weighted average of a set of rotation matrices using PyTorch.
    Args:
        rotmat: torch.Tensor of shape (N, 3, 3) containing rotation matrices.
        weights: torch.Tensor of shape (N,) containing non-negative weights.
    Returns:
        torch.Tensor of shape (3, 3) representing the averaged rotation matrix.
    """
    assert rotmat.ndim == 3 and rotmat.shape[1] == 3 and rotmat.shape[2] == 3, "rotmat must be a Nx3x3 tensor"
    Q = rotmat_to_quat_pth(rotmat)
    q_avg = average_quaternion_torch(Q, weights)
    rotmat_avg = quat_to_rotmat_pth(q_avg)
    return rotmat_avg


def average_Rt_torch(Rt: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    Compute the weighted average of a set of rigid transformations (rotation and translation) using PyTorch.
    Args:
        Rt: torch.Tensor of shape (N, 4, 4) containing rigid transformations.
        weights: torch.Tensor of shape (N,) containing non-negative weights.
    Returns:
        torch.Tensor of shape (4, 4) representing the averaged rigid transformation.
    """
    assert Rt.ndim == 3 and Rt.shape[1] == 4 and Rt.shape[2] == 4, "Rt must be a Nx4x4 tensor"
    R = Rt[..., :3, :3]
    t = Rt[..., :3, 3]
    avg_R = average_rotmat_torch(R, weights)
    avg_t = t * weights[:, None]
    avg_t = torch.mean(avg_t, dim=0)
    avg_Rt = torch.cat([avg_R, avg_t[:, :, None]], dim=2)
    padding = torch.tensor([0, 0, 0, 1], dtype=avg_Rt.dtype, device=avg_Rt.device)
    padding = padding[None, None, :].repeat(avg_Rt.shape[0], 1, 1)
    avg_Rt = torch.cat([avg_Rt, padding], dim=1)
    return avg_Rt


def average_quaternion_torch_batch(Q: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    Compute the weighted average of a set of unit quaternions using PyTorch.
    Args:
        Q (torch.Tensor): Tensor of shape (B, N, 4) containing quaternions in (w, x, y, z) format.
        weights (torch.Tensor, optional): Tensor of shape (B, N) containing non-negative weights.
    Returns:
        torch.Tensor: Tensor of shape (B, 4) representing the averaged quaternion (w, x, y, z).
    """
    assert Q.ndim == 3 and Q.shape[2] == 4, "Q must be a BxNx4 tensor"
    B, N, _ = Q.shape

    if weights is None:
        weights = torch.ones(B, N, dtype=Q.dtype, device=Q.device)
    else:
        assert weights.shape[0] == B and weights.shape[1] == N, "Weights must have shape (B, N)"
        weights = weights.to(Q.dtype)

    avg_Q = torch.vmap(average_quaternion_torch)(Q, weights)
    return avg_Q


def average_rotvec_torch_batch(rotvec: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    Compute the weighted average of a set of rotation vectors using PyTorch.
    Args:
        rotvec: torch.Tensor of shape (B, N, 3) containing rotation vectors.
        weights: torch.Tensor of shape (B, N) containing non-negative weights.
    Returns:
        torch.Tensor of shape (B, 3) representing the averaged rotation vector.
    """
    assert rotvec.ndim == 3 and rotvec.shape[2] == 3, "rotvec must be a BxNx3 tensor"
    B, N, _ = rotvec.shape

    if weights is None:
        weights = torch.ones(B, N, dtype=rotvec.dtype, device=rotvec.device)
    else:
        assert weights.shape[0] == B and weights.shape[1] == N, "Weights must have shape (B, N)"
        weights = weights.to(rotvec.dtype)

    rot_Q = rotvec_to_quat_pth(rotvec)
    avg_Q = torch.vmap(average_quaternion_torch)(rot_Q, weights)
    avg_rotvec = quat_to_rotvec_pth(avg_Q)
    return avg_rotvec


def average_rotmat_torch_batch(rotmat: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    Compute the weighted average of a set of rotation matrices using PyTorch.
    Args:
        rotmat: torch.Tensor of shape (B, N, 3, 3) containing rotation matrices.
        weights: torch.Tensor of shape (B, N) containing non-negative weights.
    Returns:
        torch.Tensor of shape (B, 3, 3) representing the averaged rotation matrix.
    """
    assert rotmat.ndim == 3 and rotmat.shape[1] == 3 and rotmat.shape[2] == 3, "rotmat must be a BxNx3x3 tensor"
    B, N, _, _ = rotmat.shape

    if weights is None:
        weights = torch.ones(B, N, dtype=rotmat.dtype, device=rotmat.device)
    else:
        assert weights.shape[0] == B and weights.shape[1] == N, "Weights must have shape (B, N)"
        weights = weights.to(rotmat.dtype)

    rot_Q = rotmat_to_quat_pth(rotmat)
    avg_Q = torch.vmap(average_quaternion_torch)(rot_Q, weights)
    avg_rotmat = quat_to_rotmat_pth(avg_Q)
    return avg_rotmat


def average_Rt_torch_batch(Rt: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    Compute the weighted average of a set of rigid transformations (rotation and translation) using PyTorch.
    Args:
        Rt: torch.Tensor of shape (B, N, 4, 4) containing rigid transformations.
        weights: torch.Tensor of shape (B, N) containing non-negative weights.
    Returns:
        torch.Tensor of shape (B, 4, 4) representing the averaged rigid transformation.
    """
    assert Rt.ndim == 3 and Rt.shape[1] == 4 and Rt.shape[2] == 4, "Rt must be a BxNx4x4 tensor"
    B, N, _, _ = Rt.shape

    if weights is None:
        weights = torch.ones(B, N, dtype=Rt.dtype, device=Rt.device)
    else:
        assert weights.shape[0] == B and weights.shape[1] == N, "Weights must have shape (B, N)"
        weights = weights.to(Rt.dtype)

    avg_R = average_rotmat_torch_batch(Rt[..., :3, :3], weights)
    avg_t = Rt[..., :3, 3] * weights[:, :, None]
    avg_t = torch.mean(avg_t, dim=1)
    avg_Rt = torch.cat([avg_R, avg_t[:, :, None]], dim=2)
    padding = torch.tensor([0, 0, 0, 1], dtype=avg_Rt.dtype, device=avg_Rt.device)
    padding = padding[None, None, :].repeat(avg_Rt.shape[0], 1, 1)
    avg_Rt = torch.cat([avg_Rt, padding], dim=1)
    return avg_Rt
    

