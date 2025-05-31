import torch
from . import face, face_to_vert_index  # assumed to be torch.Tensor with shape (M, 3) and (N, K)


def get_hand_face_normal(vert: torch.Tensor) -> torch.Tensor:
    """
    Compute face normals of MANO hand mesh.
    Args:
        vert (Tensor): (N, 3) vertices
    Returns:
        Tensor: (M, 3) normalized face normals
    """
    v1 = vert[face[:, 0]]
    v2 = vert[face[:, 1]]
    v3 = vert[face[:, 2]]

    vec1 = v2 - v1
    vec1 = vec1 / vec1.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    vec2 = v3 - v1
    vec2 = vec2 / vec2.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    normal = torch.cross(vec1, vec2, dim=-1)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return normal


def get_hand_face_normal_batch(vert: torch.Tensor) -> torch.Tensor:
    """
    Compute face normals of MANO hand mesh.
    Args:
        vert (Tensor): (B, N, 3) vertices
    Returns:
        Tensor: (B, M, 3) normalized face normals
    """
    assert vert.ndim == 3 and vert.shape[2] == 3, "vert must be a BxNx3 tensor"
    B, N, _ = vert.shape
    face_normal = torch.vmap(get_hand_face_normal)(vert)
    return face_normal


def get_hand_vert_normal(vert: torch.Tensor) -> torch.Tensor:
    """
    Compute vertex normals by averaging adjacent face normals.
    Args:
        vert (Tensor): (N, 3) vertices
    Returns:
        Tensor: (N, 3) normalized vertex normals
    """
    device = vert.device
    face_normal = get_hand_face_normal(vert)  # (M, 3)
    dummy_normal = torch.zeros((1, 3), dtype=face_normal.dtype, device=device)
    face_normal = torch.cat([face_normal, dummy_normal], dim=0)  # (M+1, 3)

    vert_normal = face_normal[face_to_vert_index].sum(dim=1)
    vert_normal = vert_normal / vert_normal.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return vert_normal


def get_hand_vert_normal_batch(vert: torch.Tensor) -> torch.Tensor:
    """
    Compute vertex normals by averaging adjacent face normals.
    Args:
        vert (Tensor): (B, N, 3) vertices
    Returns:
        Tensor: (B, N, 3) normalized vertex normals
    """
    assert vert.ndim == 3 and vert.shape[2] == 3, "vert must be a BxNx3 tensor"
    B, N, _ = vert.shape
    
    vert_normal = torch.vmap(get_hand_vert_normal)(vert)
    return vert_normal