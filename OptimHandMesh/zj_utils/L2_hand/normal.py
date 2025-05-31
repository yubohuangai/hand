import numpy as np
from . import face, face_to_vert_index


def get_hand_face_normal(vert):
    """
    Get the normal of the faces of a mano hand.
    Args:
        vert: (N, 3)
    Returns:
        normal: (M, 3)
    """
    v1 = vert[face[:, 0]]
    v2 = vert[face[:, 1]]
    v3 = vert[face[:, 2]]

    vec1 = v2 - v1
    vec1 = vec1 / (np.linalg.norm(vec1, axis=-1, keepdims=True) + 1e-8)
    vec2 = v3 - v1
    vec2 = vec2 / (np.linalg.norm(vec2, axis=-1, keepdims=True) + 1e-8)

    normal = np.cross(vec1, vec2)
    normal = normal / (np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-8)
    return normal


def get_hand_vert_normal(vert):
    """
    Get the normal of the vertices of a mano hand.
    Args:
        vert: (N, 3)
    Returns:
        normal: (N, 3)
    """
    face_normal = get_hand_face_normal(vert)
    dummy_normal = np.zeros([1, 3], dtype=face_normal.dtype)
    face_normal = np.concatenate([face_normal, dummy_normal], axis=0)

    vert_normal = face_normal[face_to_vert_index].sum(axis=1)
    vert_normal = vert_normal / (np.linalg.norm(vert_normal, axis=-1, keepdims=True) + 1e-8)
    return vert_normal