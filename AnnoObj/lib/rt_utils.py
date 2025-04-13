import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
import roma


def cat_rt(r, t, r_type='vec'):
    """
    Concatenate rotation vectors and translation vectors.
    Args:
        r: (..., 3) or (..., 4) or (..., 3, 3)
        t: (..., 3)
        r_type: 'vec' or 'quat' or 'mat'
    Returns:
        rt_mat: (..., 4, 4)
    """
    if r_type == 'vec':
        rmat = R.from_rotvec(r).as_matrix()
        shape = r.shape[:-1]
    elif r_type == 'quat':
        rmat = R.from_quat(r).as_matrix()
        shape = r.shape[:-1]
    elif r_type == 'mat':
        rmat = r
        shape = r.shape[:-2]
    else:
        raise ValueError(f"Invalid rotation type: {r_type}")

    rt_mat = np.concatenate([rmat, t[..., None]], axis=-1)

    pad_array = np.array([0, 0, 0, 1])[None]
    if len(shape) == 0:
        ...
    else:
        for i in range(len(shape)):
            pad_array = np.expand_dims(pad_array, axis=0)
        pad_array = np.tile(pad_array, (*shape, 1, 1))

    rt_mat = np.concatenate([rt_mat, pad_array], axis=-2)
    return rt_mat


def cat_rt_torch(r, t, r_type='vec'):
    """
    Concatenate rotation vectors and translation vectors.
    Args:
        r: (..., 3) or (..., 4) or (..., 3, 3)
        t: (..., 3)
    """
    if r_type == 'vec':
        rmat = roma.rotvec_to_rotmat(r)
        shape = r.shape[:-1]
    elif r_type == 'quat':
        rmat = roma.unitquat_to_rotmat(r)
        shape = r.shape[:-1]
    elif r_type == 'mat':
        rmat = r
        shape = r.shape[:-2]
    else:
        raise ValueError(f"Invalid rotation type: {r_type}")

    rt_mat = torch.cat([rmat, t[..., None]], dim=-1)
    pad_array = torch.tensor([0, 0, 0, 1], device=r.device)[None]
    if len(shape) == 0:
        ...
    else:
        for i in range(len(shape)):
            pad_array = pad_array.unsqueeze(0)
        pad_array = pad_array.repeat(*shape, 1, 1)

    rt_mat = torch.cat([rt_mat, pad_array], dim=-2)
    return rt_mat
