import json
import numpy as np
import torch

pressure_data = json.load(open('lib_pressure/pressure_anchor.json'))
VERT2PRESSURE_INDEX = np.array(pressure_data['index'])
VERT2PRESSURE_WEIGHT = np.array(pressure_data['weight'])
VERT2PRESSURE_WEIGHT_PTH = torch.from_numpy(VERT2PRESSURE_WEIGHT).float()


def vert_to_pressure_anchor(vert):
    global VERT2PRESSURE_WEIGHT_PTH

    if isinstance(vert, np.ndarray):
        vert_tri = vert[VERT2PRESSURE_INDEX, :]
        anchor = vert_tri * VERT2PRESSURE_WEIGHT[:, :, None]
        vec1 = vert_tri[:, 1, :] - vert_tri[:, 0, :]
        vec2 = vert_tri[:, 2, :] - vert_tri[:, 0, :]
        anchor = anchor.sum(axis=1)
        direction = np.cross(vec1, vec2, axis=1)
        direction = direction / (np.linalg.norm(direction, axis=1, keepdims=True) + 1e-8)

    elif isinstance(vert, torch.Tensor):
        vert_tri = vert[VERT2PRESSURE_INDEX, :]
        if VERT2PRESSURE_WEIGHT_PTH.device != vert.device:
            VERT2PRESSURE_WEIGHT_PTH = VERT2PRESSURE_WEIGHT_PTH.to(vert.device)

        anchor = vert_tri * VERT2PRESSURE_WEIGHT_PTH[:, :, None]
        vec1 = vert_tri[:, 1, :] - vert_tri[:, 0, :]
        vec2 = vert_tri[:, 2, :] - vert_tri[:, 0, :]
        anchor = anchor.sum(dim=1)
        direction = torch.cross(vec1, vec2, dim=1)
        direction = direction / (torch.norm(direction, dim=1, keepdim=True) + 1e-8)

    else:
        raise ValueError(f"Invalid type: {type(vert)}")
    return anchor, direction


def batch_vert_to_pressure_anchor(vert):
    global VERT2PRESSURE_WEIGHT_PTH

    if isinstance(vert, np.ndarray):
        vert_tri = vert[:, VERT2PRESSURE_INDEX, :]
        anchor = vert_tri * VERT2PRESSURE_WEIGHT[None, :, :, None]
        anchor = anchor.sum(axis=2)
        vec1 = vert_tri[:, :, 1, :] - vert_tri[:, :, 0, :]
        vec2 = vert_tri[:, :, 2, :] - vert_tri[:, :, 0, :]
        direction = np.cross(vec1, vec2, axis=2)
        direction = direction / (np.linalg.norm(direction, axis=2, keepdims=True) + 1e-8)

    elif isinstance(vert, torch.Tensor):

        vert_tri = vert[:, VERT2PRESSURE_INDEX, :]

        if VERT2PRESSURE_WEIGHT_PTH.device != vert.device:
            VERT2PRESSURE_WEIGHT_PTH = VERT2PRESSURE_WEIGHT_PTH.to(vert.device)
        anchor = vert_tri * VERT2PRESSURE_WEIGHT_PTH[None, :, :, None]
        anchor = anchor.sum(dim=2)
        vec1 = vert_tri[:, :, 1, :] - vert_tri[:, :, 0, :]
        vec2 = vert_tri[:, :, 2, :] - vert_tri[:, :, 0, :]
        direction = torch.cross(vec1, vec2, dim=2)
        direction = direction / (torch.norm(direction, dim=2, keepdim=True) + 1e-8)
    
    else:
        raise ValueError(f"Invalid type: {type(vert)}")
    return anchor, direction

