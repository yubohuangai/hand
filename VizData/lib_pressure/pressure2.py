import json
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
import os

try:
    json_path = 'lib_pressure/pressure_anchor.json'
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Pressure anchor file not found at: {json_path}")
        
    pressure_data = json.load(open(json_path))
    if 'index' not in pressure_data or 'weight' not in pressure_data:
        raise KeyError("Pressure data must contain 'index' and 'weight' fields")
        
    VERT2PRESSURE_INDEX = np.array(pressure_data['index'])
    VERT2PRESSURE_WEIGHT = np.array(pressure_data['weight'])
    VERT2PRESSURE_WEIGHT_PTH = torch.from_numpy(VERT2PRESSURE_WEIGHT).float()
except Exception as e:
    print(f"Error initializing pressure data: {str(e)}")
    raise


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

pressure_loc = np.array([
    [189, 1358],
    [278, 1610],
    [717, 1609],
    [803, 1359],
    [105, 1107],
    [363, 1108],
    [629, 1107],
    [888, 1107],
    [1162, 1240],
    [1102, 803],
    [1223, 805],
    [1162, 669],
    [888, 805],
    [890, 502],
    [932, 246],
    [890, 129],
    [631, 797],
    [630, 478],
    [666, 189],
    [622, 70],
    [363, 805],
    [363, 502],
    [407, 243],
    [363, 128],
    [104, 833],
    [104, 588],
    [146, 385],
    [104, 271],
])  


pressure_distrib_img = cv2.imread("./lib_pressure/pressure_distrib.jpg")
def viz_pressure_distribution(color_ls):
    img = pressure_distrib_img.copy()

    for i in range(pressure_loc.shape[0]):
        color = color_ls[i].tolist()
        cv2.circle(img, (pressure_loc[i, 0], pressure_loc[i, 1]), 40, color, -1)

    return img