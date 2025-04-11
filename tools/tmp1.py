import pickle
import numpy as np
import torch
import json
import pprint
import os
from scipy.spatial.transform import Rotation as R


path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/2-1_calib_Aruco/rel_aruco_pose.pkl"
with open(path, 'rb') as f:
    data = pickle.load(f)

rq = data['rel_aruco_rq']
t = data['rel_aruco_t']

rm = R.from_quat(rq).as_matrix()

rt = np.eye(4)[None].repeat(len(rm), axis=0)
rt[:, :3, :3] = rm
rt[:, :3, 3] = t

save_path = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/0-1_aruco_reletive_pose"


for i in range(len(rt)):
    np.savetxt(os.path.join(save_path, f"{i:03d}.txt"), rt[i])

