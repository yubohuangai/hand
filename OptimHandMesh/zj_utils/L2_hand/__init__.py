import os
import json
import numpy as np

current_dir = os.path.dirname(__file__)
mano_info_path = os.path.join(current_dir, "mano_info.json")
mano_info = json.load(open(mano_info_path))

for k, v in mano_info.items():
    mano_info[k] = np.array(v)

face = mano_info["face"]
face_to_vert_index = mano_info["face_to_vert_index"]






