import pickle
from lib.viz_pcl import *


# with open("/Users/jun/Repository/Research/6-HOFE/code/DataCollection/VizData/tmp.pkl", "rb") as f:
#     data = pickle.load(f)

# for k, v in data.items():
#     print(k, v.shape)

# o3d_ls = visualize_3d_data([data["hand"], data["obj"]], is_show=False)

# normal = np.stack([data["hand"], data["hand"] + data["hand_normal"] * 5], axis=0)

# line_o3d = []
# for i in range(normal.shape[1]):
#     line_o3d.append(visualize_line(normal[:, i], is_show=False))

# # visualize_3d_data([data["hand"], data["obj"], line_o3d])

# o3d.visualization.draw_geometries(o3d_ls + line_o3d)


with open("tmp.pkl", "rb") as f:
    data = pickle.load(f)


visualize_3d_data([data["base_j"], data["c_j"]], pcls_color=[[1, 0, 0], [0, 1, 0]])



