import numpy as np
import cv2
import matplotlib.pyplot as plt

# 点 1: (193, 1364)
# 点 2: (279, 1613)
# 点 3: (717, 1609)
# 点 4: (802, 1361)
# 点 5: (105, 1107)
# 点 6: (363, 1108)
# 点 7: (629, 1107)
# 点 8: (888, 1107)
# 点 9: (1162, 1242)
# 点 10: (1102, 805)
# 点 11: (1223, 805)
# 点 12: (1162, 669)
# 点 13: (888, 805)
# 点 14: (890, 502)
# 点 15: (930, 243)
# 点 16: (890, 129)
# 点 17: (631, 797)
# 点 18: (631, 480)
# 点 19: (664, 187)
# 点 20: (624, 72)
# 点 21: (363, 805)
# 点 22: (363, 502)
# 点 23: (405, 243)
# 点 24: (363, 128)
# 点 25: (104, 833)
# 点 26: (102, 588)
# 点 27: (146, 385)
# 点 28: (104, 271)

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


def viz_pressure_distribution(color_ls, img_path="/Users/jun/Repository/Research/6-HOFE/code/DataCollection/VizData/lib_pressure/压力分布3.jpg"):
    img = cv2.imread(img_path)

    for i in range(pressure_loc.shape[0]):
        color = color_ls[i].tolist()
        cv2.circle(img, (pressure_loc[i, 0], pressure_loc[i, 1]), 40, color, -1)

    return img


if __name__ == "__main__":
    # get random jet color
    color_ls = plt.cm.jet(np.linspace(0, 1, pressure_loc.shape[0]))[:, :3]
    color_ls = (color_ls * 255).astype(np.uint8)
    img = viz_pressure_distribution(color_ls)
    img = cv2.resize(img, (img.shape[1]//2, img.shape[0]//2))
    cv2.imshow("img", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()



