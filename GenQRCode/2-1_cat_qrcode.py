import cv2
import os
import numpy as np
import natsort


if __name__ == "__main__":
    img_dir = "./output/output_markers"
    output_dir = "./output/output_markers_cat"
    size = (2, 2)

    os.makedirs(output_dir, exist_ok=True)
    img_ls = natsort.natsorted(os.listdir(img_dir))
    img_ls = [os.path.join(img_dir, img) for img in img_ls]
    
    img0 = cv2.imread(img_ls[0])
    h, w = img0.shape[:2]
    img_cat = np.zeros((h * size[0], w * size[1], 3), dtype=np.uint8)

    for k in range(len(img_ls) // (size[0] * size[1])):
        for i in range(size[0]):
            for j in range(size[1]):
                print(k, i, j)
                print(k * size[0] * size[1] + i * size[1] + j)
                img_cat[i * h:(i + 1) * h, j * w:(j + 1) * w] = cv2.imread(img_ls[k * size[0] * size[1] + i * size[1] + j])

        cv2.imwrite(os.path.join(output_dir, f'{k}.png'), img_cat)