import os
import cv2
import glob
import natsort
import multiprocessing as mp
import numpy as np

from lib_timesync.QRCode import detect_QRCode



def detect_from_img(args):
    img_p, index, img_num = args
    print(f"Processing {index} / {img_num}", end="\r")
    img = cv2.imread(img_p)
    out = detect_QRCode(img)
    if len(out) == 0:
        ret = None
    elif len(out) == 1:
        ret = out[0].data.decode('utf-8')
    else:
        area_ls = []
        for o in out:
            pt1 = (o.polygon[0].x, o.polygon[0].y)
            pt2 = (o.polygon[1].x, o.polygon[1].y)
            pt3 = (o.polygon[2].x, o.polygon[2].y)
            pt4 = (o.polygon[3].x, o.polygon[3].y)
            
            l1 = np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)
            l2 = np.sqrt((pt2[0] - pt3[0])**2 + (pt2[1] - pt3[1])**2)
            area = l1 * l2
            area_ls.append(area)
        ret = out[np.argmax(area_ls)]
        ret = ret.data.decode('utf-8')

    return ret


if __name__ == "__main__":
    img_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/HOI-P/k4a_000050215012/2025-02-28_13-41-44.rgb"
    save_dir = f"{img_dir}.qrcode"
    img_ls = natsort.natsorted(glob.glob(os.path.join(img_dir, "*.png")))
    index = np.arange(len(img_ls))
    img_num = len(img_ls)
    
    with mp.Pool(mp.cpu_count()) as pool:
        ret_ls = pool.map(detect_from_img, zip(img_ls, index, [img_num]*len(img_ls)))
        
    ret_ls = np.array(ret_ls)
    np.savetxt(save_dir, ret_ls, fmt="%s")