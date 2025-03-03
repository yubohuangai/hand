import os
import cv2
import glob
import natsort



if __name__ == "__main__":
    src_dir = "/Users/jun/Downloads/TestFisheye/PRO_VID_20250301_173451_00_018.rgb"
    dst_dir = "/Users/jun/Downloads/TestFisheye/PRO_VID_20250301_173451_00_018.rgb.sample"
    ratio = 0.03

    os.system(f"rm -rf {dst_dir}")
    os.makedirs(dst_dir, exist_ok=True)
    img_ls = natsort.natsorted(glob.glob(os.path.join(src_dir, "*.png")))
    
    for i, img_p in enumerate(img_ls):
        if i % int(1 / ratio) != 0:
            continue
        os.system(f"cp {img_p} {dst_dir}")
