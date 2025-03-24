import os
import glob
import cv2
import natsort


def run(imgdir):
    img_ls = glob.glob(os.path.join(imgdir, "*.jpg"))
    img_ls = natsort.natsorted(img_ls)

    print(len(img_ls))

    img = cv2.imread(img_ls[0])
    H, W, C = img.shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter("output.mp4", fourcc, 15.0, (W, H))

    for i, img_p in enumerate(img_ls):
        img = cv2.imread(img_p)
        out.write(img)
    out.release()


if __name__ == "__main__":
    imgdir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/1-4-1_all_device_2/0-0_tmp/pressure/viz/split_1_drill"
    run(imgdir)


