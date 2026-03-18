import av
import cv2
import numpy as np
import glob
import natsort
import os


# def imgdir_to_video(imgdir, save_path, fps=30):
#     img_p_ls = natsort.natsorted(glob.glob(os.path.join(imgdir, "*.jpg")))
#     if len(img_p_ls) == 0:
#         print(f"Warning: No images found in {imgdir}")
#         return

#     img0 = cv2.imread(img_p_ls[0])
#     H, W = img0.shape[:2]

#     container = av.open(save_path, mode="w", format="mp4")
#     stream = container.add_stream("h264", rate=fps)
#     stream.width = W
#     stream.height = H
#     stream.pix_fmt = "yuv420p"

#     for img_p in img_p_ls:
#         img = cv2.imread(img_p) # ((4080, 5760, 3))
#         frame = av.VideoFrame.from_ndarray(img, format="bgr24")
#         packet = stream.encode(frame)
#         container.mux(packet)
    
#     for packet in stream.encode():
#         container.mux(packet)

#     container.close()

def imgdir_to_video(imgdir, save_path, fps=30):
    img_p_ls = natsort.natsorted(glob.glob(os.path.join(imgdir, "*.jpg")))
    img0 = cv2.imread(img_p_ls[0])
    H, W = img0.shape[:2]

    container = av.open(save_path, mode="w", format="mp4")

    # stream = container.add_stream("libx264", rate=fps)
    stream = container.add_stream("mpeg4", rate=fps)  # fallback

    stream.width = W
    stream.height = H
    stream.pix_fmt = "yuv420p"

    for img_p in img_p_ls:
        img = cv2.imread(img_p)

        if img is None:
            print(f"Warning: failed to load {img_p}")
            continue

        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H))

        frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        frame = frame.reformat(format='yuv420p')

        for packet in stream.encode(frame):
            container.mux(packet)

    # flush encoder
    for packet in stream.encode():
        container.mux(packet)

    container.close()
    
