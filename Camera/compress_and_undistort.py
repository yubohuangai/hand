import av
import cv2
import numpy as np
import PIL
import tqdm

from camera_info import AZURE_KINECT

def compress_and_undistort_rgb(video_path, camera_info, output_path):
    src_container = av.open(video_path)
    rgb_stream = src_container.streams.video[0]

    bar = tqdm.tqdm(total=rgb_stream.frames, desc="Compress and undistort RGB: ")
    for frame in src_container.decode(rgb_stream):
        img = frame.to_image()
        img = np.array(img)
        undistorted_img = cv2.undistort(img, camera_info["INTRINSIC"], camera_info["DISTORTION"])
        
        new_frame = av.VideoFrame.from_image(PIL.Image.fromarray(undistorted_img))
        
        if bar.n == 0:
            output_container = av.open(output_path, mode="w")
            height, width = undistorted_img.shape[:2]
            output_rgb_stream = output_container.add_stream("h264", rate=rgb_stream.average_rate)
            output_rgb_stream.width = rgb_stream.width
            output_rgb_stream.height = rgb_stream.height
            output_rgb_stream.pix_fmt = "yuv420p"
            output_rgb_stream.options = {"crf": "4"}


        for packet in output_rgb_stream.encode(new_frame):
            output_container.mux(packet)
        bar.update(1)

    for packet in output_rgb_stream.encode(new_frame):
        output_container.mux(packet)

    output_container.close()    
    src_container.close()


if __name__ == "__main__":
    video_path = "./data/output.mkv"
    camera_info = AZURE_KINECT["001512595012"]
    output_path = "./data/output_compressed_rgb.mp4"
    compress_and_undistort_rgb(video_path, camera_info, output_path)
