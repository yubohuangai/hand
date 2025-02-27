import av
import cv2
import numpy as np
import os
import tqdm


def compress_rgb(video_path, output_path):
    src_container = av.open(video_path)
    rgb_stream = src_container.streams.video[0]

    bar = tqdm.tqdm(total=rgb_stream.frames, desc="Compress and undistort RGB: ")
    for frame in src_container.decode(rgb_stream):
        # img = frame.to_image()
        # img = np.array(img)
        # new_frame = av.VideoFrame.from_image(PIL.Image.fromarray(img))

        new_frame = frame
        
        if bar.n == 0:
            output_container = av.open(output_path, mode="w")
            output_rgb_stream = output_container.add_stream("h264", rate=rgb_stream.average_rate)
            output_rgb_stream.width = rgb_stream.width
            output_rgb_stream.height = rgb_stream.height
            output_rgb_stream.pix_fmt = "yuv420p"
            output_rgb_stream.options = {"crf": "16"}


        for packet in output_rgb_stream.encode(new_frame):
            output_container.mux(packet)
        bar.update(1)

    for packet in output_rgb_stream.encode(new_frame):
        output_container.mux(packet)

    output_container.close()    
    src_container.close()


def compress_depth(video_path, output_dir):
    src_container = av.open(video_path)
    depth_stream = src_container.streams.video[1]

    bar = tqdm.tqdm(total=depth_stream.frames, desc="Compress and undistort Depth: ")
    for frame in src_container.decode(depth_stream):
        img = frame.to_ndarray()
        
        fake_img = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
        fake_img[:, :, 0] = img % 256
        fake_img[:, :, 1] = img // 256

        if bar.n == 0:
            os.makedirs(output_dir, exist_ok=True)
        cv2.imwrite(f"{output_dir}/{bar.n:06d}.png", fake_img)
        bar.update(1)


if __name__ == "__main__":
    video_path = "./data/output.mkv"
    output_path = "./data/output_compressed_rgb.mp4"
    compress_rgb(video_path, output_path)

    output_dir = "./data/output_compressed_depth"
    compress_depth(video_path, output_dir)
