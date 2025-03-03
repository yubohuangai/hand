import av
import os
from pathlib import Path
from tqdm import tqdm
import cv2
import multiprocessing as mp
import shutil
import glob
import natsort
import numpy as np


def mp4_to_png(video_path: str, output_dir: str, fps: int = None):
    """
    Convert an MP4 file to a sequence of PNG images.
    
    Args:
        video_path (str): Path to the input MP4 file
        output_dir (str): Directory where PNG files will be saved
        fps (int, optional): If specified, extract frames at this rate. 
                           If None, extract all frames.
    """
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Open the video file with hardware acceleration
    container = av.open(video_path)
    stream = container.streams.video[0]
    
    # Get total number of frames for progress bar
    total_frames = stream.frames
    if total_frames == 0:  # If frames not available, estimate from duration and rate
        total_frames = int(stream.duration * stream.rate * stream.time_base)
    
    # Set the frame extraction rate if specified
    if fps is not None:
        stream.codec_context.skip_frame = 'NONKEY'
        stream.codec_context.fps = fps

    # Extract frames with progress bar
    timestamp_ls = []
    with tqdm(total=total_frames, desc="Extracting frames") as pbar:
        for frame_num, frame in enumerate(container.decode(stream)):
            # Generate output filename with leading zeros for proper sorting
            output_file = output_path / f"frame_{frame_num:06d}.png"
            # Save the frame as PNG
            timestamp = frame.time
            timestamp_ls.append(timestamp)
            img = frame.to_image()
            img = np.array(img)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_file), img)
            pbar.update(1)

    container.close()

    with open(video_path.replace('.mp4', '.timestamp'), 'w') as f:
        for timestamp in timestamp_ls:
            f.write(f"{timestamp}\n")


if __name__ == "__main__":
    # input_path = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\2025-02-07_17-43-15.mp4"
    # output_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\2025-02-07_17-43-15.png"

    main_dir = "/Users/jun/Downloads/TestFisheye"
    input_path_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, "*.mp4")))
    # print(input_path_ls)
    # exit()
    input_path_ls = [
        "/Users/jun/Downloads/TestFisheye/Instra_Mi14P.mp4",
        "/Users/jun/Downloads/TestFisheye/Mi14P_Instra.mp4",
        "/Users/jun/Downloads/TestFisheye/Mi14P_intrinsic.mp4"
    ]


    output_dir_ls = []
    for input_path in input_path_ls:
        output_dir = input_path.replace('.mp4', '.rgb')
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir)
        
        output_dir_ls.append(output_dir)
        
    with mp.Pool(processes=len(input_path_ls)) as pool:
        pool.starmap(mp4_to_png, zip(input_path_ls, output_dir_ls))

    print("Done")
