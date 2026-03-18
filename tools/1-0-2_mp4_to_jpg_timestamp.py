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


def mp4_to_img(video_path: str, output_dir: str, fps: int = None):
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
            output_file = output_path / f"{frame_num:06d}.jpg"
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

    # remove the mp4 file
    os.remove(video_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_dir", type=str, default="/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/4-0-1_fisheye_calib")
    args = parser.parse_args()

    main_dir = args.main_dir
    input_path_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, "*/*.mp4")))
    # input_path_ls = [x for x in input_path_ls if 'k4a' not in x]

    output_dir_ls = []
    for input_path in input_path_ls:
        output_dir = input_path.replace('.mp4', '.rgb')
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir)
        
        output_dir_ls.append(output_dir)
        
    with mp.Pool(processes=len(input_path_ls)) as pool:
        pool.starmap(mp4_to_img, zip(input_path_ls, output_dir_ls))

    print("Done")
