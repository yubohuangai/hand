import av
import os
from pathlib import Path
from tqdm import tqdm
import cv2
import multiprocessing as mp
import shutil
import glob
import natsort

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
    container = av.open(video_path, options={'hwaccel': 'auto'})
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
    with tqdm(total=total_frames, desc="Extracting frames") as pbar:
        for frame_num, frame in enumerate(container.decode(stream)):
            # Generate output filename with leading zeros for proper sorting
            output_file = output_path / f"frame_{frame_num:06d}.png"
            # Save the frame as PNG
            frame.to_image().save(output_file)
            pbar.update(1)

    container.close()

def mp4_to_png_cv2(video_path: str, output_dir: str, fps: int = None):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Set FPS if specified
    if fps is not None:
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(original_fps / fps)
    else:
        frame_interval = 1
    
    with tqdm(total=total_frames, desc="Extracting frames") as pbar:
        frame_num = 0
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_interval == 0:
                output_file = output_path / f"frame_{frame_num:06d}{img_type}"
                cv2.imwrite(str(output_file), frame)
                frame_num += 1
            
            frame_count += 1
            pbar.update(1)
    
    cap.release()




if __name__ == "__main__":
    # input_path = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\2025-02-07_17-43-15.mp4"
    # output_dir = r"C:\JunZhou\project\data\device_k4a_0\calib_pressure_2\000050215012\2025-02-07_17-43-15.png"

    main_dir = "/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/HandObject"
    input_path_ls = natsort.natsorted(glob.glob(os.path.join(main_dir, "*/*.mp4")))
    # print(input_path_ls)
    # exit()
    # input_path_ls = [
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000050215012/2025-02-18_11-52-40.mp4",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000619514412/2025-02-18_11-52-40.mp4",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000623301312/2025-02-18_10-47-00.mp4",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000756301312/2025-02-18_10-47-00.mp4",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/000757214012/2025-02-18_11-56-12.mp4",
    #     r"/mnt/SSD_1T/jzhou32/projects/def-vislearn/jzhou32/2_Data/HandPressure/CalibDepth/001512595012/2025-02-18_11-56-12.mp4",
    # ]

    img_type = ".png" 

    output_dir_ls = []
    for input_path in input_path_ls:
        output_dir = input_path.replace('.mp4', '.rgb')
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir)
        
        output_dir_ls.append(output_dir)
        
    
    with mp.Pool(processes=len(input_path_ls)) as pool:
        pool.starmap(mp4_to_png_cv2, zip(input_path_ls, output_dir_ls))

    print("Done")
