import av
import cv2
import numpy as np
from tqdm import tqdm

def create_timer_video(fps=30, duration=5, resolution=(640, 480), output_path='timer_output.avi', 
                      initial_font_scale=1.0, font_thickness=2):
    """
    Generate a video showing a millisecond timer using OpenCV.
    
    Args:
        fps (int): Frames per second (default: 30)
        duration (int): Duration of video in seconds (default: 5)
        resolution (tuple): Video resolution as (width, height) (default: 640x480)
        output_path (str): Path to save the output video (default: 'timer_output.avi')
        initial_font_scale (float): Initial scale for the font size (default: 1.0)
        font_thickness (int): Thickness of the font strokes (default: 2)
    """
    # Calculate total frames
    total_frames = fps * duration
    
    # Create output video file
    container = av.open(output_path, mode='w')
    stream = container.add_stream('mpeg4', rate=fps)
    stream.width = resolution[0]
    stream.height = resolution[1]
    stream.pix_fmt = 'yuv420p'
    
    # Create progress bar
    pbar = tqdm(total=total_frames, desc="Generating video", unit="frames")
    
    # Generate frames
    for frame_num in range(total_frames):
        # Calculate current time in milliseconds
        current_ms = int((frame_num / fps) * 1000)
        minutes = current_ms // 60000
        seconds = (current_ms % 60000) // 1000
        ms = current_ms % 1000
        
        # Create a blank frame
        frame = np.zeros((resolution[1], resolution[0], 3), dtype=np.uint8)
        
        # Format time strings
        time_str = f"{minutes:02d}:{seconds:02d}"
        ms_str = f"{ms:03d}"
        
        # Start with the provided font scale
        font_scale = initial_font_scale
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Adjust font scale to fill the frame
        while True:
            # Get text sizes for both lines
            (time_width, time_height), _ = cv2.getTextSize(time_str, font, font_scale, font_thickness)
            (ms_width, ms_height), _ = cv2.getTextSize(ms_str, font, font_scale, font_thickness)
            
            # Total height including spacing
            total_height = time_height + ms_height + time_height  # extra time_height for spacing
            max_width = max(time_width, ms_width)
            
            # Check if text fits within frame
            if max_width < resolution[0] * 0.8 and total_height < resolution[1] * 0.8:
                font_scale *= 1.1
            elif max_width > resolution[0] * 0.9 or total_height > resolution[1] * 0.9:
                font_scale *= 0.9
                break
            else:
                break
        
        # Get final text sizes
        (time_width, time_height), _ = cv2.getTextSize(time_str, font, font_scale, font_thickness)
        (ms_width, ms_height), _ = cv2.getTextSize(ms_str, font, font_scale, font_thickness)
        
        # Calculate vertical spacing
        total_height = time_height + ms_height + time_height // 2  # reduced spacing
        start_y = (resolution[1] - total_height) // 2
        
        # Draw minutes:seconds
        x = (resolution[0] - time_width) // 2
        y = start_y + time_height
        cv2.putText(frame, time_str, (x, y), font, font_scale, (255, 255, 255), font_thickness)
        
        # Draw milliseconds
        x = (resolution[0] - ms_width) // 2
        y += time_height + time_height // 2  # reduced spacing
        cv2.putText(frame, ms_str, (x, y), font, font_scale, (255, 255, 255), font_thickness)
        
        # Convert numpy array to PIL Image
        frame = av.VideoFrame.from_ndarray(frame, format='bgr24')
        packet = stream.encode(frame)
        container.mux(packet)
        
        # Update progress bar
        pbar.update(1)
    
    # Flush remaining packets
    packet = stream.encode(None)
    container.mux(packet)
    container.close()
    
    # Close progress bar
    pbar.close()

if __name__ == "__main__":
    create_timer_video(
        fps=60, 
        duration=600, 
        resolution=(2560, 1600),
        initial_font_scale=16.0,
        font_thickness=32
    )
