import cv2
import os
import numpy as np
import natsort
from typing import Dict, Tuple

def click_points_on_images(directory_path: str) -> Dict[str, Dict[str, list]]:
    """
    Interactive tool to mark points on images in a directory.
    Left click marks red points, right click marks green points.
    Use left/right arrow keys to navigate images.
    Press 'c' to clear points on current image.
    Press 'q' to quit and save points.
    
    Args:
        directory_path (str): Path to directory containing PNG images
        
    Returns:
        Dict: Dictionary with image filenames as keys and lists of point coordinates as values
    """
    # Store points for each image
    points_dict = {}
    current_img_idx = 0
    
    # Lists to store multiple clicks
    left_clicks = []
    right_clicks = []
    
    # Get and sort all PNG files
    image_files = natsort.natsorted([f for f in os.listdir(directory_path) if f.lower().endswith('.png')])
    if not image_files:
        print("No PNG images found in the directory")
        return {}

    def clear_current_points():
        nonlocal left_clicks, right_clicks, current_image
        left_clicks.clear()
        right_clicks.clear()
        current_image = original_image.copy()
        cv2.imshow('Image', current_image)

    def mouse_callback(event, x, y, flags, param):
        nonlocal points_dict, current_image, left_clicks, right_clicks
        if current_img_name not in points_dict:
            points_dict[current_img_name] = {'object': [], 'hand': []}
            
        if event == cv2.EVENT_LBUTTONDOWN:  # Left click
            left_clicks.append((x, y))
            points_dict[current_img_name]['object'] = left_clicks.copy()  # Store copy of the list
            current_image = original_image.copy()
            draw_points(current_image, points_dict[current_img_name], left_clicks, right_clicks)
            cv2.imshow('Image', current_image)
            
        elif event == cv2.EVENT_RBUTTONDOWN:  # Right click
            right_clicks.append((x, y))
            points_dict[current_img_name]['hand'] = right_clicks.copy()  # Store copy of the list
            current_image = original_image.copy()
            draw_points(current_image, points_dict[current_img_name], left_clicks, right_clicks)
            cv2.imshow('Image', current_image)

    def draw_points(img, points, left_pts, right_pts):
        # Draw all left clicks
        for pt in left_pts:
            cv2.circle(img, pt, 5, (0, 0, 255), -1)  # Red for left clicks
        
        # Draw all right clicks
        for pt in right_pts:
            cv2.circle(img, pt, 5, (0, 255, 0), -1)  # Green for right clicks

    cv2.namedWindow('Image')
    cv2.setMouseCallback('Image', mouse_callback)

    while True:
        current_img_name = image_files[current_img_idx]
        img_path = os.path.join(directory_path, current_img_name)
        original_image = cv2.imread(img_path)
        current_image = original_image.copy()

        # Clear lists when changing frames
        left_clicks.clear()
        right_clicks.clear()

        # Populate lists with existing points from points_dict
        if current_img_name in points_dict:
            left_clicks.extend(points_dict[current_img_name]['object'])
            right_clicks.extend(points_dict[current_img_name]['hand'])

        # Draw existing points if any
        if current_img_name in points_dict:
            draw_points(current_image, points_dict[current_img_name], left_clicks, right_clicks)

        cv2.imshow('Image', current_image)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):  # Quit
            break
        elif key == ord('c'):  # Clear points
            clear_current_points()
        elif key in [ord('d'), 83, 0x27]:  # Right arrow or 'd' key
            current_img_idx = min(current_img_idx + 1, len(image_files) - 1)
        elif key in [ord('a'), 81, 0x25]:  # Left arrow or 'a' key
            current_img_idx = max(current_img_idx - 1, 0)

    cv2.destroyAllWindows()
    return points_dict


if __name__ == "__main__":
    directory_path = "/Users/jun/Downloads/ComBase/bundlesdf2/000050215012/color"
    points_dict = click_points_on_images(directory_path)
    print(points_dict)
