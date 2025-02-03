import cv2
import os
import numpy as np
from typing import Dict, Tuple

def click_points_on_images(directory_path: str) -> Dict[str, Dict[str, Tuple[int, int]]]:
    """
    Interactive tool to mark points on images in a directory.
    Left click marks red point, right click marks green point.
    Use left/right arrow keys to navigate images.
    Press 'q' to quit and save points.
    
    Args:
        directory_path (str): Path to directory containing PNG images
        
    Returns:
        Dict: Dictionary with image filenames as keys and point coordinates as values
    """
    # Store points for each image
    points_dict = {}
    current_img_idx = 0
    
    # Get and sort all PNG files
    image_files = sorted([f for f in os.listdir(directory_path) if f.lower().endswith('.png')])
    if not image_files:
        print("No PNG images found in the directory")
        return {}

    def mouse_callback(event, x, y, flags, param):
        nonlocal points_dict, current_image
        if current_img_name not in points_dict:
            points_dict.clear()
            points_dict[current_img_name] = {'object': None, 'hand': None}
            
        if event == cv2.EVENT_LBUTTONDOWN:  # Left click
            points_dict[current_img_name]['object'] = (x, y)
            current_image = original_image.copy()
            draw_points(current_image, points_dict[current_img_name])
            cv2.imshow('Image', current_image)
            
        elif event == cv2.EVENT_RBUTTONDOWN:  # Right click
            points_dict[current_img_name]['hand'] = (x, y)
            current_image = original_image.copy()
            draw_points(current_image, points_dict[current_img_name])
            cv2.imshow('Image', current_image)

    def draw_points(img, points):
        if points['object']:
            cv2.circle(img, points['object'], 5, (0, 0, 255), -1)  # Red for left click
        if points['hand']:
            cv2.circle(img, points['hand'], 5, (0, 255, 0), -1)  # Green for right click

    cv2.namedWindow('Image')
    cv2.setMouseCallback('Image', mouse_callback)

    while True:
        current_img_name = image_files[current_img_idx]
        img_path = os.path.join(directory_path, current_img_name)
        original_image = cv2.imread(img_path)
        current_image = original_image.copy()

        # Draw existing points if any
        if current_img_name in points_dict:
            draw_points(current_image, points_dict[current_img_name])

        cv2.imshow('Image', current_image)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):  # Quit
            break
        elif key in [ord('d'), 83, 0x27]:  # Right arrow or 'd' key
            current_img_idx = min(current_img_idx + 1, len(image_files) - 1)
        elif key in [ord('a'), 81, 0x25]:  # Left arrow or 'a' key
            current_img_idx = max(current_img_idx - 1, 0)

    cv2.destroyAllWindows()
    return points_dict


if __name__ == "__main__":
    directory_path = "/Users/jun/Repository/Research/6-HOFE/code/DataCollection/tmp/bundlesdf/000623301312/2025-01-31_16-55-48.rgb"
    points_dict = click_points_on_images(directory_path)
    print(points_dict)
