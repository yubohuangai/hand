import cv2
import os
import glob
import ctypes
import natsort

def get_screen_resolution():
    # Use ctypes to get screen resolution
    user32 = ctypes.windll.user32
    screen_width = user32.GetSystemMetrics(0)  # Get screen width
    screen_height = user32.GetSystemMetrics(1)  # Get screen height
    return screen_width, screen_height

def resize_image_to_fit_screen(image, screen_width, screen_height):
    # Get image dimensions
    img_height, img_width = image.shape[:2]
    
    # Calculate scaling ratio
    scale_width = screen_width / img_width
    scale_height = screen_height / img_height
    scale = min(scale_width, scale_height)
    
    # Scale image proportionally
    if scale < 1:  # Only scale if image is larger than screen
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        return cv2.resize(image, (new_width, new_height))
    else:
        return image

def preview_images(image_folder, window_name='Image Preview'):
    # Get all image files in the folder
    image_files = natsort.natsorted(glob.glob(os.path.join(image_folder, '*.[pjP][npP][gG]*')))
    
    if not image_files:
        print("No image files found.")
        return False
    
    # Get screen resolution
    screen_width, screen_height = get_screen_resolution()
    
    current_index = 0
    
    def on_mouse(event, x, y, flags, param):
        nonlocal current_index
        nonlocal image_files
        image_files = natsort.natsorted(glob.glob(os.path.join(image_folder, '*.[pjP][npP][gG]*')))

        if event == cv2.EVENT_MOUSEWHEEL:
            if flags > 0:  # Scroll up, previous image
                current_index = (current_index - 1) % len(image_files)
            else:  # Scroll down, next image
                current_index = (current_index + 1) % len(image_files)
            
            # Read and display new image
            img = cv2.imread(image_files[current_index])
            img = resize_image_to_fit_screen(img, screen_width, screen_height)
            cv2.imshow(window_name, img)
            cv2.moveWindow(window_name, 0, 0)  # Move window to (0, 0)
    
    # Read and display first image
    img = cv2.imread(image_files[current_index])
    img = resize_image_to_fit_screen(img, screen_width, screen_height)
    cv2.imshow(window_name, img)
    cv2.moveWindow(window_name, 0, 0)  # Move window to (0, 0)
    
    # Set mouse callback function
    cv2.setMouseCallback(window_name, on_mouse)
    
    try:
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q') or key == 27:  # Press Q or close to exit
                break
    except cv2.error:
        pass
    
    cv2.destroyWindow(window_name)
    return True


if __name__ == '__main__':
    image_folder = r'C:\JunZhou\code\HandForceCollection\ComBase\data_master\12132sdf\preview'
    preview_images(image_folder)