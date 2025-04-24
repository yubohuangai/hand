import cv2
import numpy as np

def draw_points_on_image(image_path: str, 
                        save_path: str, 
                        points: np.ndarray,  # Shape: (N, 2)
                        colors: np.ndarray,  # Shape: (N, 3) in BGR format
                        point_size: int) -> None:
    """
    Draw colored circles on an image at specified points and save the result.
    
    Args:
        image_path (str): Path to the input image
        save_path (str): Path where the output image will be saved
        points (np.ndarray): Array of points with shape (N, 2), each row contains [x, y] coordinates
        colors (np.ndarray): Array of colors with shape (N, 3), each row contains [B, G, R] values
        point_size (int): Radius of the circles to be drawn
    """
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    # Ensure points and colors are numpy arrays with correct shapes
    points = np.array(points, dtype=np.int32)
    colors = np.array(colors, dtype=np.uint8)
    
    if points.shape[0] != colors.shape[0]:
        raise ValueError("Number of points and colors must match")
    
    # Draw circles for each point
    for point, color in zip(points, colors):
        x, y = point
        cv2.circle(image, (x, y), point_size, color.tolist(), -1)  # -1 means filled circle
    
    # Save the result
    cv2.imwrite(save_path, image)

# Example usage
if __name__ == "__main__":
    # Example data
    image_path = "example.jpg"
    save_path = "output.jpg"
    points = np.array([[100, 100], [200, 200], [300, 300]])  # Example points
    colors = np.array([[255, 0, 0],   # Blue
                       [0, 255, 0],    # Green
                       [0, 0, 255]])   # Red
    point_size = 5
    
    draw_points_on_image(image_path, save_path, points, colors, point_size) 