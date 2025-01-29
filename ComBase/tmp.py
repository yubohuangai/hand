import numpy as np
import cv2

gray = np.arange(1000).astype(np.uint8)
colored_image = cv2.applyColorMap(gray, cv2.COLORMAP_HOT)[:, 0]
print(colored_image.shape)
