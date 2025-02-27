import cv2
import numpy as np
import matplotlib.pyplot as plt


def get_color_ls(n=1, colormap='tab20'):
    
    color_ls = []
    
    # Available colormaps
    cmaps = {
        'tab10': plt.cm.tab10,
        'tab20': plt.cm.tab20,
        'tab20b': plt.cm.tab20b,
        'tab20c': plt.cm.tab20c,
        'jet': plt.cm.jet,
        'viridis': plt.cm.viridis,
        'plasma': plt.cm.plasma,
        'rainbow': plt.cm.rainbow,
        'hsv': plt.cm.hsv,
        'spectral': plt.cm.Spectral

    }
    
    if colormap not in cmaps:
        print(f"Warning: colormap {colormap} not found, using jet")
        colormap = 'tab20'
        
    cmap = cmaps[colormap]
    for i in range(n):
        color = cmap(i / max(1, n-1))[:3]  # Get RGB values, ignore alpha
        color_ls.append(list(color))
    return np.array(color_ls)


def draw_kpt2d(img, kpt2d, color=None, size=5):
    img = img.copy()
    if color is None:
        color = get_color_ls(1, 'tab20')
    for kpt in kpt2d:
        _kpt = (int(kpt[0]), int(kpt[1]))
        cv2.circle(img, _kpt, radius=size, color=color, thickness=-1)
    return img


def colorize_depth(depth_i, depth_min=400, depth_max=1200):
    depth_i = depth_i.copy().astype(np.float32)
    depth_i = (depth_i - depth_min) / (depth_max - depth_min)
    depth_i = np.clip(depth_i, 0, 1)
    depth_i = (depth_i * 255).astype(np.uint8)
    color = np.zeros((depth_i.shape[0], depth_i.shape[1], 3), dtype=np.uint8)
    color[:, :, 0] = depth_i
    color[:, :, 1] = depth_i
    color[:, :, 2] = depth_i
    return color


def cat_img_ls(img_ls, row=1, col=1):
    h, w = img_ls[0].shape[:2]
    cat_img = np.zeros((h * row, w * col, 3), dtype=np.uint8)
    for i in range(row):
        for j in range(col):
            cat_img[i*h:(i+1)*h, j*w:(j+1)*w] = img_ls[i*col+j]
    return cat_img
