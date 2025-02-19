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


def depth_to_color(depth, min_depth=0, max_depth=1500):
    _depth = depth.astype(np.float32)
    _depth = (_depth - min_depth) / (max_depth - min_depth)
    _depth = (_depth * 255).astype(np.uint8)

    color_img = np.zeros((*depth.shape, 3), dtype=np.uint8)
    color_img[:, :, 0] = _depth
    color_img[:, :, 1] = _depth
    color_img[:, :, 2] = _depth
    return color_img


def draw_kpt2d(img, kpt2d, color=None, size=5):
    if color is None:
        color = get_color_ls(1, 'tab20')[0]
        color = np.array(color) * 255
        color = color.astype(np.uint8).tolist()

    if len(img.shape) == 2:
        _img = depth_to_color(img)
    else:
        _img = img.copy()

    for kpt in kpt2d:
        _kpt = (int(kpt[0]), int(kpt[1]))
        print(color)
        _img = cv2.circle(_img, _kpt, size, color, -1)
    return _img
