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
    if color is None:
        color = get_color_ls(1, 'tab20')
    for kpt in kpt2d:
        _kpt = (int(kpt[0]), int(kpt[1]))
        cv2.circle(img, _kpt, size, color, -1)
    return img
