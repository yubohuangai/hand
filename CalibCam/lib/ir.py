import cv2
import numpy as np


def viz_ir_img(ir_img):
    ir_img = ir_img.astype(np.float32)
    ir_img = ir_img ** (1/5)
    ir_img = ir_img / ir_img.max() * 255
    ir_img = ir_img.astype(np.uint8)
    return ir_img
    