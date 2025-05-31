import numpy as np
from scipy.spatial import cKDTree


def nn_search(src, dst, k=1):
    tree = cKDTree(dst)
    distances, indices = tree.query(src, k=k)
    return distances, indices

