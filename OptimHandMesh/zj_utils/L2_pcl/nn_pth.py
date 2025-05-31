import torch
from pytorch3d.ops import knn_points


def nn_search(src, dst, k=1):
    knn_out = knn_points(src, dst, K=k)
    return knn_out.dists, knn_out.idx