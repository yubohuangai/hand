from fpsample import bucket_fps_kdline_sampling


def fps_downsample(pcd_np, num_points, h=5):
    """
    Downsample a point cloud using FPS
    """
    pcd_down_idx = bucket_fps_kdline_sampling(pcd_np, num_points, h=5)
    pcd_down_np = pcd_np[pcd_down_idx]
    return pcd_down_np.copy()