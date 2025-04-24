import numpy as np
import torch

def depth_to_pcl(img, intrinsics, min_depth=400, max_depth=2000, bbox=None):
    """
    Convert a depth image to a point cloud.
    """
    # Convert depth image to point cloud
    x, y = np.meshgrid(np.arange(img.shape[1]), np.arange(img.shape[0]))
    z = img.astype(np.float32)

    mask = np.logical_and(z < max_depth, z > min_depth)
    if bbox is not None:
        mask = mask & (x >= bbox[0]) & (x < bbox[1]) & (y >= bbox[2]) & (y < bbox[3])

    x = x[mask]
    y = y[mask]
    z = z[mask]

    x = (x - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (y - intrinsics[1, 2]) * z / intrinsics[1, 1]
    pcl = np.stack([x, y, z], axis=-1)
    return pcl


def nearest_neighbor_pth(src_pcl, dst_pcl):
    # src_pcl: (..., N, 3)
    # dst_pcl: (..., M, 3)
    # return: (..., N, 3)
    @torch.no_grad() # index is not differentiable
    def run_one(src_pcl, dst_pcl):
        _src = src_pcl[:, None]
        _dst = dst_pcl[None]
        diff = _src - _dst
        dist = torch.norm(diff, dim=-1)
        idx = torch.argmin(dist, dim=-1)
        return idx
    
    if src_pcl.ndim == 2:
        return run_one(src_pcl, dst_pcl)
    else:
        return torch.vmap(run_one)(src_pcl, dst_pcl)
    

def nearest_neighbor_pth(src_pcl, dst_pcl):
    # src_pcl: (..., N, 3)
    # dst_pcl: (..., M, 3)
    # return: (..., N, 3)
    @torch.no_grad() # index is not differentiable
    def run_one(src_pcl, dst_pcl):
        _src = src_pcl[:, None]
        _dst = dst_pcl[None]
        diff = _src - _dst
        dist = torch.norm(diff, dim=-1)
        idx = torch.argmin(dist, dim=-1)
        return idx
    
    if src_pcl.ndim == 2:
        return run_one(src_pcl, dst_pcl)
    else:
        idx_ls = []
        for i in range(src_pcl.shape[0]):
            idx = run_one(src_pcl[i], dst_pcl[i])
            idx_ls.append(idx)
        return torch.stack(idx_ls, dim=0)


def nearest_neighbor_np(src_pcl, dst_pcl):
    # src_pcl: (..., N, 3)
    # dst_pcl: (..., M, 3)
    # return: (..., N, )
    def run_one(src_pcl, dst_pcl):
        _src = src_pcl[:, None]
        _dst = dst_pcl[None]
        diff = _src - _dst
        dist = np.linalg.norm(diff, axis=-1)
        idx = np.argmin(dist, axis=-1)
        return idx
    
    if src_pcl.ndim == 2:
        return run_one(src_pcl, dst_pcl)
    else:
        return np.vectorize(run_one, signature='(n,3),(m,3)->(n)')(src_pcl, dst_pcl)





if __name__ == "__main__":
    import cv2
    from camera_info import AZURE_KINECT
    import open3d as o3d


    img = cv2.imread("sync_000000_.png", -1)
    cam_K = AZURE_KINECT["000050215012"]["1080P"]["INTRINSIC"]
    pcl = depth_to_pcl(img, cam_K, min_depth=400, max_depth=1500)


    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcl)

    # create frame
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100, origin=[0, 0, 0])
    o3d.visualization.draw_geometries([pcd, frame])


