import numpy as np
import torch


def fisheye_project_points(points_3d, camera_matrix, dist_coeffs):
    """
    Projects 3D points to 2D using a fisheye distortion model.

    Args:
        points_3d (torch.Tensor): 3D points in camera coordinates (N, 3).
        camera_matrix (torch.Tensor): Camera matrix (3, 3).
        dist_coeffs (torch.Tensor): Distortion coefficients (k1, k2, k3, k4).

    Returns:
        torch.Tensor: 2D projected points (N, 2).
    """
    # Extract camera parameters
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    # Normalize 3D points
    x = points_3d[:, 0] / points_3d[:, 2]
    y = points_3d[:, 1] / points_3d[:, 2]

    # Calculate radial distance
    r = torch.sqrt(x**2 + y**2)

    # Calculate theta (angle)
    theta = torch.atan(r)

    # Calculate distorted radius
    theta2 = theta**2
    theta4 = theta2**2
    theta6 = theta4 * theta2
    theta8 = theta4**2

    r_d = theta * (1 + dist_coeffs[0] * theta2 + dist_coeffs[1] * theta4 +
                   dist_coeffs[2] * theta6 + dist_coeffs[3] * theta8)

    # Calculate distorted coordinates
    x_d = (r_d / r) * x
    y_d = (r_d / r) * y

    # Project to image plane
    u = fx * x_d + cx
    v = fy * y_d + cy

    # Stack coordinates
    points_2d = torch.stack((u, v), dim=1)

    return points_2d

    
def canonical_to_fisheye_space(points_3d, dist_coeffs):
    """
    Projects 3D points to 2D using a fisheye distortion model.

    Args:
        points_3d (torch.Tensor): 3D points in camera coordinates (N, 3).
        dist_coeffs (torch.Tensor): Distortion coefficients (k1, k2, k3, k4).

    Returns:
        torch.Tensor: 2D projected points (N, 2).
    """
    # Normalize 3D points
    x = points_3d[:, 0] / points_3d[:, 2]
    y = points_3d[:, 1] / points_3d[:, 2]

    # Calculate radial distance
    r = torch.sqrt(x**2 + y**2)

    # Calculate theta (angle)
    theta = torch.atan(r)

    # Calculate distorted radius
    theta2 = theta**2
    theta4 = theta2**2
    theta6 = theta4 * theta2
    theta8 = theta4**2

    r_d = theta * (1 + dist_coeffs[0] * theta2 + dist_coeffs[1] * theta4 +
                   dist_coeffs[2] * theta6 + dist_coeffs[3] * theta8)

    # Calculate distorted coordinates
    x_d = (r_d / r) * x
    y_d = (r_d / r) * y

    fisheye_pts3d = torch.stack((x_d, y_d, torch.ones_like(x_d)), dim=-1)

    return fisheye_pts3d
    

def canonical_to_fisheye_space_np(points_3d, dist_coeffs):
    x = points_3d[:, 0] / points_3d[:, 2]
    y = points_3d[:, 1] / points_3d[:, 2]
    z = points_3d[:, 2]

    r = np.sqrt(x**2 + y**2)
    theta = np.arctan(r)

    theta2 = theta**2
    theta4 = theta2**2
    theta6 = theta4 * theta2
    theta8 = theta4**2

    r_d = theta * (1 + dist_coeffs[0] * theta2 + dist_coeffs[1] * theta4 +
                   dist_coeffs[2] * theta6 + dist_coeffs[3] * theta8)
    
    x_d = (r_d / r) * x
    y_d = (r_d / r) * y


    dummy_z = (z - z.mean()) / 1000 + 1
    fisheye_pts3d = np.stack((x_d, y_d, dummy_z), axis=-1)

    return fisheye_pts3d
    
