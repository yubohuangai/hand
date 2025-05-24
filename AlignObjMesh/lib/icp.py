import numpy as np

def icp(src, dst, weights=None, max_iterations=100, tolerance=1e-6):
    assert src.shape == dst.shape
    assert src.shape[1] == 3  # Ensure 3D points

    src = np.copy(src)
    dst = np.copy(dst)
    N = src.shape[0]

    if weights is None:
        weights = np.ones(N)
    weights = weights / np.sum(weights)  # normalize

    R_total = np.eye(3)
    t_total = np.zeros((3,))

    prev_error = float("inf")

    for i in range(max_iterations):
        # Find closest points (brute force)
        dists = np.linalg.norm(src[:, None, :] - dst[None, :, :], axis=2)
        indices = np.argmin(dists, axis=1)
        matched_dst = dst[indices]

        # Compute weighted centroids
        centroid_src = np.average(src, axis=0, weights=weights)
        centroid_dst = np.average(matched_dst, axis=0, weights=weights)

        # Center the point clouds
        src_centered = src - centroid_src
        dst_centered = matched_dst - centroid_dst

        # Compute weighted covariance matrix
        H = (weights[:, None] * src_centered).T @ dst_centered

        # SVD
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        # Reflection fix
        if np.linalg.det(R) < 0:
            Vt[2, :] *= -1
            R = Vt.T @ U.T

        t = centroid_dst - R @ centroid_src

        # Update total transformation
        R_total = R @ R_total
        t_total = R @ t_total + t

        # Transform a copy of src for convergence check
        src_transformed = (R @ src.T).T + t
        error = np.sum(weights * np.linalg.norm(src_transformed - matched_dst, axis=1))

        if np.abs(prev_error - error) < tolerance:
            break
        prev_error = error

        # Update only the copy for next iteration
        src = src_transformed

    # Assemble transformation matrix
    T = np.eye(4)
    T[:3, :3] = R_total
    T[:3, 3] = t_total

    return T
