import os
import numpy as np
import open3d as o3d
import fpsample
from scipy.spatial.transform import Rotation as R
from lib.viz_pcl import visualize_obj_file, visualize_mesh, visulize_o3d_obj
from lib.icp import icp


def load_XElement_mesh(mesh_path):
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    vertices = np.asarray(mesh.vertices) * 1000
    faces = np.asarray(mesh.triangles)
    return vertices, faces

def load_Shinning_mesh(mesh_path):
    mesh = o3d.io.read_triangle_mesh(mesh_path, enable_post_processing=True)
    return mesh


def align_shin_mesh_to_xelement_mesh(shinning_mesh_o3d, xelement_mesh_o3d, init_pose=np.eye(4)):
    shinning_mesh_o3d.transform(init_pose)
    if show_init:
        o3d.visualization.draw_geometries([shinning_mesh_o3d, xelement_mesh_o3d])

    init_shinning_vert = np.asarray(shinning_mesh_o3d.vertices)
    xelement_vert = np.asarray(xelement_mesh_o3d.vertices)
    
    init_shinning_vert_ds_idx = fpsample.bucket_fps_kdline_sampling(init_shinning_vert, 2048, h=3)
    init_shinning_vert_ds = init_shinning_vert[init_shinning_vert_ds_idx]
    xelement_vert_ds_idx = fpsample.bucket_fps_kdline_sampling(xelement_vert, 2048, h=3)
    xelement_vert_ds = xelement_vert[xelement_vert_ds_idx]
    Rt = icp(init_shinning_vert_ds, xelement_vert_ds)

    aligned_shinning_mesh_o3d = shinning_mesh_o3d
    aligned_shinning_mesh_o3d.transform(Rt)

    if show_result:
        o3d.visualization.draw_geometries([aligned_shinning_mesh_o3d, xelement_mesh_o3d])

    return aligned_shinning_mesh_o3d


if __name__ == "__main__":
    xelement_mesh_path = "/Users/jun/Repository/Research/6-HOFE/ObjectScanning/XElement_3D_Scanner/tide_align.obj"
    shinning_mesh_path = "/Users/jun/Repository/Research/6-HOFE/textured_mesh/tide/final.obj"
    save_name = "tide"
    init_rvec = np.array([0, -1, 0.4]) * np.pi / 2
    show_init = 0
    show_result = 0


    seed = 1
    np.random.seed(seed)

    xelement_mesh = load_XElement_mesh(xelement_mesh_path)
    xelement_mesh_o3d = visualize_mesh(xelement_mesh, is_show=False)
    shinning_mesh_o3d = load_Shinning_mesh(shinning_mesh_path)


    init_r = R.from_rotvec(init_rvec).as_matrix()
    init_t = np.array([0, 0, 0])
    init_pose = np.eye(4)
    init_pose[:3, :3] = init_r
    init_pose[:3, 3] = init_t

    aligned_shinning_mesh_o3d = align_shin_mesh_to_xelement_mesh(shinning_mesh_o3d, xelement_mesh_o3d, init_pose)

    save_dir = "/Users/jun/Repository/Research/6-HOFE/aligned_mesh"
    save_path_shinning = os.path.join(save_dir, "textured", save_name + '.obj')
    os.makedirs(os.path.dirname(save_path_shinning), exist_ok=True)
    o3d.io.write_triangle_mesh(save_path_shinning, aligned_shinning_mesh_o3d)

    save_path_xelement = os.path.join(save_dir, "non-textured", save_name + '.obj')
    os.makedirs(os.path.dirname(save_path_xelement), exist_ok=True)
    o3d.io.write_triangle_mesh(save_path_xelement, xelement_mesh_o3d)
