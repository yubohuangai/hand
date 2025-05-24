import open3d as o3d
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


def visualize_3d_data(
    pcls=None, pcls_color=None,  # 点云及其颜色
    frames=None, frames_color=None,  # 坐标系及其颜色 (list of 4x4 matrices)
    lines=None, lines_color=None,  # 线段及其颜色
    boxes=None, boxes_color=None  # 边界框及其颜色
):
    # 创建一个空的Open3D可视化窗口
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    # 添加点云
    if pcls is not None:
        for idx, pcl in enumerate(pcls):
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pcl)
            # 设置点云颜色
            if pcls_color is not None and idx < len(pcls_color):
                pcd.paint_uniform_color(pcls_color[idx])
            else:
                pcd.paint_uniform_color([0.5, 0.5, 0.5])  # 默认灰色
            vis.add_geometry(pcd)

    # 添加坐标系
    if frames is not None:
        for idx, frame in enumerate(frames):
            frame_mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100)
            frame_mesh.transform(frame)
            # 设置坐标系颜色
            if frames_color is not None and idx < len(frames_color):
                frame_mesh.paint_uniform_color(frames_color[idx])
            else:
                frame_mesh.paint_uniform_color([1, 0, 0])  # 默认红色
            vis.add_geometry(frame_mesh)

    # 添加线段
    if lines is not None:
        for idx, line in enumerate(lines):
            start, end = line
            line_set = o3d.geometry.LineSet()
            points = np.array([start, end])
            lines_indices = np.array([[0, 1]])
            line_set.points = o3d.utility.Vector3dVector(points)
            line_set.lines = o3d.utility.Vector2iVector(lines_indices)
            # 设置线段颜色
            if lines_color is not None and idx < len(lines_color):
                line_set.paint_uniform_color(lines_color[idx])
            else:
                line_set.paint_uniform_color([0, 0, 1])  # 默认蓝色
            vis.add_geometry(line_set)

    # 添加边界框
    if boxes is not None:
        for idx, box in enumerate(boxes):
            min_bound, max_bound = box
            bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
            # 设置边界框颜色
            if boxes_color is not None and idx < len(boxes_color):
                bbox.color = boxes_color[idx]
            else:
                bbox.color = [0, 1, 0]  # 默认绿色
            vis.add_geometry(bbox)

    # 运行可视化
    vis.run()
    vis.destroy_window()


def visualize_mesh(meshes, color=None, is_show=True):
    """
    Visualizes a 3D mesh using Open3D.
    
    Parameters:
    - vertices: A numpy array of shape (n, 3) where n is the number of vertices.
    - faces: A numpy array of shape (m, 3) where m is the number of triangular faces.
    """
    # Create a new mesh
    vertices, faces = meshes
    mesh = o3d.geometry.TriangleMesh()
    
    # Set vertices and faces
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    
    if color is not None:
        mesh.paint_uniform_color(color)

    # Optionally compute vertex normals
    mesh.compute_vertex_normals()

    
    # Visualize the mesh
    if is_show:
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100)
        frame.transform(np.eye(4))
        o3d.visualization.draw_geometries([mesh, frame])
    else:
        return mesh
    
def visualize_pcl(pcl, color=None, is_show=True):
    # pcl: (n, 3)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcl)
    if color is not None:
        pcd.paint_uniform_color(color)

    if is_show:
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100)
        frame.transform(np.eye(4))
        o3d.visualization.draw_geometries([pcd, frame])
    else:
        return pcd
    
def visualize_line(line, color=None, is_show=True):
    # line: (2, 3)
    line_set = o3d.geometry.LineSet()
    line_indices = np.array([[0, 1]])
    line_set.points = o3d.utility.Vector3dVector(line)
    line_set.lines = o3d.utility.Vector2iVector(line_indices)
    if color is not None:
        line_set.paint_uniform_color(color)

    if is_show:
        o3d.visualization.draw_geometries([line_set])
    else:
        return line_set
    
def visualize_bbox(bbox, color=None, is_show=True):
    # bbox: (2, 3)
    min_bound, max_bound = bbox
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
    if color is not None:
        bbox.color = color

    if is_show:
        o3d.visualization.draw_geometries([bbox])
    else:
        return bbox
    
def visualize_frame(frame, color=None, is_show=True):
    # frame: (4, 4)
    frame_mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100)
    frame_mesh.transform(frame)
    if color is not None:
        frame_mesh.paint_uniform_color(color)

    if is_show:
        o3d.visualization.draw_geometries([frame_mesh])
    else:
        return frame_mesh
    

def visualize_obj_file(obj_path, is_show=True):
    mesh = o3d.io.read_triangle_mesh(obj_path, enable_post_processing=True)
    if is_show:
        o3d.visualization.draw_geometries([mesh])
    else:
        return mesh

def visulize_o3d(
    pcls=None, pcls_color=None,
    frames=None, frames_color=None,
    lines=None, lines_color=None,
    meshes=None, meshes_color=None,
    boxes=None, boxes_color=None,
):
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    o3d_ls = []

    def o3d_fn(fn, np_data, color=None, is_show=False):
        if type(np_data) == list:
            for idx, pcl in enumerate(np_data):
                if color is not None:
                    color_i = color[idx]
                else:
                    color_i = None
                o3d_i = fn(pcl, color_i, is_show)
                o3d_ls.append(o3d_i)
        elif np_data is not None:
            if color is not None:
                color_i = color
            else:
                color_i = None
            o3d_i = fn(np_data, color_i, is_show)
            o3d_ls.append(o3d_i)

    
    o3d_fn(visualize_pcl, pcls, pcls_color)
    o3d_fn(visualize_frame, frames, frames_color)
    o3d_fn(visualize_line, lines, lines_color)
    o3d_fn(visualize_bbox, boxes, boxes_color)
    o3d_fn(visualize_mesh, meshes, meshes_color)

    o3d.visualization.draw_geometries(o3d_ls)


def visulize_o3d_obj(*o3d_objs):
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    for o3d_obj in o3d_objs:
        vis.add_geometry(o3d_obj)
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    # 示例数据
    pcls = [np.random.rand(100, 3)]  # 随机生成100个点的点云
    pcls_color = [[1, 0, 0]]  # 点云颜色为红色

    # 4x4 transformation matrix for coordinate frame
    frames = [np.eye(4)]  # Identity matrix for origin frame
    frames_color = [[0, 1, 0]]  # 坐标系颜色为绿色

    lines = [(np.array([0, 0, 0]), np.array([1, 1, 1]))]  # 线段
    lines_color = [[0, 0, 1]]  # 线段颜色为蓝色

    boxes = [(np.array([0, 0, 0]), np.array([1, 1, 1]))]  # 边界框
    boxes_color = [[1, 0, 1]]  # 边界框颜色为紫色

    # 调用函数进行可视化
    visualize_3d_data(
        pcls=pcls, pcls_color=pcls_color,
        frames=frames, frames_color=frames_color,
        lines=lines, lines_color=lines_color,
        boxes=boxes, boxes_color=boxes_color
    )