import open3d as o3d
import numpy as np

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