import cv2
import numpy as np
import pprint
import os
import natsort
import glob
from collections import OrderedDict
import json


class PointCollector:
    def __init__(self, image_path, idx, prev_frame_dt):
        # 读取图像
        self.image = cv2.imread(image_path)
        self.original_image = self.image.copy()
        cv2.putText(self.image, f"idx: {idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        self.idx = idx
        
        # 初始化点集字典
        if prev_frame_dt is None:
            self.points = {
                'hand_points': [],
                'obj_points': [],
                'background_points': []
            }
        else:
            self.points = prev_frame_dt

        self.redraw_image()
        
        # 当前模式（'h' for hand, 'o' for object, 'b' for background）
        self.current_mode = None
        
        # 是否处于交互模式
        self.interactive = True
        
        # 设置窗口和回调
        cv2.namedWindow('image')
        cv2.setMouseCallback('image', self.mouse_callback)
        self.history = []

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.current_mode and self.interactive:
            # 根据当前模式选择颜色和点集
            if self.current_mode == 'h':
                color = (0, 0, 255)  # 红色
                self.points['hand_points'].append((x, y))
                self.history.append('hand_points')
            elif self.current_mode == 'o':
                color = (0, 255, 0)  # 绿色
                self.points['obj_points'].append((x, y))
                self.history.append('obj_points')
            elif self.current_mode == 'b':
                color = (255, 0, 0)  # 蓝色
                self.points['background_points'].append((x, y))
                self.history.append('background_points')
            
            # 在图像上画点
            cv2.circle(self.image, (x, y), 6, color, -1)
            cv2.imshow('image', self.image)

    def delete_last_point(self):
        if self.history:
            # 获取最后一个点的类型
            last_point_type = self.history.pop()
            if self.points[last_point_type]:
                # 删除最后一个点
                self.points[last_point_type].pop()
                # 重新绘制图像
                self.redraw_image()
                print(f"删除了最后一个{last_point_type}点")
            
    def redraw_image(self):
        # 重新绘制所有点
        self.image = self.original_image.copy()
        # 绘制手部点（红色）
        for point in self.points['hand_points']:
            cv2.circle(self.image, point, 6, (0, 0, 255), -1)
        # 绘制物体点（绿色）
        for point in self.points['obj_points']:
            cv2.circle(self.image, point, 6, (0, 255, 0), -1)
        # 绘制背景点（蓝色）
        for point in self.points['background_points']:
            cv2.circle(self.image, point, 6, (255, 0, 0), -1)
        cv2.imshow('image', self.image)

    def collect_points(self):
        print("按 'h' 键标注手部点（红色）")
        print("按 'o' 键标注物体点（绿色）")
        print("按 'b' 键标注背景点（蓝色）")
        print("按 'd' 键删除上一个点")
        print("按 'Enter' 键结束标注")

        while self.interactive:
            cv2.imshow('image', self.image)
            key = cv2.waitKey(1) & 0xFF
            
            # 根据按键设置当前模式
            if key == ord('h'):
                self.current_mode = 'h'
                print("当前模式：手部点（红色）")
            elif key == ord('o'):
                self.current_mode = 'o'
                print("当前模式：物体点（绿色）")
            elif key == ord('b'):
                self.current_mode = 'b'
                print("当前模式：背景点（蓝色）")
            elif key == ord('d'):
                self.delete_last_point()
            elif key == 13:  # Enter键
                self.interactive = False
                break

        cv2.destroyAllWindows()
        return self.points

# 使用示例
if __name__ == "__main__":
    # 替换为你的图片路径
    is_overwrite = False

    main_dir = "/Users/jun/Downloads/tmp_1st_frames/1-0_split"
    # split_name = "split_0_cylinder_1"
    # split_name = "split_1_cylinder_3"
    # split_name = "split_2_cylinder_4"
    # split_name = "split_3_mustard"
    # split_name = "split_4_tenderflake"
    # split_name = "split_5_shampool"
    # split_name = "split_7_juice"
    # split_name = "split_8_tablesalt"
    # split_name = "split_9_cheezit"
    # split_name = "split_10_hungryjack"
    # split_name = "split_11_drill"
    split_name = "split_12_tide"


    split_dirs = os.path.join(main_dir, split_name)
    camera_dirs = natsort.natsorted(glob.glob(os.path.join(split_dirs, "*")))
    
    if os.path.exists(f'tmp_{split_name}.json'):
        prev_dt = json.load(open(f'tmp_{split_name}.json', 'r'))

    split_dt = OrderedDict()
    for camera_dir in camera_dirs:
        camera_name = os.path.basename(camera_dir)
        camera_dt = OrderedDict()
        img_ls = natsort.natsorted(glob.glob(os.path.join(camera_dir, "rgb", "*.jpg"))) 
        start_idx = int(os.path.basename(img_ls[0]).split(".")[0])
        for i, img_path in enumerate(img_ls):
            frame_id = int(os.path.basename(img_path).split(".")[0])
            idx = frame_id - start_idx

            if os.path.exists(f'tmp_{split_name}.json'):
                if camera_name in prev_dt:
                    if str(idx) in prev_dt[camera_name]:
                        prev_frame_dt = prev_dt[camera_name][str(idx)]
                    else:
                        prev_frame_dt = None
                else:
                    prev_frame_dt = None
            else:
                prev_frame_dt = None

            collector = PointCollector(img_path, idx, prev_frame_dt)
            out_dt = collector.collect_points()

            if len(out_dt["hand_points"]) > 0 or len(out_dt["obj_points"]) > 0 or len(out_dt["background_points"]) > 0:
                camera_dt[idx] = out_dt

        if len(camera_dt) > 0:
            split_dt[camera_name] = camera_dt

    if is_overwrite:
        # 将 split_dt 保存为 JSON 文件
        with open(f'tmp_{split_name}.json', 'w') as f:
            json.dump(split_dt, f, indent=4)

    else:
        if os.path.exists(f'tmp_{split_name}.json'):
            prev_dt = json.load(open(f'tmp_{split_name}.json', 'r'))
            for camera_name, camera_dt in prev_dt.items():
                for idx, points in camera_dt.items():
                    if camera_name not in split_dt:
                        split_dt[camera_name] = OrderedDict()
                    if int(idx) not in split_dt[camera_name]:
                        split_dt[camera_name][int(idx)] = points
        
        with open(f'tmp_{split_name}.json', 'w') as f:
            json.dump(split_dt, f, indent=4)

    print(f"数据已保存到 tmp_{split_name}.json")