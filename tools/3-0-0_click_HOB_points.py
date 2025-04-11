import cv2
import numpy as np

class PointCollector:
    def __init__(self, image_path):
        # 读取图像
        self.image = cv2.imread(image_path)
        self.original_image = self.image.copy()
        
        # 初始化点集字典
        self.points = {
            'hand_points': [],
            'obj_points': [],
            'background_points': []
        }
        
        # 当前模式（'h' for hand, 'o' for object, 'b' for background）
        self.current_mode = None
        
        # 是否处于交互模式
        self.interactive = True
        
        # 设置窗口和回调
        cv2.namedWindow('image')
        cv2.setMouseCallback('image', self.mouse_callback)

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.current_mode and self.interactive:
            # 根据当前模式选择颜色和点集
            if self.current_mode == 'h':
                color = (0, 0, 255)  # 红色
                self.points['hand_points'].append((x, y))
            elif self.current_mode == 'o':
                color = (0, 255, 0)  # 绿色
                self.points['obj_points'].append((x, y))
            elif self.current_mode == 'b':
                color = (255, 0, 0)  # 蓝色
                self.points['background_points'].append((x, y))
            
            # 在图像上画点
            cv2.circle(self.image, (x, y), 3, color, -1)
            cv2.imshow('image', self.image)

    def collect_points(self):
        print("按 'h' 键标注手部点（红色）")
        print("按 'o' 键标注物体点（绿色）")
        print("按 'b' 键标注背景点（蓝色）")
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
            elif key == 13:  # Enter键
                self.interactive = False
                break

        cv2.destroyAllWindows()
        return self.points

# 使用示例
if __name__ == "__main__":
    # 替换为你的图片路径
    image_path = "your_image.jpg"
    collector = PointCollector(image_path)
    points = collector.collect_points()
    print("收集到的点：", points)