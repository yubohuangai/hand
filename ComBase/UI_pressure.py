import os
import cv2
import time
import numpy as np
import pickle
from PySide6.QtWidgets import QApplication, QMainWindow
from PySide6.QtCore import QTimer

from lib_master.pressure_sensor import Ui_MainWindow


color_ls = []
color_0 = np.array([220, 220, 220])
color_1 = np.array([0, 0, 0])
color_2 = np.array([255, 0, 0])
mid_point = 200
for i in range(1000):
    if i < mid_point:
        color_i = color_0 + (color_1 - color_0) * i / mid_point
    else:
        color_i = color_1 + (color_2 - color_1) * (i - mid_point) / (1000 - mid_point)
    color_i = color_i.astype(np.uint8)
    color_ls.append(color_i)


class PressureSensor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.setWindowTitle("Pressure Sensor")
        self.setStyleSheet("QMainWindow  {background-color: #D3D3D3; }")

        self.id_edit_ls = [getattr(self.ui, f"IdText_{i}") for i in range(0, 32)]
        self.value_edit_ls = [getattr(self.ui, f"ValueText_{i}") for i in range(0, 32)]
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_pressure)
        self.timer.start(1000)
        self.update_pressure()

    def update_pressure(self):
        self.pressure = self.get_pressure()
        for i in range(32):
            idx = self.id_edit_ls[i].text()
            try:
               id_edit_i = int(idx)
            except:
                id_edit_i = 0
            pressure_i = self.pressure[id_edit_i]

            color_ind = max(0, min(999, pressure_i))
            color_i = color_ls[color_ind]
            text_i = str(pressure_i)
            
            value_edit_i = self.value_edit_ls[i]
            value_edit_i.setStyleSheet(f"color: rgb({color_i[0]}, {color_i[1]}, {color_i[2]});")
            value_edit_i.setText(text_i)

    def get_pressure(self):
        self.pressure = np.random.randint(0, 2000, 32)
        return self.pressure
    
    
if __name__ == "__main__":
    app = QApplication([])
    window = PressureSensor()
    window.show()
    app.exec_()
