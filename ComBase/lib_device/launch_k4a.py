import os
import time
import ctypes
import subprocess
import uuid
import psutil  # 用于获取进程信息
from ctypes import wintypes

class CmdWindowController:
    def __init__(self, commands):
        """
        初始化CmdWindowController类。

        :param commands: 要执行的命令列表。
        """
        self.commands = commands
        self.window_titles = []  # 存储每个CMD窗口的唯一标题
        self.processes = []  # 存储每个CMD窗口的进程ID、窗口句柄和标题

        # 为每个命令生成唯一的窗口标题
        for _ in commands:
            self.window_titles.append(f"MyCmdWindow_{uuid.uuid4().hex}")

    def start_cmd_windows(self, delay=2):
        """启动多个CMD窗口并执行不同的命令。"""
        i = 0
        for cmd, title in zip(self.commands, self.window_titles):
            i += 1
            if i == len(self.commands):
                time.sleep(delay)
            # 使用 subprocess.Popen 启动新的CMD窗口并执行命令
            process = subprocess.Popen(
                ["cmd", "/c", f"title {title} && {cmd}"],
                creationflags=subprocess.CREATE_NEW_CONSOLE
            )
            time.sleep(2)  # 等待窗口启动

            # 获取窗口句柄
            target_hwnd = self._find_window_by_title(title)
            if target_hwnd:
                # 记录进程ID、窗口句柄和标题
                self.processes.append((process.pid, target_hwnd, title))

    def move_focus(self, hwnd):
        ctypes.windll.user32.SetForegroundWindow(hwnd)

        while ctypes.windll.user32.GetForegroundWindow() != hwnd:
            user32 = ctypes.windll.user32

            VK_MENU = 0x12  # Alt 键
            user32.keybd_event(VK_MENU, 0, 0, 0)
            user32.keybd_event(VK_MENU, 0, 2, 0)  # KEYEVENTF_KEYUP

            ctypes.windll.user32.ShowWindow(hwnd, 9)
            success = ctypes.windll.user32.SetForegroundWindow(hwnd)
            time.sleep(0.5)

    def send_ctrl_c(self):
        """向所有CMD窗口发送Ctrl+C信号。"""
        success = True
        for pid, hwnd, title in self.processes:
            # 验证进程是否仍在运行
            if not psutil.pid_exists(pid):
                print(f"警告：进程 {pid} 已退出，跳过操作。")
                success = False
                continue

            # 重新验证窗口句柄
            current_hwnd = self._find_window_by_title(title)
            if current_hwnd != hwnd:
                print(f"警告：窗口 '{title}' 的句柄已更改，跳过操作。")
                continue

            # 将焦点设置到CMD窗口
            self.move_focus(hwnd)
            
            # 发送Ctrl+C
            ctypes.windll.user32.keybd_event(0x11, 0, 0, 0)  # Ctrl 键
            ctypes.windll.user32.keybd_event(0x43, 0, 0, 0)  # C 键
            ctypes.windll.user32.keybd_event(0x43, 0, 2, 0)  # 释放 C 键
            ctypes.windll.user32.keybd_event(0x11, 0, 2, 0)  # 释放 Ctrl 键
            time.sleep(1)  # 等待命令处理Ctrl+C
        return success

    def close_powershell_windows(self):
        """关闭所有CMD窗口。"""
        for pid, hwnd, title in self.processes:
            # 验证进程是否仍在运行
            if not psutil.pid_exists(pid):
                print(f"警告：进程 {pid} 已退出，跳过操作。")
                continue

            # 重新验证窗口句柄
            current_hwnd = self._find_window_by_title(title)
            if current_hwnd != hwnd:
                print(f"警告：窗口 '{title}' 的句柄已更改，跳过操作。")
                continue

            # 发送关闭消息
            ctypes.windll.user32.PostMessageW(hwnd, 0x10, 0, 0)  # 0x10 是 WM_CLOSE 消息
            time.sleep(1)  # 等待窗口关闭

    def _find_window_by_title(self, title):
        """根据窗口标题查找窗口句柄。"""
        target_hwnd = [None]  # 使用列表存储窗口句柄

        def enum_windows_callback(hwnd, lParam):
            if ctypes.windll.user32.GetWindowTextLengthW(hwnd) > 0:
                window_title_buffer = ctypes.create_unicode_buffer(1024)
                ctypes.windll.user32.GetWindowTextW(hwnd, window_title_buffer, 1024)
                if title in window_title_buffer.value:
                    target_hwnd[0] = hwnd  # 修改列表中的值
                    return False  # 停止枚举
            return True  # 继续枚举

        # 定义回调函数类型
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, ctypes.POINTER(ctypes.c_int))
        enum_windows_callback = WNDENUMPROC(enum_windows_callback)

        # 枚举所有窗口，找到目标窗口
        ctypes.windll.user32.EnumWindows(enum_windows_callback, 0)
        return target_hwnd[0]

# 示例用法
if __name__ == "__main__":
    # 定义要执行的命令列表和窗口标题列表
    commands = [
        r'C:\JunZhou\code\HandForceCollection\Camera\k4arecord_cmd_sub1.bat',
        r'C:\JunZhou\code\HandForceCollection\Camera\k4arecord_cmd_ms.bat',
    ]
    # 创建CmdWindowController实例
    controller = CmdWindowController(commands)

    # 启动CMD窗口
    controller.start_cmd_windows()

    # 等待一段时间让命令执行
    time.sleep(10)

    # 向所有CMD窗口发送Ctrl+C
    controller.send_ctrl_c()

    time.sleep(5)
    # 关闭所有CMD窗口
    controller.send_ctrl_c()
    # controller.close_powershell_windows()
