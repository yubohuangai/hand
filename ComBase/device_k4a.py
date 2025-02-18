import sys
import os
import time
import redis
import multiprocessing
import traceback
import psutil
import threading
import argparse
import pickle
import glob
import numpy as np
import cv2
import natsort
import shutil
import pyk4a
from pyk4a import Config, PyK4A
from pyk4a.transformation import depth_image_to_color_camera

from lib_device.HyperParameter import REDIS_IP, REDIS_PORT
from lib_device.redis_helper import RedisHelper
from lib_device.launch_k4a import CmdWindowController
from lib_device.device_k4a import device_dict
from lib_device.compress_k4a import compress_rgb, compress_depth_origin, compress_depth_aligned, compress_ir
from lib_device.check_file import get_folder_size

parser = argparse.ArgumentParser()
parser.add_argument('--device_id', type=int, default=0)
parser.add_argument('--root_dir', type=str, default=r'../../data/device_k4a')
parser.add_argument('--redis_ip', type=str, default=REDIS_IP)
parser.add_argument('--redis_port', type=int, default=REDIS_PORT)
parser.add_argument('--redis_password', type=str, default='jzhou32')
parser.add_argument('--master_delay', type=int, default=2)
parser.add_argument('--is_delete_src', action='store_false', default=True)
args = parser.parse_args()
args.root_dir = args.root_dir + f'_{args.device_id}'


def get_current_time():
    return time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime(time.time()))

k4a_commands = [
    rf'.\device_commad\{args.device_id}_k4a\k4a_1.bat',
    rf'.\device_commad\{args.device_id}_k4a\k4a_0.bat',
]

class DeviceMain:
    def __init__(self, device_id):
        print(f'launch device {device_id}')
        print(f'camera: {device_dict}')
        self.device_id = device_id
        self.redis_helper = RedisHelper(
            device_id=self.device_id,
            redis_ip=args.redis_ip,
            redis_port=args.redis_port,
            redis_password=args.redis_password
        )

        self.record_sub_thread = None
        self.compress_sub_process = None
        self.delete_sub_process = None
        self.system_status = None
        self.has_master = False
        self.is_recording = False
        self.record_file_path_ls = []


    def thread_run(self, fn):
        th = threading.Thread(target=fn)
        th.start()
        return th

    def process_run(self, fn):
        ps = multiprocessing.Process(target=fn)
        ps.start()
        return ps

    def run(self):
        self.is_running = True
        self.system_status_thread = self.thread_run(self.system_status_check)
        
        try:
            while self.is_running:
                for cmd in self.redis_helper.command:
                    status = self.redis_helper.recv_command(cmd)
                    if status == 'new':
                        self.redis_helper.update_command(cmd, 'running')
                        self.run_cmd(cmd)

                    if status == 'stop':
                        self.redis_helper.update_command(cmd, 'running')
                        self.stop_cmd(cmd)

                if self.system_status is not None:
                    self.redis_helper.send_system_status(self.system_status)
                    self.system_status = None

                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nCtrl+C detected, shutting down gracefully...")
            self.atexit()

    def atexit(self):
        self.is_running = False
        if self.system_status_thread is not None:
            self.system_status_thread.join()
            self.system_status_thread = None
        if self.record_sub_thread is not None:
            if self.record_sub_thread.is_alive():
                self.stop_k4a_cmd()
        if self.compress_sub_process is not None:
            if self.compress_sub_process.is_alive():
                self.compress_sub_process.terminate() 
        if self.delete_sub_process is not None:
            self.delete_sub_process.terminate()
        sys.exit(0)

    def run_cmd(self, cmd):
        if cmd == 'restart':
            print('restarting')

            if self.record_sub_thread is not None:
                self.stop_k4a_cmd()
                self.record_sub_thread = None
            if self.compress_sub_process is not None:
                self.compress_sub_process.terminate()
                self.compress_sub_process = None
            if self.delete_sub_process is not None:
                self.delete_sub_process.terminate()
                self.delete_sub_process = None

            python = sys.executable
            os.execl(python, python, *sys.argv)

        if cmd == 'record':
            if self.record_sub_thread is not None:
                if self.record_sub_thread.is_alive():
                    self.redis_helper.send_log('record', 'error', 'record is already running')
                    return
                
            self.record_sub_thread = self.thread_run(self.launch_k4a_cmd)

        if cmd == 'compress':
            if self.compress_sub_process is not None:
                if self.compress_sub_process.is_alive():
                    self.redis_helper.send_log('compress', 'error', 'compress is already running')
                    return
            
            self.compress_sub_process = multiprocessing.Process(target=compress)
            self.compress_sub_process.start()

        if cmd == 'delete':
            if self.delete_sub_process is not None:
                if self.delete_sub_process.is_alive():
                    self.redis_helper.send_log('delete', 'error', 'delete is already running')
                    return
            
            self.delete_sub_process = multiprocessing.Process(target=delete)
            self.delete_sub_process.start()

    def stop_cmd(self, cmd):
        if cmd == 'record':
            print('stop record')
            self.thread_run(self.stop_k4a_cmd)

        if cmd == 'compress':
            if self.compress_sub_process is not None:
                if self.compress_sub_process.is_alive():
                    self.compress_sub_process.terminate()
                    self.compress_sub_process = None
                else:
                    self.redis_helper.send_log('compress', 'warning', 'compress is not running')
                self.redis_helper.update_command('compress', 'done')
            else:
                self.redis_helper.send_log('compress', 'warning', 'compress is not running')
                self.redis_helper.update_command('compress', 'done')


    def system_status_check(self):
        self.is_running = True
        while self.is_running:
            # Get CPU usage percentage
            cpu_percent = psutil.cpu_percent(interval=1)

            
            # Get memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            
            # Get disk usage
            disk = psutil.disk_usage('/')
            disk_percent = disk.percent

            system_status = {
                'cpu_percent': f'{cpu_percent:.1f}',
                'memory_percent': f'{memory_percent:.1f}',
                'disk_percent': f'{disk_percent:.1f}',
                # Additional detailed info
                'memory': {
                    'total': f'{memory.total / (1024 ** 3):.1f}',
                    'available': f'{memory.available / (1024 ** 3):.1f}',
                    'used': f'{memory.used / (1024 ** 3):.1f}'
                },
                'disk': {
                    'total': f'{disk.total / (1024 ** 3):.1f}',
                    'used': f'{disk.used / (1024 ** 3):.1f}',
                    'free': f'{disk.free / (1024 ** 3):.1f}'
                }
            }
            
            self.system_status = system_status

    def launch_k4a_cmd(self):
        resolution = self.redis_helper.recv_resolution()
        fps = self.redis_helper.recv_fps()

        if resolution is None or fps is None:
            self.redis_helper.send_log('record', 'error', 'resolution or fps is not set')
            self.redis_helper.update_command('record', 'error')
            raise Exception('resolution or fps is not set')
        
        resolution_text = f'-c {resolution}'
        fps_text = f'-r {fps}'

        dir_name = self.redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)

        self.record_file_path_ls = []
        for i, cmd in enumerate(k4a_commands):
            with open(cmd, 'r') as f:
                lines = f.readlines()
                
                camera_id = lines[0].split('--device ')[1].split('-')[0]
                camera_id = int(camera_id)

                remove_text = lines[0].split('--imu off ')[1]
                dir_name_i = os.path.join(dir_name, device_dict[camera_id], get_current_time()+'.mkv')
                pwd = os.getcwd()
                dir_name_i = os.path.join(pwd, dir_name_i)
                os.makedirs(os.path.dirname(dir_name_i), exist_ok=True)
                self.record_file_path_ls.append(dir_name_i)
                new_text = f'{resolution_text} {fps_text} {dir_name_i}'
                text = lines[0].replace(remove_text, new_text)

                if 'Master' in text:
                    self.has_master = True
                    if i != len(k4a_commands)-1:
                        self.redis_helper.send_log('record', 'error', 'Master is not the last device')
                        self.redis_helper.update_command('record', 'error')
                        raise Exception('Master is not the last device')
            
            with open(cmd, 'w') as f:
                f.writelines(text)

        self.k4a_cmd_controller = CmdWindowController(k4a_commands)

        if self.has_master:
            master_delay = args.master_delay
        else:
            master_delay = 0
        self.k4a_cmd_controller.start_cmd_windows(delay=master_delay)

        self.is_recording = True
        self.thread_run(self.check_file_size_loop)

    def check_file_size_loop(self):
        time.sleep(4)
        size_ls = [0] * len(self.record_file_path_ls)
        while True:
            cur_size_ls = self.check_file_size(self.record_file_path_ls)

            diff_ls = [cur_size_ls[i] - size_ls[i] for i in range(len(size_ls))]
            size_ls = cur_size_ls

            error_id_ls = []
            for i, diff in enumerate(diff_ls):
                if diff == 0:
                    error_id_ls.append(i)

            if len(error_id_ls) > 0:
                error_str = str(error_id_ls)
                self.redis_helper.send_log('record', 'error', f'device {error_str} is not recording')
                self.redis_helper.update_command('record', 'error')
            time.sleep(1)
            
            if not self.is_recording:
                break

        time.sleep(1)

    def after_recording_check(self, file_path_ls):
        size_ls = self.check_file_size(file_path_ls)
        time.sleep(1)
        cur_size_ls = self.check_file_size(file_path_ls)
        diff_ls = [cur_size_ls[i] - size_ls[i] for i in range(len(size_ls))]

        error_id_ls = []
        for i, diff in enumerate(diff_ls):
            if diff != 0:
                error_id_ls.append(i)

        if len(error_id_ls) > 0:
            error_str = str(error_id_ls)
            self.redis_helper.send_log('record', 'error', f'device {error_str} is not stopped')
            return False
        return True


    def check_file_size(self, file_path_ls):
        size_ls = []
        for file_path in file_path_ls:
            size = get_folder_size(file_path)
            size_ls.append(size)
        return size_ls

    def stop_k4a_cmd(self):
        self.is_recording = False
        if hasattr(self, 'k4a_cmd_controller'):
            success = self.k4a_cmd_controller.send_ctrl_c()
            time.sleep(1.5)
            success = self.k4a_cmd_controller.send_ctrl_c()
            if not success:
                self.redis_helper.send_log('record', 'warning', 'record is not running')
            else:            
                self.redis_helper.clear_log('record')
        else:
            print('record is not running')
            self.redis_helper.send_log('record', 'warning', 'record is not running')

        flag = self.after_recording_check(self.record_file_path_ls)

        if flag:
            for i, file_path in enumerate(self.record_file_path_ls[::-1]):
                file_size = get_folder_size(file_path)
                if file_size < 10:
                    self.redis_helper.send_log('record', 'warning', f'recording file for device {device_dict[i]} is too small {file_size} MB')
            self.redis_helper.update_command('record', 'done')
        else:
            self.redis_helper.send_log('record', 'error', 'record is not stopped')
            self.redis_helper.update_command('record', 'error')
        

    def preview_k4a(self):
        try:
            k4a_ls = []
            for i in range(len(k4a_commands)):
                k4a = PyK4A(
                    Config(
                        color_resolution=pyk4a.ColorResolution.RES_1080P,
                        depth_mode=pyk4a.DepthMode.NFOV_UNBINNED,
                        camera_fps=pyk4a.FPS.FPS_5,
                        device_id=i,
                    )
                )
                k4a_ls.append(k4a)

            while 1:
                color_ls = []
                for i in range(len(k4a_commands)):
                    capture = k4a_ls[i].get_capture()
                    color_ls.append(capture.color[::2, ::2, :3])

                if i % 5 == 0:
                    for i in range(len(k4a_commands)):
                        self.redis_helper.send_preview_image(color_ls[i], i)

                # receive stop from redis # TODO
                
            for i in range(len(k4a_commands)):
                k4a.stop()
        finally:
            # Clean up resources
            for k4a in k4a_ls:
                k4a.stop()


def compress(is_del_src=args.is_delete_src):
    redis_helper = RedisHelper(args.device_id, 
                               redis_ip=args.redis_ip, 
                               redis_port=args.redis_port, 
                               redis_password=args.redis_password)
    do_save_ir = redis_helper.recv_do_save_ir()
    do_save_origin_depth = redis_helper.recv_do_save_origin_depth()
    do_save_aligned_depth = redis_helper.recv_do_save_aligned_depth()
    try:
        preview_interval = redis_helper.recv_preview_interval()

        dir_name = redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)

        file_name_ls = []
        for i in range(len(k4a_commands)):
            dir_name_i = os.path.join(dir_name, str(device_dict[i]))
            pwd = os.getcwd()
            dir_name_i = os.path.join(pwd, dir_name_i)
            dir_name_i = os.path.join(args.root_dir, dir_name_i)
            search_file_name = os.path.join(dir_name_i, '*.mkv')
            file_name = glob.glob(search_file_name)[-1]
            mp4_file_name = file_name.replace('.mkv', '.mp4')
            file_name_ls.append(file_name)


        # compress depth
        if do_save_origin_depth:
            thread_ls = []
            for file_name in file_name_ls:
                depth_file_name = file_name.replace('.mkv', '.depth_origin')
                thread_i = threading.Thread(target=compress_depth_origin, args=(file_name, depth_file_name))
                thread_ls.append(thread_i)
                thread_i.start()
            
            for thread_i in thread_ls:
                thread_i.join()

            thread_ls = []
            for file_name in file_name_ls: # zip depth dir
                zip_file_name = file_name.replace('.mkv', '.depth_origin')
                zip_dir = file_name.replace('.mkv', '.depth_origin')
                thread_i = threading.Thread(target=shutil.make_archive, args=(zip_file_name, 'zip', zip_dir))
                thread_ls.append(thread_i)

                thread_i.start()

            
            for thread_i in thread_ls:
                thread_i.join()

            for i, file_name in enumerate(file_name_ls[::-1]):
                depth_file_name = file_name.replace('.mkv', '.depth_origin')
                depth_size = get_folder_size(depth_file_name)
                if depth_size < 10:
                    redis_helper.send_log('compress', 'warning', f'origin depth file for device {device_dict[i]} is too small {depth_size} MB')

            if is_del_src:
                for file_name in file_name_ls:
                    zip_dir = file_name.replace('.mkv', '.depth_origin')
                    shutil.rmtree(zip_dir)

        if do_save_aligned_depth:
            thread_ls = []
            for file_name in file_name_ls:
                depth_file_name = file_name.replace('.mkv', '.depth_aligned')
                thread_i = threading.Thread(target=compress_depth_aligned, args=(file_name, depth_file_name))
                thread_ls.append(thread_i)
                thread_i.start()

            for thread_i in thread_ls:
                thread_i.join()

            thread_ls = []
            for file_name in file_name_ls: # zip depth dir
                zip_file_name = file_name.replace('.mkv', '.depth_aligned')
                zip_dir = file_name.replace('.mkv', '.depth_aligned')
                thread_i = threading.Thread(target=shutil.make_archive, args=(zip_file_name, 'zip', zip_dir))
                thread_ls.append(thread_i)

                thread_i.start()

            for thread_i in thread_ls:
                thread_i.join()
                
            for i, file_name in enumerate(file_name_ls[::-1]):
                depth_file_name = file_name.replace('.mkv', '.depth_aligned')
                depth_size = get_folder_size(depth_file_name)
                if depth_size < 10:
                    redis_helper.send_log('compress', 'warning', f'aligned depth file for device {device_dict[i]} is too small {depth_size} MB')

            if is_del_src:
                for file_name in file_name_ls:
                    zip_dir = file_name.replace('.mkv', '.depth_aligned')
                    shutil.rmtree(zip_dir)


        # compress rgb
        thread_ls = []
        for i, file_name in enumerate(file_name_ls):
            mp4_file_name = file_name.replace('.mkv', '.mp4')
            thread_i = threading.Thread(target=compress_rgb, args=(file_name, mp4_file_name, redis_helper, i, preview_interval))
            thread_ls.append(thread_i)
            thread_i.start()
        
        for thread_i in thread_ls:
            thread_i.join()

        for i, file_name in enumerate(file_name_ls[::-1]):
            mp4_file_name = file_name.replace('.mkv', '.mp4')
            mp4_size = get_folder_size(mp4_file_name)
            if mp4_size < 10:
                redis_helper.send_log('compress', 'warning', f'rgb file for device {device_dict[i]} is too small {mp4_size} MB')
                redis_helper.update_command('compress', 'warning')


        # compress ir
        if do_save_ir:
            thread_ls = []
            for file_name in file_name_ls:
                depth_file_name = file_name.replace('.mkv', '.ir')
                thread_i = threading.Thread(target=compress_ir, args=(file_name, depth_file_name))
                thread_ls.append(thread_i)
                thread_i.start()
            
            for thread_i in thread_ls:
                thread_i.join()

            thread_ls = []
            for file_name in file_name_ls: # zip depth dir
                zip_file_name = file_name.replace('.mkv', '.ir')
                zip_dir = file_name.replace('.mkv', '.ir')
                thread_i = threading.Thread(target=shutil.make_archive, args=(zip_file_name, 'zip', zip_dir))
                thread_ls.append(thread_i)

                thread_i.start()
            
            for thread_i in thread_ls:
                thread_i.join()

            if is_del_src:
                for file_name in file_name_ls:
                    zip_dir = file_name.replace('.mkv', '.ir')
                    shutil.rmtree(zip_dir)

        def fn(file_name):
            try:
                os.remove(file_name)
                return True
            except:
                return False

        if is_del_src:
            time.sleep(2)
            for file_name in file_name_ls:
                print(f'delete {file_name}')
                flag = fn(file_name)
                if not flag:
                    redis_helper.send_log('compress', 'warning', f'delete {file_name} failed')
                    redis_helper.update_command('compress', 'warning')

        print('compress done')
        redis_helper.clear_log('compress')
        redis_helper.update_command('compress', 'done')
    except Exception as e:
        redis_helper.send_log('compress', 'error', traceback.format_exc())
        redis_helper.update_command('compress', 'error')
        print(traceback.format_exc())
    finally:
        redis_helper.close()



def delete():
    redis_helper = RedisHelper(args.device_id, 
                               redis_ip=args.redis_ip, 
                               redis_port=args.redis_port, 
                               redis_password=args.redis_password)

    try:
        dir_name = redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)
        pwd = os.getcwd()
        dir_name = os.path.join(pwd, dir_name)
        if os.path.exists(dir_name):
            shutil.rmtree(dir_name)
            print(f'delete {dir_name}')
            redis_helper.clear_log('delete')
        else:
            print(f'{dir_name} not found') 
            redis_helper.send_log('delete', 'warning', f'{dir_name} not found')
        redis_helper.update_command('delete', 'done')
    except Exception as e:
        redis_helper.send_log('delete', 'error', traceback.format_exc())
        redis_helper.update_command('delete', 'error')
        print(traceback.format_exc())
    finally:
        redis_helper.close()


if __name__ == '__main__':
    device = DeviceMain(args.device_id)
    device.run()
