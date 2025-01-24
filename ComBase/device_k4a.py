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

from lib_device.redis_helper import RedisHelper
from lib_device.launch_k4a import CmdWindowController
from lib_device.device import device_dict
from lib_device.compress import compress_rgb, compress_depth

parser = argparse.ArgumentParser()
parser.add_argument('--device_id', type=int, default=0)
parser.add_argument('--root_dir', type=str, default=r'.\data_device')
parser.add_argument('--redis_ip', type=str, default='142.244.62.123')
parser.add_argument('--redis_port', type=int, default=6379)
parser.add_argument('--redis_password', type=str, default='jzhou32')
parser.add_argument('--master_delay', type=int, default=2)
parser.add_argument('--is_delete_src', action='store_false', default=True)
args = parser.parse_args()
args.root_dir = args.root_dir + f'_{args.device_id}'


def get_current_time():
    return time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime(time.time()))

k4a_commands = [
    r'.\device_commad\k4a_1.bat',
    r'.\device_commad\k4a_0.bat',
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
        self.replay_sub_process = None
        self.compress_sub_process = None
        self.delete_sub_process = None
        self.system_status = None
        self.has_master = False

    def thread_run(self, fn):
        self.system_thread = threading.Thread(target=fn)
        self.system_thread.start()

    def process_run(self, fn):
        self.system_process = multiprocessing.Process(target=fn)
        self.system_process.start()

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
                        self.stop_cmd(cmd)
                        self.redis_helper.update_command(cmd, 'done')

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
            self.stop_k4a_cmd()
        if self.replay_sub_process is not None:
            self.replay_sub_process.terminate()
        if self.compress_sub_process is not None:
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
            if self.replay_sub_process is not None:
                self.replay_sub_process.terminate()
                self.replay_sub_process = None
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

        if cmd == 'replay':
            if self.replay_sub_process is not None:
                if self.replay_sub_process.is_alive():
                    self.redis_helper.send_log('replay', 'error', 'replay is already running')
                    return
                
            self.replay_sub_process = multiprocessing.Process(target=replay)
            self.replay_sub_process.start()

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

        # if cmd == 'mark':
        #     if self.mark_sub_process is not None:
        #         if self.mark_sub_process.is_alive():
        #             self.redis_helper.send_log('mark', 'error', 'mark is already running')
        #             return
            
        #     print('mark')
        #     self.mark_sub_process = multiprocessing.Process(target=mark)
        #     self.mark_sub_process.start()

    def stop_cmd(self, cmd):
        if cmd == 'record':
            print('terminate record')
            self.thread_run(self.stop_k4a_cmd)

        if cmd == 'replay':
            if self.replay_sub_process is not None:
                if self.replay_sub_process.is_alive():
                    self.replay_sub_process.terminate()
                    self.replay_sub_process = None
                else:
                    self.redis_helper.send_log('replay', 'warning', 'replay is not running')
            else:
                self.redis_helper.send_log('replay', 'warning', 'replay is not running')

        if cmd == 'compress':
            if self.compress_sub_process is not None:
                if self.compress_sub_process.is_alive():
                    self.compress_sub_process.terminate()
                    self.compress_sub_process = None
                    
                else:
                    self.redis_helper.send_log('compress', 'warning', 'compress is not running')
            else:
                self.redis_helper.send_log('compress', 'warning', 'compress is not running')

    def run_thread(self, fn):
        self.system_thread = threading.Thread(target=fn)
        self.system_thread.start()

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

    def stop_k4a_cmd(self):
        if hasattr(self, 'k4a_cmd_controller'):
            success = self.k4a_cmd_controller.send_ctrl_c()
            time.sleep(1.5)
            success = self.k4a_cmd_controller.send_ctrl_c()
            if not success:
                self.redis_helper.send_log('record', 'warning', 'record is not running')
        else:
            print('record is not running')
            self.redis_helper.send_log('record', 'warning', 'record is not running')

# def record():
#     redis_helper = RedisHelper(args.device_id)
#     try:
#         commands = [
#             r'.\device_commad\k4a_1.bat',
#             r'.\device_commad\k4a_0.bat',
#         ]
#         dir_name = redis_helper.recv_dir_name()
#         dir_name = os.path.join(args.root_dir, dir_name)
#         for i, cmd in enumerate(commands):
#             dir_name_i = os.path.join(dir_name, str(device_dict[i]), get_current_time()+'.mkv')


#         dir_name = redis_helper.recv_dir_name()
#         dir_name = os.path.join(args.root_dir, dir_name)
#         print(dir_name)
#         os.makedirs(dir_name, exist_ok=True)
#         file_name = os.path.join(dir_name, f'{get_current_time()}.mkv')

#         # simulate record
#         print(f'record {dir_name}')
#         os.system(f'touch {file_name}')
#         time.sleep(1000)
#         print('record done')

#         redis_helper.update_command('record', 'done')
#     except Exception as e:
#         redis_helper.update_command('record', 'error')
#         redis_helper.send_log('record', 'error', traceback.format_exc())
#         print(traceback.format_exc())
#     finally:
#         redis_helper.close()


def compress(is_del_src=args.is_delete_src):
    redis_helper = RedisHelper(args.device_id, 
                               redis_ip=args.redis_ip, 
                               redis_port=args.redis_port, 
                               redis_password=args.redis_password)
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
            print(search_file_name)
            file_name = glob.glob(search_file_name)[-1]
            mp4_file_name = file_name.replace('.mkv', '.mp4')
            file_name_ls.append(file_name)

        # compress rgb
        thread_ls = []
        for i, file_name in enumerate(file_name_ls):
            mp4_file_name = file_name.replace('.mkv', '.mp4')
            thread_i = threading.Thread(target=compress_rgb, args=(file_name, mp4_file_name, redis_helper, i, preview_interval))
            thread_ls.append(thread_i)
            thread_i.start()
        
        for thread_i in thread_ls:
            thread_i.join()

        # compress depth
        thread_ls = []
        for file_name in file_name_ls:
            depth_file_name = file_name.replace('.mkv', '.depth')
            thread_i = threading.Thread(target=compress_depth, args=(file_name, depth_file_name))
            thread_ls.append(thread_i)
            thread_i.start()
        
        for thread_i in thread_ls:
            thread_i.join()

        if is_del_src:
            for file_name in file_name_ls:
                os.remove(file_name)

        print('compress done')

        redis_helper.update_command('compress', 'done')
    except Exception as e:
        redis_helper.update_command('compress', 'error')
        redis_helper.send_log('compress', 'error', traceback.format_exc())
        print(traceback.format_exc())
    finally:
        redis_helper.close()
        

def replay():
    redis_helper = RedisHelper(args.device_id)
    try:
        dir_name = redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)
        search_file_name = os.path.join(dir_name, '*.mp4')
        file_name = natsort.natsorted(glob.glob(search_file_name))[-1]

        # simulate replay
        i = 300
        while i:=i-1:
            dummy_img = np.random.rand(1080, 1920, 3)
            dummy_img = cv2.resize(dummy_img, (dummy_img.shape[1]//4, dummy_img.shape[0]//4))
            dummy_img_pkl = pickle.dumps(dummy_img)
            redis_helper.send_data(dummy_img_pkl)
            time.sleep(0.01)
        print('replay done')

        redis_helper.update_command('replay', 'done')
    except Exception as e:
        redis_helper.update_command('replay', 'error')
        redis_helper.send_log('replay', 'error', traceback.format_exc())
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
        else:
            print(f'{dir_name} not found') 
        redis_helper.update_command('delete', 'done')
    except Exception as e:
        redis_helper.update_command('delete', 'error')
        redis_helper.send_log('delete', 'error', traceback.format_exc())
        print(traceback.format_exc())
    finally:
        redis_helper.close()


# def mark():
#     print('mark')
#     redis_helper = RedisHelper(args.device_id, 
#                                redis_ip=args.redis_ip, 
#                                redis_port=args.redis_port, 
#                                redis_password=args.redis_password)
#     try:
#         dir_name = redis_helper.recv_dir_name()
#         dir_name = os.path.join(args.root_dir, dir_name)
        
#         mark_name = redis_helper.recv_mark_name()

#         for i in range(len(k4a_commands)):
#             dir_name_i = os.path.join(dir_name, str(device_dict[i]))
#             pwd = os.getcwd()
#             dir_name_i = os.path.join(pwd, dir_name_i)
#             dir_name_i = os.path.join(args.root_dir, dir_name_i)
#             file_name = os.path.join(dir_name_i, f'{mark_name}')
#             with open(file_name, 'w') as f:
#                 ...
            
#         print('mark done')
#         redis_helper.update_command('mark', 'done')
#     except Exception as e:
#         redis_helper.update_command('mark', 'error')
#         redis_helper.send_log('mark', 'error', traceback.format_exc())
#         print(traceback.format_exc())
#     finally:
#         redis_helper.close()


if __name__ == '__main__':
    device = DeviceMain(args.device_id)
    device.run()
