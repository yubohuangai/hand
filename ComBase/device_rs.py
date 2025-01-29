import sys
import cv2
import av
import os
import numpy as np
import threading
import time
import argparse
import multiprocessing
import pyrealsense2 as rs
import shutil
import traceback


from lib_device.redis_helper import RedisHelper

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


class QueueHelper:
    def __init__(self):
        self.queue = []

    def en_queue(self, item):
        self.queue.append(item)

    def de_queue(self):
        if len(self.queue) == 0:
            return None
        else:
            return self.queue.pop(0)
    
    def len(self):
        return len(self.queue)
    

def depth2channel3(depth_image):
    img = np.zeros((depth_image.shape[0], depth_image.shape[1], 3), dtype=np.uint8)
    img[:, :, 0] = (depth_image % 256).astype(np.uint8)
    img[:, :, 1] = (depth_image // 256).astype(np.uint8)
    return img

def save_img(img, path, name):
    cv2.imwrite(os.path.join(path, name), img)


class RS_recorder:
    def __init__(self, rgb_resolution, depth_resolution, fps, output_dir):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, rgb_resolution[0], rgb_resolution[1], rs.format.rgb8, fps)
        self.config.enable_stream(rs.stream.depth, depth_resolution[0], depth_resolution[1], rs.format.z16, fps)
        self.align = rs.align(rs.stream.color)
        self.pipeline.start(self.config)

        self.output_dir = output_dir
        self.fps = fps
        self.rgb_resolution = rgb_resolution
        self.depth_resolution = depth_resolution

        self.rgb_queue = QueueHelper()
        self.depth_queue = QueueHelper()
        self.is_record = False

    def record2queue(self):
        i = 0
        t0 = 0
        while self.is_record:
            frames = self.pipeline.wait_for_frames()
            aligned_frames = self.align.process(frames)
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()

            color_timestamp = color_frame.get_timestamp()
            depth_timestamp = depth_frame.get_timestamp()
            if i == 0:
                initial_color_timestamp = color_timestamp
                initial_depth_timestamp = depth_timestamp
            color_timestamp = color_timestamp - initial_color_timestamp
            depth_timestamp = depth_timestamp - initial_depth_timestamp

            color_image = np.asanyarray(color_frame.get_data()).copy()
            depth_image = np.asanyarray(depth_frame.get_data()).copy()
            self.rgb_queue.en_queue((color_image, color_timestamp))
            self.depth_queue.en_queue((depth_image, depth_timestamp))
            i += 1

            fps = i / (time.time() - t0)
            print(f'fps: {fps}')

    def save_data(self, output_dir):
        i = 0
        while True:
            if self.rgb_queue.len() > 0:
                color_image, color_timestamp = self.rgb_queue.de_queue()
                depth_image, depth_timestamp = self.depth_queue.de_queue()

                if i == 0:
                    if not os.path.exists(self.output_dir):
                        os.makedirs(self.output_dir)
                    cur_time = get_current_time()
                    # self.rgb_writer = av.open(os.path.join(self.output_dir, f"{cur_time}.mp4"), mode="w")
                    # self.rgb_stream = self.rgb_writer.add_stream("h264", rate=self.fps)
                    # self.rgb_stream.width = self.rgb_resolution[0]
                    # self.rgb_stream.height = self.rgb_resolution[1]
                    # self.rgb_stream.pix_fmt = "yuv420p"
                    # self.rgb_stream.options = {"crf": "16"}


                    depth_dir = os.path.join(self.output_dir, f'{cur_time}.depth')
                    os.makedirs(depth_dir, exist_ok=True)
                    rgb_dir = os.path.join(self.output_dir, f'{cur_time}.rgb')
                    os.makedirs(rgb_dir, exist_ok=True)
                    self.depth_writer = lambda img, name: save_img(depth2channel3(img), path=os.path.join(self.output_dir, f'{cur_time}.depth'), name=name)
                    self.rgb_writer = lambda img, name: save_img(img, path=os.path.join(self.output_dir, f'{cur_time}.rgb'), name=name)

                # frame = av.VideoFrame.from_ndarray(color_image, format="rgb24")
                # for packet in self.rgb_stream.encode(frame):
                #     self.rgb_writer.mux(packet)
                self.depth_writer(depth_image, f"{i}.png")
                self.rgb_writer(color_image, f"{i}.png")
                i += 1

                print(i, self.rgb_queue.len(), self.depth_queue.len())
            
            if not self.is_record and self.rgb_queue.len() == 0:
                cur_time = time.time()
                if cur_time - self.stop_time > 1:
                    break
        
        # for packet in self.rgb_stream.encode(frame):
        #     self.rgb_writer.mux(packet)
        # self.rgb_writer.close()

    
    def stop(self):
        self.is_record = False
        self.stop_time = time.time()

    def run(self):
        self.is_record = True
        self.record_thread = threading.Thread(target=self.record2queue)
        self.record_thread.start()
        time.sleep(1)
        # self.save_thread = threading.Thread(target=self.save_data, args=("",))
        # self.save_thread.start()


class DeviceMain:
    def __init__(self, device_id):
        print(f'launch device {device_id}')
        print(f'camera: Realsense D435')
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
            self.record_sub_thread = self.thread_run(self._record)

        if cmd == 'delete':
            if self.delete_sub_process is not None:
                if self.delete_sub_process.is_alive():
                    self.redis_helper.send_log('delete', 'error', 'delete is already running')
                    return
            
            self.delete_sub_process = multiprocessing.Process(target=delete)
            self.delete_sub_process.start()

    def stop_cmd(self, cmd):
        if cmd == 'record':
            print('terminate record')
            self.thread_run(self.stop_record)
        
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


    def _record(self):
        resolution = self.redis_helper.recv_resolution()
        fps = self.redis_helper.recv_fps()
        if resolution is None or fps is None:
            self.redis_helper.send_log('record', 'error', 'resolution or fps is not set')
            self.redis_helper.update_command('record', 'error')
            raise Exception('resolution or fps is not set')
        
        if resolution == '1080p':
            resolution = (1920, 1080)
        elif resolution == '720p':
            resolution = (1280, 720)
        else:
            self.redis_helper.send_log('record', 'error', 'resolution is not supported')
            self.redis_helper.update_command('record', 'error')
            raise Exception('resolution is not supported')
        
        if fps == '30':
            fps = 30
        else:
            self.redis_helper.send_log('record', 'error', 'fps is not supported')
            self.redis_helper.update_command('record', 'error')
            raise Exception('fps is not supported')
        
        dir_name = self.redis_helper.recv_dir_name()
        dir_name = os.path.join(args.root_dir, dir_name)

        camera_id = 'realsense'
        pwd = os.getcwd()
        dir_name = os.path.join(pwd, dir_name, camera_id)
        os.makedirs(os.path.dirname(dir_name), exist_ok=True)

        self.recorder = RS_recorder(resolution, resolution, fps, dir_name)
        self.recorder.run()

    def stop_record(self):
        if self.recorder is not None:
            self.recorder.stop()
            self.recorder = None

            time.sleep(4)
            if self.record_sub_thread.is_alive():
                self.record_sub_thread.terminate()
                self.record_sub_thread = None
                self.redis_helper.update_command('record', 'error')
                self.redis_helper.send_log('record', 'error', 'record is terminated abnormally')
            else:
                self.redis_helper.update_command('record', 'done')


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

if __name__ == "__main__":
    recorder = RS_recorder((1920, 1080), (1280, 720), 30, "./tmp_output")
    recorder.run()

