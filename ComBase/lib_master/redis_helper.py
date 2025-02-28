from natsort import natsorted
import redis
import pickle
import numpy as np

STATUS = ['new', 'running', 'done', 'error', 'stop']

class RedisHelper:
    def __init__(self, num_devices=6, is_init=True, redis_ip='localhost', redis_port="6379", redis_password='jzhou32'):
        self.num_devices = num_devices
        self.command = ['record', 'replay', 'compress', 'delete', 'restart']
        try:
            self.redis = redis.Redis(host=redis_ip, port=redis_port, password=redis_password, retry_on_timeout=True, socket_connect_timeout=9999, socket_timeout=9999)
            self.redis.keys()
        except:
            print('cannot connect to redis server.')
            exit()
            
        if is_init:
            self.clear_all()
            self.init_redis_keys(num_devices)
            self.clear_queue('k4a_rgb')

    def clear_all(self):
        self.redis.flushall()

    def init_redis_keys(self, num_devices):
        for i in range(num_devices):
            for cmd in self.command:
                self.redis.set(f'device_{i}_{cmd}', 'done')
                self.redis.set(f'device_{i}_{cmd}_log', '')
                self.redis.set(f'device_{i}_{cmd}_data', '')
        self.redis.set('dir_name', '')
        self.redis.set('master_time', '')

        for i in range(num_devices):
            self.redis.set(f'device_{i}_system_status', '')

    def send_command(self, cmd):
        for i in range(self.num_devices):
            self.redis.set(f'device_{i}_{cmd}', 'new')

    def update_command(self, cmd, status):
        for i in range(self.num_devices):
            self.redis.set(f'device_{i}_{cmd}', status)
    
    def send_dir_name(self, dir_name):
        self.redis.set('dir_name', dir_name)

    def get_device_status(self, cmd, device_id):
        status = self.redis.get(f'device_{device_id}_{cmd}')
        if status is None or status == b'':
            status = 'done'
        else:
            status = status.decode('utf-8')
        return status
    
    def get_device_log(self, cmd, device_id):
        log = self.redis.get(f'device_{device_id}_{cmd}_log')
        if log is None or log == b'':
            log = ''
        else:
            log = log.decode('utf-8')
        return log
    
    def get_device_system_status(self):
        system_status_ls = []
        for i in range(self.num_devices):
            system_status_pkl = self.redis.get(f'device_{i}_system_status')
            if system_status_pkl is not None and system_status_pkl != b'':
                system_status = pickle.loads(system_status_pkl)
                system_status_ls.append(system_status)
            else:
                system_status_ls.append(None)
        return system_status_ls
    
    def get_device_data(self, device_id):
        data_pkl = self.redis.get(f'device_{device_id}_data')
        if data_pkl is None or data_pkl == b'':
            return None
        data = pickle.loads(data_pkl)
        return data
    
    def get_master_time(self):
        time = self.redis.get('master_time')
        if time is None or time == b'':
            return None
        return time.decode('utf-8')
    
    def set_master_time(self, time):
        self.redis.set('master_time', time)

    def send_resolution(self, resolution):
        self.redis.set('resolution', resolution)

    def send_fps(self, fps):
        self.redis.set('fps', fps)

    def send_do_save_ir(self, do_save_ir):
        if do_save_ir:
            self.redis.set('do_save_ir', '1')
        else:
            self.redis.set('do_save_ir', '0')

    def send_do_save_origin_depth(self, do_save_origin_depth):
        if do_save_origin_depth:
            self.redis.set('do_save_origin_depth', '1')
        else:
            self.redis.set('do_save_origin_depth', '0')

    def send_do_save_aligned_depth(self, do_save_aligned_depth):
        if do_save_aligned_depth:
            self.redis.set('do_save_aligned_depth', '1')
        else:
            self.redis.set('do_save_aligned_depth', '0')

    def send_do_del_src(self, do_del_src):
        if do_del_src:
            self.redis.set('do_delete_source', '1')
        else:
            self.redis.set('do_delete_source', '0')

    def send_do_rectify_depth(self, do_rectify_depth):
        if do_rectify_depth:
            self.redis.set('do_rectify_depth', '1')
        else:
            self.redis.set('do_rectify_depth', '0')

    def de_queue_ls(self, queue_name):
        redis_keys = self.redis.keys(f'*{queue_name}*')
        redis_keys = [key.decode('utf-8') for key in redis_keys]
        redis_keys = natsorted(redis_keys)
        data_ls = []
        for redis_key in redis_keys:
            data_pkl = self.redis.lpop(redis_key)
            if data_pkl is not None and data_pkl != b'':
                data = pickle.loads(data_pkl)
            else:
                data = None
            data_ls.append(data)
        return data_ls
        
    def len_queue_ls(self, queue_name):
        redis_keys = self.redis.keys(f'*{queue_name}*')
        
        len_ls = []
        for redis_key in redis_keys:
            l = self.redis.llen(redis_key.decode('utf-8'))
            len_ls.append(self.redis.llen(redis_key.decode('utf-8')))
        return len_ls
    
    def clear_queue(self, queue_name):
        redis_keys = self.redis.keys(f'*{queue_name}*')
        for redis_key in redis_keys:
            self.redis.delete(redis_key.decode('utf-8'))
    
    def send_preview_interval(self, interval):
        self.redis.set('preview_interval', interval)

    def recv_pressure_data(self):
        pressure_keys = self.redis.keys('device_pressure_*')
        pressure_keys = [key.decode('utf-8') for key in pressure_keys]
        pressure_keys = natsorted(pressure_keys)
        data_ls = []
        for pressure_key in pressure_keys:
            data = self.redis.get(pressure_key)
            if data is None or data == b'':
                data_i = np.zeros(36).astype(np.int32) - 1
                data_i = data_i.tolist()
                data_ls.extend(data_i)
            else:
                data_ls.extend(pickle.loads(data))
        
        data_len = len(data_ls)
        diff = 36 - data_len
        if diff > 0:
            data_ls.extend([-1] * diff)
        return data_ls

