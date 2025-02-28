from natsort import natsorted
import redis
import pickle


from lib_device.HyperParameter import REDIS_IP, REDIS_PORT

STATUS = ['new', 'running', 'done', 'error', 'stop']




class RedisHelper:
    def __init__(self, device_id, redis_ip='localhost', redis_port=REDIS_PORT, redis_password='jzhou32'):
        self.device_id = device_id
        self.command = ['record', 'replay', 'compress', 'delete', 'restart']
        try:
            self.redis = redis.Redis(host=redis_ip, port=redis_port, password=redis_password, retry_on_timeout=True, socket_connect_timeout=9999, socket_timeout=9999)
            self.redis.keys()
        except:
            print('cannot connect to redis server.')
            exit()
    def close(self):
        self.redis.close()

    def recv_command(self, cmd):
        status = self.redis.get(f'device_{self.device_id}_{cmd}')
        if status is not None:
            return status.decode('utf-8')
        return None

    def update_command(self, cmd, status):
        self.redis.set(f'device_{self.device_id}_{cmd}', status)
    
    def send_log(self, cmd, level, log):
        msg = f'{level}: {log}'
        self.redis.set(f'device_{self.device_id}_{cmd}_log', msg)
    
    def clear_log(self, cmd):
        self.redis.delete(f'device_{self.device_id}_{cmd}_log')

    def recv_dir_name(self):
        dir_name = self.redis.get(f'dir_name')
        if dir_name is None or dir_name == b'':
            return ""
        return dir_name.decode('utf-8')
    
    def send_system_status(self, system_status):
        system_status_pkl = pickle.dumps(system_status)
        self.redis.set(f'device_{self.device_id}_system_status', system_status_pkl)

    def send_data(self, data):
        self.redis.set(f'device_{self.device_id}_data', data)

    def get_master_time(self):
        time = self.redis.get('master_time')
        if time is None or time == b'':
            return None
        return time.decode('utf-8')

    def recv_resolution(self):
        resolution = self.redis.get('resolution')
        if resolution is None or resolution == b'':
            return None
        return resolution.decode('utf-8')
    
    def recv_fps(self):
        fps = self.redis.get('fps')
        if fps is None or fps == b'':
            return None
        return fps.decode('utf-8')
    
    def en_queue(self, queue_name, data):
        data_pkl = pickle.dumps(data)
        self.redis.rpush(f'device_{self.device_id}_{queue_name}', data_pkl)

    def clear_queue(self, queue_name):
        self.redis.delete(f'device_{self.device_id}_{queue_name}')

    def recv_preview_interval(self):
        preview_interval = self.redis.get('preview_interval')
        if preview_interval is None or preview_interval == b'':
            return 30
        return int(preview_interval.decode('utf-8'))
    
    def send_pressure_data(self, data, pressure_id):
        data_pkl = pickle.dumps(data)
        self.redis.set(f'device_pressure_{pressure_id}', data_pkl)

    
    def send_preview_image(self, img, i):
        img_pkl = pickle.dumps(img)
        self.redis.set(f'device_preview_{i}', img_pkl)

    def recv_do_save_ir(self):
        do_save_ir = self.redis.get('do_save_ir')
        if do_save_ir is None or do_save_ir == b'' or do_save_ir == b'0':
            return False
        return True
    
    def recv_do_save_origin_depth(self):
        do_save_origin_depth = self.redis.get('do_save_origin_depth')
        if do_save_origin_depth is None or do_save_origin_depth == b'' or do_save_origin_depth == b'0':
            return False
        return True

    def recv_do_save_aligned_depth(self):
        do_save_aligned_depth = self.redis.get('do_save_aligned_depth')
        if do_save_aligned_depth is None or do_save_aligned_depth == b'' or do_save_aligned_depth == b'0':
            return False
        return True
    
    def recv_do_del_src(self):
        do_del_src = self.redis.get('do_delete_source')
        if do_del_src is None or do_del_src == b'' or do_del_src == b'0':
            return False
        return True
    
    def recv_do_rectify_depth(self):
        do_rectify_depth = self.redis.get('do_rectify_depth')
        if do_rectify_depth is None or do_rectify_depth == b'' or do_rectify_depth == b'0':
            return False
        return True

