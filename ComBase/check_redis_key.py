from lib_device.HyperParameter import REDIS_IP, REDIS_PORT
from lib_device.redis_helper import RedisHelper

redis_helper = RedisHelper(
    device_id=0,
    redis_ip=REDIS_IP,
    redis_port=REDIS_PORT,
    redis_password='jzhou32'
)

redis_helper.redis.set("123", 321)
print(redis_helper.redis.keys())
