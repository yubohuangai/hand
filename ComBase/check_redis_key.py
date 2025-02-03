from lib_device.redis_helper import RedisHelper

redis_helper = RedisHelper(
    device_id=0,
    redis_ip='142.244.62.123',
    redis_port=6379,
    redis_password='jzhou32'

)


print(redis_helper.redis.keys())
