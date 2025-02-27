import redis

ip = '142.244.62.123'
port = 6379
password = 'jzhou32'

r = redis.Redis(host=ip, port=port, password=password)

y = r.get('do_save_ir').decode('utf-8')
print(y)
print(type(y))



