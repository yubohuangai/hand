import logging

def not_test_warning(func):
    def wrapper(*args, **kwargs):
        logging.warning(f"Warning: {func.__name__} is not a test function.")
        return func(*args, **kwargs)
    return wrapper

