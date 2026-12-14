from functools import wraps

def log_function(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print("Function is starting...")
        result = func(*args, **kwargs)
        print("Function has finished!")
        return result
    return wrapper

@log_function
def calculate_total(a, b):
    """Calculate the sum of two numbers."""
    return a + b

print(calculate_total(10, 20))
print(calculate_total.__name__)
print(calculate_total.__doc__)