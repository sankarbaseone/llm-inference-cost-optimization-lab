# Helper to define scenarios

def get_static_batches(min_batch=1, max_batch=32):
    return [2**i for i in range(10) if 2**i <= max_batch]

def get_continuous_rates(min_rate=1.0, max_rate=20.0):
    rates = []
    r = min_rate
    while r <= max_rate:
        rates.append(r)
        r += 5.0
    return rates
