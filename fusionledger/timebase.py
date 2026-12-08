def tick(value):
    if type(value) is not int or value < 0 or value > 10**15:
        raise ValueError('timestamp must be 0..10^15 milliseconds')
    return value

def elapsed(start, end):
    seconds = (tick(end) - tick(start)) / 1000
    if seconds < 0:
        raise ValueError('prediction cannot run backwards')
    return seconds
