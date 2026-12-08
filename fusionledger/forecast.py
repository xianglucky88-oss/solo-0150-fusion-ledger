from .interval import interval
from .predict import predict

def forecast(revision, motion, times, sigma=1.96):
    return tuple(interval(predict(revision.latest, end, motion), sigma) for end in times)
