from .correction import correct
from .frame import Frame
from .gate import admitted
from .innovation import innovation
from .predict import predict

def assimilate(state, event, sensor, motion, threshold):
    predicted = predict(state, event.time, motion)
    info = innovation(predicted, event, sensor)
    accepted = admitted(info, threshold)
    posterior = correct(predicted, sensor, info) if accepted else predicted
    return Frame(event, predicted, posterior, info, accepted)
