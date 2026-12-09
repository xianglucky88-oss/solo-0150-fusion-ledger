"""Pre-acceptance review of an ordinary reading.

The duty officer can inspect, for each measurement in a published revision,
the mean and standard deviation of the reading that was predicted *before*
the gate decision, together with the adoption conclusion.  Predictions fold
in every earlier measurement and every cumulative confirmation with a
strictly earlier timestamp, so late evidence changes the review on replay.
"""
from dataclasses import dataclass
from math import sqrt

from .frame import Frame
from .innovation import innovation
from .predict import predict
from .vector2 import dot


@dataclass(frozen=True)
class AdmissionReview:
    key: str
    time: int
    expected_mean: float
    expected_std: float
    observed: float
    accepted: bool


def review_frame(frame, sensor):
    if not isinstance(frame, Frame):
        raise ValueError('review is only defined for measurement frames')
    predicted_measurement = dot(sensor.vector(), frame.predicted.vector())
    return AdmissionReview(frame.event.key, frame.event.time,
                           predicted_measurement, sqrt(frame.info.variance),
                           frame.event.value, frame.accepted)


def admission_reviews(revision, sensors):
    registry = {sensor.name: sensor for sensor in sensors}
    return tuple(review_frame(frame, registry[frame.event.sensor])
                 for frame in revision.measurement_frames)


def admission_review(revision, sensors, key):
    for record in admission_reviews(revision, sensors):
        if record.key == key:
            return record
    raise KeyError('unknown observation key')


def expected_reading(revision, motion, sensors, event):
    """Predict a reading without adopting it, using strictly earlier evidence."""
    registry = {sensor.name: sensor for sensor in sensors}
    if event.sensor not in registry:
        raise ValueError('unknown sensor')
    state = revision.initial
    for frame in revision.frames:
        if frame.time >= event.time:
            break
        state = frame.posterior
    predicted = predict(state, event.time, motion)
    info = innovation(predicted, event, registry[event.sensor])
    return AdmissionReview(event.key, event.time,
                           dot(registry[event.sensor].vector(), predicted.vector()),
                           sqrt(info.variance), event.value, False)
