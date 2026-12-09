"""Joint trajectory + per-sensor fixed zero-bias filter.

The trajectory is the existing one-axis constant-velocity state
``(position, velocity)`` with the same transition and white-acceleration
process noise.  Every registered sensor additionally owns one constant scalar
bias ``b_s`` with its registered normal prior.  The augmented state is

    z = (position, velocity, b_{s_1}, ..., b_{s_k})

with a block-diagonal transition (the biases do not evolve) and independent
priors.  Measurements stay scalar and linear::

    y = position_gain * position + velocity_gain * velocity + b_s + noise

for a calibrated sensor (bias coefficient one), or without the bias term for a
calibration-free reference sensor.  The update is the exact scalar Gaussian
Kalman update with the Joseph covariance form, so the gate innovation
variance includes trajectory covariance, bias variance and all
trajectory/bias cross-covariances at the reading time.
"""
from dataclasses import dataclass
from math import isfinite

from .bias import BiasEstimate
from .frame import Frame
from .gate import admitted
from .innovation import Innovation
from .ordering import ordered
from .predict import predict
from .matrix2 import apply
from .state import State
from .timebase import elapsed
from .transition import transition
from .uncertainty import Covariance


@dataclass(frozen=True)
class BiasFilterState:
    """Filter belief carried between readings in a bias-aware session."""

    trajectory: State
    means: dict[str, float]
    variances: dict[str, float]
    cross: dict[str, tuple[float, float]]


def initial_bias_state(initial: State, specs: dict) -> BiasFilterState:
    # Prior biases are independent of each other and of the initial trajectory,
    # so every trajectory/bias cross-covariance starts at zero.
    return BiasFilterState(
        trajectory=initial,
        means={name: prior.estimate for name, prior in specs.items()},
        variances={name: prior.variance for name, prior in specs.items()},
        cross={name: (0.0, 0.0) for name in specs},
    )


def _matvec(matrix, vector):
    return tuple(sum(row[j] * vector[j] for j in range(len(vector))) for row in matrix)


def _dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def _bias_snapshot(sensor_name: str, state: BiasFilterState) -> BiasEstimate | None:
    if sensor_name not in state.means:
        return None
    return BiasEstimate(sensor_name, state.means[sensor_name], state.variances[sensor_name])


def assimilate_biased(state, event, sensor, specs, motion, threshold):
    """Process one reading through the joint augmented filter.

    Returns ``(Frame, next BiasFilterState)``.  A gated-out reading advances
    the prediction clock but leaves every estimate and covariance block at
    its predicted value, i.e. it supplies no estimation evidence.
    """
    predicted = predict(state.trajectory, event.time, motion)
    h = sensor.vector()

    names = tuple(specs)
    bias_index = {name: 2 + i for i, name in enumerate(names)}
    q = bias_index.get(event.sensor)
    calibrated = q is not None
    bias_coefficient = 1.0 if calibrated else 0.0

    delta = elapsed(state.trajectory.time, event.time)
    f = transition(delta)
    # Biases are constant; only the trajectory part propagates the cross blocks.
    cross_predicted = {name: apply(f, state.cross[name]) for name in names}

    position, velocity = predicted.vector()
    pxx = predicted.covariance.matrix()
    dimension = 2 + len(names)

    observation = [h[0], h[1]] + [0.0] * len(names)
    if calibrated:
        observation[q] = bias_coefficient

    mean = [position, velocity] + [state.means[name] for name in names]

    covariance = [[0.0] * dimension for _ in range(dimension)]
    covariance[0][0] = pxx[0][0]
    covariance[0][1] = pxx[0][1]
    covariance[1][0] = pxx[1][0]
    covariance[1][1] = pxx[1][1]
    for i, name in enumerate(names):
        index = 2 + i
        cross_x, cross_v = cross_predicted[name]
        covariance[0][index] = cross_x
        covariance[index][0] = cross_x
        covariance[1][index] = cross_v
        covariance[index][1] = cross_v
        covariance[index][index] = state.variances[name]

    projected = _matvec(covariance, observation)
    innovation_variance = _dot(observation, projected) + sensor.variance
    residual = event.value - _dot(observation, mean)
    if not (isfinite(residual) and isfinite(innovation_variance)) or innovation_variance <= 0:
        raise ValueError('innovation outside numerical range')

    info = Innovation(residual, innovation_variance, (projected[0], projected[1]))
    accepted = admitted(info, threshold)

    if not accepted:
        carried = BiasFilterState(
            trajectory=predicted,
            means=dict(state.means),
            variances=dict(state.variances),
            cross=cross_predicted,
        )
        frame = Frame(event, predicted, predicted, info, False,
                      _bias_snapshot(event.sensor, carried))
        return frame, carried

    gain = [projected[i] / innovation_variance for i in range(dimension)]
    updated_mean = [mean[i] + gain[i] * residual for i in range(dimension)]

    # Joseph form: P+ = (I - K H) P (I - K H)^T + R K K^T.
    identity_minus_kh = [
        [(1.0 if i == j else 0.0) - gain[i] * observation[j]
         for j in range(dimension)]
        for i in range(dimension)
    ]
    protected = [
        [sum(identity_minus_kh[i][k] * covariance[k][j] for k in range(dimension))
         for j in range(dimension)]
        for i in range(dimension)
    ]
    updated_covariance = [
        [sum(protected[i][k] * identity_minus_kh[j][k] for k in range(dimension))
         + sensor.variance * gain[i] * gain[j]
         for j in range(dimension)]
        for i in range(dimension)
    ]

    trajectory_covariance = Covariance.symmetric((
        (updated_covariance[0][0], updated_covariance[0][1]),
        (updated_covariance[1][0], updated_covariance[1][1]),
    ))
    posterior = State(event.time, updated_mean[0], updated_mean[1], trajectory_covariance)

    updated_means = {name: updated_mean[2 + i] for i, name in enumerate(names)}
    updated_variances = {
        name: updated_covariance[2 + i][2 + i] for i, name in enumerate(names)
    }
    updated_cross = {
        name: (updated_covariance[0][2 + i], updated_covariance[1][2 + i])
        for i, name in enumerate(names)
    }
    next_state = BiasFilterState(posterior, updated_means, updated_variances, updated_cross)

    bias_estimate = _bias_snapshot(event.sensor, next_state)
    frame = Frame(event, predicted, posterior, info, True, bias_estimate)
    return frame, next_state


def replay_biased(initial, events, sensors, motion, threshold, specs):
    frames = []
    bias_state = initial_bias_state(initial, specs)
    for event in ordered(events, sensors, initial.time):
        frame, bias_state = assimilate_biased(
            bias_state, event, sensors[event.sensor], specs, motion, threshold)
        frames.append(frame)
    return tuple(frames)
