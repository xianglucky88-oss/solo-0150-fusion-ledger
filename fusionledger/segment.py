"""Continuous time-window replay for long sessions.

Each job reads only the raw records of its own window and reports back the
frames it produced.  The ledger stitches the reports; the resulting revision
is identical to replaying the whole session in one pass, whether a handover
reset falls inside a segment or exactly on a handover boundary.
"""
from dataclasses import dataclass
from .event import Reset
from .frame import Frame, ResetFrame
from .ordering import ordered
from .predict import predict
from .replay import step
from .revision import Revision
from .state import State


@dataclass(frozen=True)
class SegmentReport:
    boundary: State
    frames: tuple[Frame | ResetFrame, ...]


def replay_segment(initial, events, sensors, motion, threshold, *, start, end):
    """Replay only records with ``start <= time < end`` from one raw window."""
    if end < start:
        raise ValueError('segment window ends before it starts')
    window = tuple(event for event in events if start <= event.time < end)
    ordered(window, sensors, initial.time)
    frames = []
    state = initial
    for event in ordered(window, sensors, initial.time):
        frame = step(state, event, sensors, motion, threshold)
        frames.append(frame)
        state = frame.posterior
    return SegmentReport(state, tuple(frames))


def merge_reports(initial, reports, motion, *, number=1):
    """Stitch per-segment reports into one immutable revision.

    Segments meet when each report's first frame equals the deterministic
    propagation of the previous report's boundary, so concatenated frames
    reproduce a single-pass replay.  Resets scheduled after the last ordinary
    reading are held in ``Revision.schedule`` instead of advancing the tip.
    """
    frames = []
    boundary = initial
    reset_times = set()
    for report in reports:
        if report.frames:
            expected = predict(boundary, report.frames[0].predicted.time, motion)
            if expected != report.frames[0].predicted:
                raise ValueError('segment reports do not meet on a continuous state')
        frames.extend(report.frames)
        boundary = report.boundary
    for frame in frames:
        if isinstance(frame.event, Reset):
            if frame.event.time in reset_times:
                raise ValueError('at most one valid reset per timestamp')
            reset_times.add(frame.event.time)

    last_measurement = -1
    for index, frame in enumerate(frames):
        if isinstance(frame, Frame):
            last_measurement = index
    observed = tuple(frames[:last_measurement + 1])
    scheduled = tuple(frame for frame in frames[last_measurement + 1:]
                      if isinstance(frame, ResetFrame))
    tip = observed[-1].posterior if observed else initial
    for frame in scheduled:
        if frame.event.time <= tip.time:
            raise ValueError('scheduled reset must follow the observed tip')
    return Revision(number, observed, initial, scheduled)
