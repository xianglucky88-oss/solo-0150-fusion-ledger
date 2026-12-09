from .event import Measurement, Reset

# Handover resets take effect before ordinary readings sharing their instant,
# so same-time measurements reflect the post-reset device.
_KIND_ORDER = {Reset: 0, Measurement: 1}


def ordered(events, sensors, start):
    reset_times = set()
    for event in events:
        if event.time < start:
            raise ValueError('event precedes initial state')
        if isinstance(event, Measurement):
            if event.sensor not in sensors:
                raise ValueError('event has unknown sensor')
        elif isinstance(event, Reset):
            if event.time in reset_times:
                raise ValueError('at most one valid reset per timestamp')
            reset_times.add(event.time)
        else:
            raise ValueError('unknown ledger event')
    return tuple(sorted(
        events,
        key=lambda event: (
            event.time,
            _KIND_ORDER[type(event)],
            sensors[event.sensor].priority if isinstance(event, Measurement) else 0,
            event.key,
        ),
    ))
