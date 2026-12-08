def ordered(events, sensors, start):
    for event in events:
        if event.time < start or event.sensor not in sensors:
            raise ValueError('event precedes initial state or has unknown sensor')
    return sorted(events, key=lambda event: (event.time, sensors[event.sensor].priority, event.key))
