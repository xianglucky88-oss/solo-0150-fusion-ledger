def compare_revisions(before, after):
    previous = {frame.event.key: frame for frame in before.frames}
    updated = {frame.event.key: frame for frame in after.frames}
    for frame in before.schedule:
        previous.setdefault(frame.event.key, frame)
    for frame in after.schedule:
        updated.setdefault(frame.event.key, frame)
    return tuple(key for key in sorted(previous.keys() | updated.keys())
                 if previous.get(key) != updated.get(key))
