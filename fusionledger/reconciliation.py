def compare_revisions(before, after):
    previous = {frame.event.key: frame for frame in before.frames}
    updated = {frame.event.key: frame for frame in after.frames}
    return tuple(key for key in sorted(previous.keys() | updated.keys())
                 if previous.get(key) != updated.get(key))
