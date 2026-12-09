from .frame import Frame

def compare_revisions(before, after):
    previous = {frame.event.key: frame for frame in before.frames if isinstance(frame, Frame)}
    updated = {frame.event.key: frame for frame in after.frames if isinstance(frame, Frame)}
    return tuple(key for key in sorted(previous.keys() | updated.keys())
                 if previous.get(key) != updated.get(key))
