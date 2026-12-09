from .event import Event


def replace_events(current, edits, delete=()):
    proposed = dict(current)
    removed = set(delete)
    if not removed <= proposed.keys():
        raise ValueError('cannot remove an unknown observation')
    for key in removed:
        del proposed[key]
    seen = set()
    for event in edits:
        if not isinstance(event, Event):
            raise ValueError('revision entries must be measurements or resets')
        if event.key in seen or event.key in removed:
            raise ValueError('observation appears twice in revision')
        seen.add(event.key)
        proposed[event.key] = event
    return proposed
