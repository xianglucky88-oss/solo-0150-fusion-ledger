from .event import Measurement

def replace_events(current, edits, delete=()):
    proposed = dict(current)
    removed = set(delete)
    if not removed <= proposed.keys():
        raise ValueError('cannot remove an unknown observation')
    for key in removed:
        del proposed[key]
    seen = set()
    for event in edits:
        if not isinstance(event, Measurement):
            raise ValueError('journal updates must be Measurement records')
        if event.key in seen or event.key in removed:
            raise ValueError('observation appears twice in revision')
        seen.add(event.key)
        proposed[event.key] = event
    return proposed
