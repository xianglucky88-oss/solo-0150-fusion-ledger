from .inspection import Confirmation


def replace_confirmations(current, edits, delete=()):
    proposed = dict(current)
    removed = set(delete)
    if not removed <= proposed.keys():
        raise ValueError('cannot remove an unknown confirmation')
    for key in removed:
        del proposed[key]
    seen = set()
    for record in edits:
        if not isinstance(record, Confirmation):
            raise ValueError('inspection evidence must be a Confirmation')
        if record.key in seen or record.key in removed:
            raise ValueError('confirmation appears twice in revision')
        seen.add(record.key)
        proposed[record.key] = record
    return proposed


def validate_confirmations(confirmations, inspection):
    """Cumulative statements must match a scheduled inspection and stay monotone."""
    if inspection is None:
        if confirmations:
            raise ValueError('session has no inspection schedule')
        return ()
    scheduled = set(inspection.times)
    by_time = {}
    for record in confirmations:
        if record.time not in scheduled:
            raise ValueError('confirmation time is not an inspection')
        if record.time in by_time:
            raise ValueError('two confirmations target the same inspection')
        by_time[record.time] = record
    ordered = tuple(by_time[time] for time in inspection.times if time in by_time)
    ever_crossed = False
    for record in ordered:
        if ever_crossed and not record.crossed:
            raise ValueError('cumulative confirmations contradict the crossing history')
        ever_crossed = ever_crossed or record.crossed
    return ordered
