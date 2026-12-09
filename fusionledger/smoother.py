from .backstep import backstep
from .frame import Frame

def smooth(revision):
    frames = tuple(frame for frame in revision.frames if isinstance(frame, Frame))
    if not frames:
        return ()
    output = [frames[-1].posterior]
    for index in range(len(frames)-2, -1, -1):
        output.append(backstep(frames[index].posterior, frames[index+1].predicted, output[-1]))
    return tuple(reversed(output))
