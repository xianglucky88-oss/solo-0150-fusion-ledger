from .backstep import backstep

def smooth(revision):
    frames = revision.frames
    if not frames:
        return ()
    output = [frames[-1].posterior]
    for index in range(len(frames)-2, -1, -1):
        output.append(backstep(frames[index].posterior, frames[index+1].predicted, output[-1]))
    return tuple(reversed(output))
