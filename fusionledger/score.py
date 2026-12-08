from dataclasses import dataclass
from math import fsum, sqrt

@dataclass(frozen=True)
class Accuracy:
    rmse: float
    coverage: float
    matched: int

def score(bands, references):
    pairs = [(band, references[band.time]) for band in bands if band.time in references]
    if not pairs:
        raise ValueError('no shared timestamps')
    errors = [(band.center - ref)**2 for band, ref in pairs]
    covered = sum(band.low <= ref <= band.high for band, ref in pairs)
    return Accuracy(sqrt(fsum(errors)/len(pairs)), covered/len(pairs), len(pairs))
