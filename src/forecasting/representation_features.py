"""History-local, gain-robust controls; frozen specification in REPRESENTATION_ABLATION.md."""

import numpy as np


REPRESENTATIONS = ('absolute', 'relative_change', 'combined')
CHANNELS, LOG_FEATURES, BLOCK, PER_MINUTE, MINUTES = 22, 7, 1280, 12, 15
ABS_DIM, REL_DIM, CHANGE_DIM = 462, 330, 462
DIM = ABS_DIM + REL_DIM + CHANGE_DIM


def minute_summary(logs):
    """[minutes*12, C, F] -> [minutes, C*F*3]; each token uses only its minute."""
    x = np.asarray(logs, dtype=np.float64)
    if x.ndim != 3 or not len(x) or len(x) % PER_MINUTE or not np.isfinite(x).all():
        raise ValueError('Expected finite complete minutes of log features')
    x = x.reshape(-1, PER_MINUTE, *x.shape[1:])
    t = (np.arange(PER_MINUTE) + .5) / PER_MINUTE
    t -= t.mean()
    slope = np.sum(x * t[None, :, None, None], axis=1) / np.sum(t**2)
    return np.concatenate([x.mean(1).reshape(len(x), -1), x.std(1).reshape(len(x), -1),
                           slope.reshape(len(x), -1)], axis=-1).astype(np.float32)


def relative_and_change(logs):
    x = np.asarray(logs, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (CHANNELS, LOG_FEATURES):
        raise ValueError('Expected 22 channels and seven logged features')
    if not len(x) or len(x) % PER_MINUTE or not np.isfinite(x).all():
        raise ValueError('Expected finite complete minute histories')
    powers = x[..., 2:]
    maximum = powers.max(axis=-1, keepdims=True)
    normalizer = maximum + np.log(np.exp(powers-maximum).sum(axis=-1, keepdims=True))
    relative = powers-normalizer
    if not np.allclose(np.exp(relative).sum(-1), 1., atol=1e-12, rtol=0):
        raise ValueError('Relative bandpower does not sum to one')
    changes = x - x[:PER_MINUTE].mean(axis=0, keepdims=True)
    return minute_summary(relative), minute_summary(changes)


def extract_history(logs, phase, segment, record_index):
    if len(segment) != 3 or segment[0] != record_index:
        raise ValueError('Wrong record for history')
    _, start, end = segment
    if not 0 <= phase < BLOCK or start < phase or (start-phase) % BLOCK or (end-phase) % BLOCK:
        raise ValueError('History grid phase mismatch')
    a, b = (start-phase)//BLOCK, (end-phase)//BLOCK
    if b-a != MINUTES*PER_MINUTE or b > len(logs):
        raise ValueError('Incomplete 15-minute history')
    history = logs[a:b]
    if history.shape != (MINUTES*PER_MINUTE, CHANNELS, LOG_FEATURES) or not np.isfinite(history).all():
        raise ValueError('Invalid history log features')
    return history


def active_columns(name):
    if name not in REPRESENTATIONS:
        raise ValueError('Unknown representation')
    active = np.ones(DIM, dtype=bool)
    if name == 'absolute':
        active[ABS_DIM:] = False
    elif name == 'relative_change':
        active[:ABS_DIM] = False
    return active


def mask_features(combined, name):
    if combined.ndim != 3 or combined.shape[1:] != (MINUTES, DIM):
        raise ValueError('Unexpected combined feature geometry')
    values = np.array(combined, dtype=np.float32, copy=True)
    values[..., ~active_columns(name)] = 0
    return values
