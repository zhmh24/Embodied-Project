"""Lab adapter. Only the first five normalized channels are angular."""
import numpy as np

SINGLE_LIMITS_DEG = np.full((6, 2), np.nan)


def bind_limits(limits):
    values = np.asarray(limits, dtype=float)
    if (values.shape != (6, 2) or not np.isfinite(values).all()
            or np.any(values[:, 0] >= values[:, 1])):
        raise ValueError('Invalid SINGLE_LIMITS_DEG in student.policy')
    SINGLE_LIMITS_DEG[:] = values


def _pair(q, scale):
    q, scale = np.asarray(q, dtype=float), np.asarray(scale, dtype=float)
    if (q.shape != (6,) or scale.shape != (6,) or not np.isfinite(q).all()
            or not np.isfinite(scale).all() or np.any(scale <= 0) or scale[5] != 1):
        raise ValueError('Expected six finite joints and positive right-arm scales with jaw scale 1')
    return q, scale


def normalized_to_degrees(q, scale):
    q, scale = _pair(q, scale)
    return q * scale


def degrees_to_normalized(q, scale):
    q, scale = _pair(q, scale)
    return q / scale
