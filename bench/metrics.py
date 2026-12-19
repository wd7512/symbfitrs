"""Loss comparison shared with the engineering gate (absolute ceiling when R=0)."""

import math


def reaches(loss, reference, atol, rtol):
    return (
        loss is not None
        and math.isfinite(loss)
        and math.isfinite(reference)
        and loss - reference <= max(atol, rtol * abs(reference))
    )
