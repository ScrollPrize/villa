"""Common utilities for operator and study."""

import hashlib
import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(x):
    return sha(np.ascontiguousarray(x).view("u1"))
