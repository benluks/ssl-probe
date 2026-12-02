"""Bounded reproducible frame sampling for descriptive target statistics."""

import numpy as np


class QuantileSample:
    """Uniform frame sample from the smallest independent random priorities."""

    def __init__(self, size, seed):
        self.size = size
        self.rng = np.random.default_rng(seed)
        self._keys = np.empty(2 * size)
        self._values = np.empty((2 * size, 2))
        self.count = 0
        self.threshold = 1.0

    @property
    def keys(self):
        return self._keys[: self.count]

    @property
    def values(self):
        return self._values[: self.count]

    def update(self, values):
        keys = self.rng.random(len(values))
        keep = keys < self.threshold
        keys, values = keys[keep], values[keep]
        offset = 0
        while offset < len(keys):
            count = min(len(keys) - offset, len(self._keys) - self.count)
            self._keys[self.count : self.count + count] = keys[offset : offset + count]
            self._values[self.count : self.count + count] = values[offset : offset + count]
            self.count += count
            offset += count
            if self.count == len(self._keys):
                self.trim()

    def trim(self):
        if self.count > self.size:
            chosen = np.argpartition(self.keys, self.size - 1)[: self.size]
            self._keys[: self.size] = self._keys[chosen]
            self._values[: self.size] = self._values[chosen]
            self.count = self.size
        if self.count == self.size:
            self.threshold = self.keys.max()
