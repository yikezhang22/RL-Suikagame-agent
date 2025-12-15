import base64
import math
import datetime

class PRNG:
    """
    Custom pseudo-random number generator based on squaring modulo a large number.
    """
    def __init__(self):
        self.s = 1234
        self.p = 999_979
        self.q = 999_983
        self.m = self.p * self.q

    def _hash(self, x: any) -> int:
        """Convert input to a large integer hash using base64 encoding."""
        y = base64.encodebytes(str(x).encode("utf-8"))
        z = 0
        for i, v in enumerate(y):
            z += v * (128 ** i)
        return z

    def seed(self, seed: any = None) -> None:
        """
        Initialize generator state with a given seed (default: current datetime).
        Runs a few warm-up steps to decorrelate initial state.
        """
        if seed is None:
            seed = datetime.datetime.now()
        y, z = 0, 0
        while y % self.p == 0 or y % self.q == 0 or y in (0, 1):
            y = (self._hash(seed) + z) % self.m
            z += 1
        self.s = y
        for _ in range(10):
            self.next()

    def next(self) -> float:
        """Generate next random number in [0, 1)."""
        self.s = (self.s * self.s) % self.m
        return self.s / self.m

    def random(self, l: float = 0, r: float = 1) -> float:
        """Random float in [l, r)."""
        return self.next() * (r - l) + l

    def randint(self, l: int = 0, r: int = 2) -> int:
        """Random integer in [l, r] inclusive."""
        return int(math.ceil(self.random(l, r)))

    def randsign(self) -> int:
        """Randomly return -1 or 1."""
        return -1 if self.random() > 0.5 else 1