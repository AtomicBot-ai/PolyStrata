"""Compare three float32 Strata-format dumps on the same forced token history."""
import itertools
import sys
import numpy as np


def read(path):
    with open(path, "rb") as f:
        vocab, n = np.fromfile(f, dtype="<i4", count=2)
        x = np.fromfile(f, dtype="<f4").reshape(n, vocab).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"nonfinite logits in {path}")
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


if __name__ == "__main__":
    for a, b in itertools.combinations(sys.argv[1:], 2):
        x, y = read(a), read(b)
        if x.shape != y.shape:
            raise ValueError((x.shape, y.shape))
        print(a, b)
        for i, (p, q) in enumerate(zip(x, y)):
            overlap = len(set(p.argsort()[-10:]) & set(q.argsort()[-10:]))
            print(i, p.argmax(), q.argmax(), overlap, float(np.exp(p) @ (p-q)))
