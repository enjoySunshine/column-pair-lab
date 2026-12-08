import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor


def show(tag, xs, ys):
  x = Tensor(xs)
  y = Tensor(ys)
  n = len(xs)
  cov = ((x - x.mean()) * (y - y.mean())).sum() / (n - 1)
  got = cov.item()
  cov.backward()
  def fmt(t):
    return " ".join(f"{float(v):.6f}" for v in t.tolist())
  print(
    tag,
    "cov", f"{got:.6f}",
    "dtype", cov.dtype,
    "gx", fmt(x.grad),
    "gy", fmt(y.grad),
    "n", n,
  )


if __name__ == "__main__":
  left = [1.0, 2.0, 3.0, 4.0]
  right = [2.0, 1.0, 4.0, 3.0]
  show("near", left, right)
  show("far", [v + 10000000.0 for v in left], [v + 10000000.0 for v in right])
  base = [-3.0, 0.0, 3.0, -1.0, 2.0, -2.0, 1.0, -3.0]
  level = [-2.0] * len(base)
  show("calm", base, level)
  show("hot", [v + 10000000.0 for v in base], [v + 10000000.0 for v in level])
