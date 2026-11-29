"""A stand-in for RAT's serve mode (``docs/dev/profile_3d/rat_bench.cpp``), for testing ``linalg.mlfmm`` without a
RAT build: the same pipe protocol, and the direct sum in place of the MLFMM, with RAT's 1 um mask.

    int64 ns, int64 nt, Xs (ns x 3), Xt (nt x 3)  ->  int64 0
    int64 1, Q (ns x 3)                            ->  nt x 3 doubles: sum_j Q_j / |x_i - y_j|, pairs within 1 um dropped
    int64 0                                        ->  the end

What it checks is the bookkeeping on our side (images, the scaling of F2, the sub-points of F3, the channels of F4):
a contract broken there is an O(1) error, which the direct sum shows as well as RAT does. It says nothing about
RAT's accuracy. Arguments are those of ``run_rat.sh`` and are ignored.
"""

import sys

import numpy as np

MASK = 1e-6


def main():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    ns, nt = np.frombuffer(inp.read(16), np.int64)
    Xs = np.frombuffer(inp.read(24 * ns), np.float64).reshape(ns, 3)
    Xt = np.frombuffer(inp.read(24 * nt), np.float64).reshape(nt, 3)
    d = np.linalg.norm(Xt[:, None, :] - Xs[None, :, :], axis=-1)
    with np.errstate(divide="ignore"):
        K = np.where(d < MASK, 0.0, 1.0 / d)
    out.write(np.int64(0).tobytes())
    out.flush()
    while True:
        cmd = inp.read(8)
        if len(cmd) != 8 or np.frombuffer(cmd, np.int64)[0] != 1:
            return
        Q = np.frombuffer(inp.read(24 * ns), np.float64).reshape(ns, 3)
        out.write(np.ascontiguousarray(K @ Q).tobytes())
        out.flush()


if __name__ == "__main__":
    main()
