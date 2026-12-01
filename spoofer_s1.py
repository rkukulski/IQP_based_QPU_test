"""
S1 - niekoherentny przeciwnik.

Kazda bramka g (R_Z(theta_j) albo R_ZZ(theta_jl)) jest zastapiona losowym przerzuceniem jej bitow z
prawdopodobienstwem sin^2(theta_g / 2), niezaleznie dla kazdej bramki i kazdej probki, wiec
    <Z_S>_S1 = prod_{g nieparzyscie przecinajace S} cos(theta_g).

Uzycie: spoof_s1(n, N, angles, rng, out_path)
"""
import math
import numpy as np

from common import write_samples


def gate_qubits(n):
    """Kubity bramek w kolejnosci katow; q2 = -1 dla bramek jednokubitowych."""
    iu = np.triu_indices(n, 1)
    q1 = np.concatenate([np.arange(n), iu[0]]).astype(np.int64)
    q2 = np.concatenate([np.full(n, -1), iu[1]]).astype(np.int64)
    return q1, q2


def apply_gate_flips(bits, q1, q2, probs, rng):
    """Bramka g z prawdopodobienstwem probs[g] neguje bit q1[g] (i q2[g], jesli >= 0); bits (B, n) zmieniane w miejscu.
       Wiersze z przerzuceniem losowane przez odstepy geometryczne, wiec koszt ~ liczba przerzucen."""
    B = bits.shape[0]
    for g in np.nonzero(probs > 0)[0]:
        p = float(probs[g])
        m = int(B * p + 6.0 * math.sqrt(B * p + 1.0) + 16)
        pos = np.cumsum(rng.geometric(p, size=m)) - 1
        while pos[-1] < B:
            pos = np.concatenate([pos, pos[-1] + np.cumsum(rng.geometric(p, size=m))])
        rows = pos[pos < B]
        bits[rows, q1[g]] ^= 1
        if q2[g] >= 0:
            bits[rows, q2[g]] ^= 1
    return bits


def spoof_s1(n, N, angles, rng, out_path, chunk=1 << 20):
    """Zapisuje N lancuchow przeciwnika S1 do out_path."""
    q1, q2 = gate_qubits(n)
    probs = np.sin(np.asarray(angles, dtype=np.float64) / 2) ** 2
    write_samples(out_path, N, n,
                  lambda size: apply_gate_flips(np.zeros((size, n), dtype=np.uint8, order="F"), q1, q2, probs, rng),
                  chunk)
