"""
S5 - S3 z przechyleniem wykladniczym (minimalna entropia wzgledna do S3).

    q(x) ~ q_S3(x) * exp( sum_{w=1..kmax} c_w F_w(|x|) + sum_i b_i s_i + 1/2 sum_{i != j} J_ij s_i s_j ),  s_i = (-1)^{x_i}
Rozklad najblizszy S3 w sensie entropii wzglednej, ktory spelnia te same warunki co S4 rzedu 2: wszystkie
korelatory wag 1 i 2 oraz srednie korelatory wag 1..kmax.
  * dopasowanie: paczki B probek S3 z samonormalizowanymi wagami istotnosci w(x), aproksymacja stochastyczna;
  * losowanie: z kazdej paczki B probek S3 wybieramy B/ratio probek z prawdopodobienstwami ~ w(x)
    (losowanie systematyczne, "sampling-importance-resampling"), potem mieszamy kolejnosc.
Wagi maja ciezkie ogony, wiec czesc lancuchow powtarza sie w obrebie paczki.

Uzycie: spoof_s5(n, N, angles, rng, out_path)
"""
import time
import numpy as np

from common import parse_angles, one_two_body, m_of, write_samples
from spoofer_s2 import krawtchouk, mean_correlators
from spoofer_s3 import s3_setup, s3_base_bits


def _log_tilt(bits, G, b, J, block=1 << 16):
    """log w(x) dla wierszy bits (uint8 0/1)."""
    out = np.empty(bits.shape[0])
    for a in range(0, bits.shape[0], block):
        x = bits[a:a + block]
        s = 1.0 - 2.0 * x.astype(np.float32)
        out[a:a + x.shape[0]] = (G[x.sum(1, dtype=np.int64)] + s @ b
                                 + 0.5 * np.einsum("ij,ij->i", s @ J, s, dtype=np.float64))
    return out


def fit_s5(n, F, T1, T2, tau, base, rng, iters=800, batch=100000, avg_frac=0.5, verbose=False):
    """Dopasowanie (c, b, J) na paczkach `batch` probek S3 z samonormalizowanymi wagami istotnosci."""
    kmax = len(tau)
    Fk = F[1:kmax + 1]
    off = ~np.eye(n, dtype=bool)
    c, b, J = np.zeros(kmax), np.zeros(n), np.zeros((n, n))
    acc, nacc, start, t0 = None, 0, int((1 - avg_frac) * iters), time.time()
    ess_hist = []
    for it in range(iters):
        bits = s3_base_bits(batch, rng, **base)
        s = 1.0 - 2.0 * bits.astype(np.float32)
        wc = bits.sum(1, dtype=np.int64)
        lw = (c @ Fk)[wc] + s @ b.astype(np.float32) + 0.5 * np.einsum("ij,ij->i", s @ J.astype(np.float32), s,
                                                                       dtype=np.float64)
        wt = np.exp(lw - lw.max())
        wt /= wt.sum()
        ess_hist.append(1.0 / np.sum(wt * wt) / batch)
        damp = min(1.0, ess_hist[-1] / max(float(np.median(ess_hist[-50:])), 1e-12))  # tlumi paczki zdominowane przez kilka probek
        fs = Fk[:, wc]
        fbar = fs @ wt
        fc = fs - fbar[:, None]
        ev, U = np.linalg.eigh((fc * wt) @ fc.T)
        ev = np.maximum(ev, 1e-3 * max(ev.max(), 1e-300))
        c = c + damp * 0.3 / (1 + it / 200) * (U @ ((U.T @ (tau - fbar)) / ev))
        s64 = s.astype(np.float64)
        m1 = wt @ s64
        m2 = (s64 * wt[:, None]).T @ s64
        g1 = T1 - m1
        g2 = (T2 - m2) * off
        st = np.linalg.solve(m2 - np.outer(m1, m1) + 1e-3 * np.eye(n), g1)
        b += damp * 0.3 / (1 + it / 200) * (st - st.mean())
        J += damp * max(0.08 / (1 + it / 100), 0.004) * (g2 - g2[off].mean()) * off
        if it >= start:
            cur = (c.copy(), b.copy(), J.copy())
            acc = cur if acc is None else tuple(x + y for x, y in zip(acc, cur))
            nacc += 1
        if verbose and (it + 1) % 100 == 0:
            print(f"  S5 {it + 1}/{iters}: blad srednich {np.max(np.abs(tau - fbar)):.4f}, "
                  f"rms wag 1 {np.sqrt(np.mean(g1 ** 2)):.4f}, wag 2 {np.sqrt(np.mean(g2[off] ** 2)):.4f}, "
                  f"ESS {np.mean(ess_hist[-100:]):.3f}  [{time.time() - t0:.0f} s]", flush=True)
    c, b, J = (x / nacc for x in acc)
    return dict(c=c, b=b, J=J)


def _sample(size, rng, base, G, b, J, batch, ratio):
    """size lancuchow: z kazdej paczki `batch` probek S3 R = batch/ratio probek losowanych systematycznie ~ w(x)."""
    R = max(1, int(round(batch / ratio)))
    out = np.empty((size, base["n"]), dtype=np.uint8)
    pos = 0
    while pos < size:
        bits = np.ascontiguousarray(s3_base_bits(batch, rng, **base))
        lw = _log_tilt(bits, G, b, J)
        w = np.exp(lw - lw.max())
        cdf = np.cumsum(w / w.sum())
        cdf[-1] = 1.0
        idx = np.minimum(np.searchsorted(cdf, (np.arange(R) + rng.random()) / R, side="right"), batch - 1)
        take = min(R, size - pos)
        out[pos:pos + take] = bits[rng.permutation(idx)[:take]]
        pos += take
    return out[rng.permutation(size)]


def spoof_s5(n, N, angles, rng, out_path, kmax=None, n_sets=4000, fit_iters=800, fit_batch=100000, ratio=10,
             chunk=1 << 20, verbose=False):
    """Zapisuje N lancuchow przeciwnika S5 do out_path.
       fit_batch - wielkosc paczki B (ta sama przy dopasowaniu i losowaniu); ratio - ile probek S3 przypada na
       jedna probke wyjsciowa (wiecej - mniej powtorzen, dluzej)."""
    phi1, Phi2 = parse_angles(n, angles)
    kmax = m_of(n) if kmax is None else kmax
    T1, T2 = one_two_body(phi1, Phi2)
    tau = mean_correlators(phi1, Phi2, kmax, rng, n_sets, T1, T2)
    F = krawtchouk(n, kmax)
    base = s3_setup(n, angles)
    fit = fit_s5(n, F, T1, T2, tau, base, rng, fit_iters, fit_batch, verbose=verbose)
    G, b, J = fit["c"] @ F[1:kmax + 1], fit["b"].astype(np.float32), fit["J"].astype(np.float32)
    write_samples(out_path, N, n, lambda size: _sample(size, rng, base, G, b, J, fit_batch, ratio), chunk)
