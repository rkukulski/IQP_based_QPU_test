"""
S2 - przeciwnik znajacy tylko srednie.

Rozklad symetryczny (zalezny tylko od wagi Hamminga h = |x|) o maksymalnej entropii, w ktorym srednie
parzystosci wag w = 1..kmax rownaja sie srednim <Z_S> instancji:
    P(x) ~ exp( sum_w c_w F_w(|x|) ),   F_w(h) = srednia parzystosc wagi w dla lancucha o wadze h (Krawczuk).
Losuje wage h z P(h), a potem jednostajnie losowy lancuch o tej wadze. Funkcje krawtchouk, solve_exchangeable,
fixed_weight_bits i mean_correlators sa tez czescia S3, S4 i S5.

Uzycie: spoof_s2(n, N, angles, rng, out_path)
"""
import math
from itertools import combinations
import numpy as np

from common import parse_angles, zs_exact_many, one_two_body, m_of, write_samples


def mean_correlators(phi1, Phi2, kmax, rng, n_sets=4000, T1=None, T2=None):
    """Srednie <Z_S> po zbiorach wag 1..kmax: wagi 1 i 2 dokladnie, wyzsze z n_sets losowych zbiorow
       (albo ze wszystkich, gdy jest ich nie wiecej niz n_sets)."""
    n = phi1.size
    if T1 is None:
        T1, T2 = one_two_body(phi1, Phi2)
    tau = np.empty(kmax)
    tau[0] = T1.mean()
    if kmax >= 2:
        tau[1] = T2[np.triu_indices(n, 1)].mean()
    for k in range(3, kmax + 1):
        if math.comb(n, k) <= n_sets:
            sets = np.array(list(combinations(range(n), k)))
        else:
            sets = np.array([rng.choice(n, k, replace=False) for _ in range(n_sets)])
        tau[k - 1] = zs_exact_many(phi1, Phi2, sets).mean()
    return tau


def krawtchouk(n, kmax):
    """F[k, h] = srednia parzystosc po wszystkich zbiorach wagi k dla lancucha o wadze Hamminga h."""
    F = np.zeros((kmax + 1, n + 1))
    for k in range(kmax + 1):
        ck = math.comb(n, k)
        for h in range(n + 1):
            F[k, h] = sum((-1) ** j * math.comb(h, j) * math.comb(n - h, k - j) for j in range(0, min(k, h) + 1)) / ck
    return F


def solve_exchangeable(n, F, tau, tol=1e-10, maxit=1000):
    """Rozklad wagi o maksymalnej entropii: P(h) ~ C(n, h) exp(sum_k c_k F[k, h]) ze srednimi F[k] = tau[k].
       Newton na funkcji dualnej z wyszukiwaniem liniowym. Zwraca (c, P)."""
    K = len(tau)
    Fk = F[1:K + 1]
    logC = np.array([math.lgamma(n + 1) - math.lgamma(h + 1) - math.lgamma(n - h + 1) for h in range(n + 1)])
    c = np.zeros(K)

    def stats(c):
        lw = logC + c @ Fk
        mx = lw.max()
        P = np.exp(lw - mx)
        Z = P.sum()
        P /= Z
        mu = Fk @ P
        cov = (Fk * P) @ Fk.T - np.outer(mu, mu)
        return mx + math.log(Z) - c @ tau, P, mu, cov

    obj, P, mu, cov = stats(c)
    for _ in range(maxit):
        g = mu - tau
        if np.max(np.abs(g)) < tol:
            break
        try:
            step = np.linalg.solve(cov + 1e-12 * max(np.trace(cov), 1e-300) * np.eye(K), g)
        except np.linalg.LinAlgError:
            step = g
        if not np.all(np.isfinite(step)):
            break
        t, moved = 1.0, False
        while t > 1e-14:
            o2, P2, mu2, cov2 = stats(c - t * step)
            if np.isfinite(o2) and o2 <= obj - 1e-4 * t * (g @ step):
                c, obj, P, mu, cov = c - t * step, o2, P2, mu2, cov2
                moved = True
                break
            t /= 2
        if not moved:
            break
    return c, P


def fixed_weight_bits(weights, n, rng):
    """Dla kazdego wiersza jednostajnie losowy lancuch o zadanej wadze (algorytm selekcji Knutha); uint8 (B, n)."""
    B = weights.size
    bits = np.empty((B, n), dtype=np.uint8, order="F")
    left = weights.astype(np.int64).copy()
    for j in range(n):
        one = rng.random(B) * (n - j) < left
        bits[:, j] = one
        left -= one
    return bits


def spoof_s2(n, N, angles, rng, out_path, kmax=None, n_sets=4000, chunk=1 << 20):
    """Zapisuje N lancuchow przeciwnika S2 do out_path; kmax - najwyzsza dopasowywana waga (domyslnie m)."""
    phi1, Phi2 = parse_angles(n, angles)
    kmax = m_of(n) if kmax is None else kmax
    _, P = solve_exchangeable(n, krawtchouk(n, kmax), mean_correlators(phi1, Phi2, kmax, rng, n_sets))
    write_samples(out_path, N, n, lambda size: fixed_weight_bits(rng.choice(n + 1, size=size, p=P), n, rng), chunk)
