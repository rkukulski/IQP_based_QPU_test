"""
S4 - przeciwnik maksymalnej entropii rzedu k (model typu Isinga z oddzialywaniami do k kubitow) + MCMC.

    q(x) ~ exp( sum_{w=1..kmax} c_w F_w(|x|) + sum_{1 <= |A| <= k} J_A s_A ),   s_A = prod_{j in A} (-1)^{x_j},
F_w - srednie parzystosci wagi w (jak w S2). Czesc zbiorcza c dopasowana do srednich <Z_S> wag 1..kmax
(domyslnie kmax = m), sprzezenia J_A (o zerowej sredniej w kazdej wadze) do kazdego korelatora <Z_A> wag 1..k.
order = k: 1 - same pola, 2 - pola i pary (domyslnie), 3 - takze trojki itd.; pamiec i czas rosna jak n^k.
Parametry uczone stochastycznie na rownoleglych lancuchach Markowa, losowanie dynamika Glaubera z przerzedzaniem;
kolejne wiersze pliku pochodza z roznych lancuchow.

Reprezentacja: J[0] = pola (n,), J[r-1] (r >= 2) to pelny symetryczny tensor (n,)*r z zerami tam, gdzie indeksy
sie powtarzaja; wklad wagi r do wykladnika to (1/r!) sum_{i_1..i_r} J_r[i_1..i_r] s_{i_1}...s_{i_r}.

Uzycie: spoof_s4(n, N, angles, rng, out_path, order=k)
"""
import math
import time
from itertools import combinations, permutations, chain
import numpy as np

from common import parse_angles, zs_exact_many, one_two_body, m_of, write_samples
from spoofer_s2 import krawtchouk, solve_exchangeable, fixed_weight_bits, mean_correlators


# ----------------------------------------------------------------------------- tensory symetryczne
def _distinct_mask(n, r):
    """Maska (n,)*r: True tam, gdzie wszystkie indeksy sa rozne."""
    idx = np.indices((n,) * r, sparse=True)
    mask = np.ones((n,) * r, dtype=bool)
    for a in range(r):
        for b in range(a + 1, r):
            mask &= idx[a] != idx[b]
    return mask


def target_tensors(phi1, Phi2, order, T1, T2):
    """Dokladne <Z_A> dla wszystkich |A| <= max(order, 2): lista [T1 (n,), T2 (n,n), T3 (n,n,n), ...]."""
    n = phi1.size
    T = [T1, T2]
    for r in range(3, order + 1):
        cnt = math.comb(n, r)
        subs = np.fromiter(chain.from_iterable(combinations(range(n), r)), dtype=np.int64, count=cnt * r).reshape(cnt, r)
        vals = zs_exact_many(phi1, Phi2, subs)
        Tr = np.zeros((n,) * r)
        for perm in permutations(range(r)):
            Tr[tuple(subs[:, p] for p in perm)] = vals
        T.append(Tr)
    return T


def _kron_rows(x, a):
    """Wierszowa potega Kroneckera: (B, n) -> (B, n^a)."""
    out = x
    for _ in range(a - 1):
        out = (out[:, :, None] * x[:, None, :]).reshape(x.shape[0], -1)
    return out


def _moments(s, r, block=512):
    """E[s_{i_1} ... s_{i_r}] po wierszach s (lancuchach), jako pelny tensor (n,)*r."""
    M, n = s.shape
    a = (r + 1) // 2
    acc = np.zeros((n ** a, n ** (r - a)))
    for st in range(0, M, block):
        x = s[st:st + block]
        acc += _kron_rows(x, a).T @ _kron_rows(x, r - a)
    return (acc / M).reshape((n,) * r)


# ----------------------------------------------------------------------------- dynamika Glaubera
def _init_chains(M, n, P, rng):
    w = rng.choice(n + 1, size=M, p=P)
    s = np.asfortranarray(1.0 - 2.0 * fixed_weight_bits(w, n, rng), dtype=np.float32)
    return s, w.astype(np.int32)


def _field(s, J, i):
    """sum_{A zawiera i, |A| >= 2} J_A s_{A bez i} dla wszystkich lancuchow."""
    if len(J) < 2:
        return np.float32(0.0)
    M, n = s.shape
    h = s @ J[1][i]
    for r in range(3, len(J) + 1):
        Y = s @ J[r - 1][i].reshape(n, -1)
        for _ in range(r - 2):
            Y = np.einsum("mj,mjk->mk", s, Y.reshape(M, n, -1))
        h += Y[:, 0] / np.float32(math.factorial(r - 1))
    return h


def _sweep(s, w, dG, J, rng):
    """Jeden przebieg dynamiki Glaubera po wszystkich bitach w losowej kolejnosci; s: float32 (M, n) +-1."""
    M = s.shape[0]
    for i in rng.permutation(s.shape[1]):
        minus = s[:, i] < 0
        d = dG[w - minus] - 2.0 * (J[0][i] + _field(s, J, i))
        new_minus = rng.random(M, dtype=np.float32) < 0.5 + 0.5 * np.tanh(0.5 * d)
        s[:, i] = np.where(new_minus, np.float32(-1.0), np.float32(1.0))
        w += new_minus.astype(np.int32) - minus


def _dG(c, Fk):
    G = c @ Fk
    return (G[1:] - G[:-1]).astype(np.float32)


# ----------------------------------------------------------------------------- dopasowanie i losowanie
def fit_s4(n, F, T, tau, rng, chains=8192, iters=6000, avg_frac=0.4, verbose=False):
    """Dopasowanie (c, J); T - docelowe tensory korelatorow wag 1..k (k = len(T))."""
    kmax, order = len(tau), len(T)
    Fk = F[1:kmax + 1]
    masks = [None] + [_distinct_mask(n, r) for r in range(2, order + 1)]
    c, P = solve_exchangeable(n, F, tau)
    s, w = _init_chains(chains, n, P, rng)
    J = [np.zeros(n)] + [np.zeros((n,) * r) for r in range(2, order + 1)]
    dG, J32 = _dG(c, Fk), [x.astype(np.float32) for x in J]
    for _ in range(20):
        _sweep(s, w, dG, J32, rng)
    acc, nacc, start, t0 = None, 0, int((1 - avg_frac) * iters), time.time()
    for it in range(iters):
        lr = 0.03 / (1 + it / 300)
        _sweep(s, w, dG, J32, rng)
        fs = Fk[:, w]
        fbar = fs.mean(1)
        ev, U = np.linalg.eigh(np.atleast_2d(np.cov(fs)))
        ev = np.maximum(ev, 1e-3 * max(ev.max(), 1e-300))
        c = c + 0.15 / (1 + it / 600) * (U @ ((U.T @ (tau - fbar)) / ev))
        s64 = s.astype(np.float64)
        m1 = s64.mean(0)
        m2 = s64.T @ s64 / chains
        g1 = T[0] - m1
        st = np.linalg.solve(m2 - np.outer(m1, m1) + 1e-3 * np.eye(n), g1)
        J[0] += 0.1 / (1 + it / 1500) * (st - st.mean())
        rms = [np.sqrt(np.mean(g1 ** 2))]
        for r in range(2, order + 1):
            mk = masks[r - 1]
            g = (T[r - 1] - (m2 if r == 2 else _moments(s, r))) * mk
            rms.append(np.sqrt(np.mean(g[mk] ** 2)))
            if r <= kmax:  # jednorodna czesc J_r jest rownowazna c_r, wiec ja usuwamy
                g = (g - g[mk].mean()) * mk
            J[r - 1] += max(lr, 0.008) * g
        dG, J32 = _dG(c, Fk), [x.astype(np.float32) for x in J]
        if it >= start:
            cur = [c.copy()] + [x.copy() for x in J]
            acc = cur if acc is None else [x + y for x, y in zip(acc, cur)]
            nacc += 1
        if verbose and (it + 1) % 1000 == 0:
            print(f"  S4 {it + 1}/{iters}: blad srednich {np.max(np.abs(tau - fbar)):.4f}, rms korelatorow wag 1..{order}: "
                  + ", ".join(f"{e:.4f}" for e in rms) + f"  [{time.time() - t0:.0f} s]", flush=True)
    avg = [x / nacc for x in acc]
    return dict(c=avg[0], J=avg[1:], P=P)


def _sample(size, rng, n, P, dG, J, chains, burn, thin):
    """size lancuchow z M = min(chains, size) lancuchow Markowa: burn przebiegow rozgrzewki, potem probka co thin."""
    M = int(min(chains, size))
    s, w = _init_chains(M, n, P, rng)
    for _ in range(burn):
        _sweep(s, w, dG, J, rng)
    out = np.empty((size, n), dtype=np.uint8)
    for pos in range(0, size, M):
        for _ in range(thin):
            _sweep(s, w, dG, J, rng)
        take = min(M, size - pos)
        out[pos:pos + take] = s[:take] < 0
    return out


def spoof_s4(n, N, angles, rng, out_path, order=2, kmax=None, n_sets=4000, fit_chains=8192, fit_iters=6000,
             chains=2048, thin=8, burn=100, chunk=1 << 21, verbose=False):
    """Zapisuje N lancuchow przeciwnika S4 rzedu `order` do out_path.
       kmax - najwyzsza waga srednich dopasowywanych zbiorczo (domyslnie m); thin - liczba przebiegow miedzy
       kolejnymi probkami z jednego lancucha; chains - liczba lancuchow przy losowaniu."""
    order = int(order)
    phi1, Phi2 = parse_angles(n, angles)
    kmax = m_of(n) if kmax is None else kmax
    T1, T2 = one_two_body(phi1, Phi2)
    T = target_tensors(phi1, Phi2, order, T1, T2)
    tau = mean_correlators(phi1, Phi2, kmax, rng, n_sets, T1, T2)
    for r in range(3, min(order, kmax) + 1):  # srednie wag dopasowywanych indywidualnie - dokladnie
        tau[r - 1] = T[r - 1][_distinct_mask(n, r)].mean()
    F = krawtchouk(n, kmax)
    fit = fit_s4(n, F, T[:order], tau, rng, fit_chains, fit_iters, verbose=verbose)
    dG, J = _dG(fit["c"], F[1:kmax + 1]), [x.astype(np.float32) for x in fit["J"]]
    write_samples(out_path, N, n, lambda size: _sample(size, rng, n, fit["P"], dG, J, chains, burn, thin), chunk)
