"""
Classical spoofers for the IQP parity test (Z/ZZ IQP circuits, Gaussian angles).

Two spoofers are provided.  Both receive only the angle vector theta, run in
polynomial time, and write N bit strings to a file.

  S6  spoof_dg  - Dichotomised-Gaussian spoofer.
      Latent Gaussian g ~ N(mu, Sigma) in R^n, output bit x_j = [g_j > 0].
      (mu, Sigma) are fitted so that ALL weight-1 and weight-2 correlators
      <Z_j>, <Z_j Z_k> match their exact values (eq. 2 of the paper).
      Fitting: O(n^2) one-dimensional root findings.  Sampling: one GEMM,
      O(n^2) per bit string.  Deterministic fit, no Markov chains.

  S7  spoof_ar  - Correlator-matched autoregressive spoofer.
      Fully-visible sigmoid belief network with a collective (Hamming-weight)
      term,  P(x_t=1 | x_<t) = sigma( b_t + sum_{i<t} W_ti s_i + U_t[h_t] ),
      trained by stochastic moment matching so that its correlators agree with
      the exact <Z_S> on all subsets of weight 1, 2 and on a large random set
      of subsets of weight 3..m (exactly the weights the verifier tests).
      Exact ancestral sampling, O(n^2) per bit string, no mixing issues.

Common interface
----------------
    spoof_dg(n, N, theta, rng, out_path, ...)
    spoof_ar(n, N, theta, rng, out_path, ...)

    n        number of qubits
    N        number of bit strings to generate
    theta    numpy array of length n(n+1)/2:  theta_1..theta_n, then theta_jk (j<k)
             in row-major upper-triangular order (np.triu_indices(n, 1))
    rng      numpy.random.Generator (e.g. np.random.default_rng(seed))
    out_path output file

Output file format
------------------
A .npy file of dtype uint8 and shape (N, ceil(n/8)): each row is one bit
string packed little-endian, exactly as in common.py and the other spoofers:
np.packbits(bits, axis=1, bitorder='little'), i.e. qubit j -> bit j%8 of byte j//8.
Use  load_samples(out_path, n)  (or np.unpackbits(..., axis=1, bitorder='little')[:, :n]) to read
it back as an (N, n) 0/1 array.  Writing is done in chunks through a memmap, so
N = 128**3 (34 MB packed) does not need to fit in RAM.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri, expit
from scipy.stats import multivariate_normal

# ----------------------------------------------------------------------------
# exact parities  <Z_S>  (eq. 2 of the paper), vectorised over many subsets
# ----------------------------------------------------------------------------

def unpack_theta(theta: np.ndarray, n: int):
    """Return (theta_z (n,), Theta (n,n) symmetric with zero diagonal)."""
    tz = np.asarray(theta[:n], dtype=np.float64)
    M = np.zeros((n, n))
    M[np.triu_indices(n, 1)] = theta[n:]
    return tz, M + M.T


def exact_parities(subsets: np.ndarray, tz: np.ndarray, M: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """
    <Z_S> for every subset in `subsets` (array (K, w) of qubit indices, all of
    the same weight w), using
        <Z_S> = 2^-w sum_{s in {+-1}^w} cos(theta_S . s) prod_{k not in S} cos(sum_j theta_jk s_j).
    Cost O(2^w n w) per subset.
    """
    subsets = np.asarray(subsets)
    if subsets.ndim == 1:
        subsets = subsets[None, :]
    K, w = subsets.shape
    n = len(tz)
    signs = 1.0 - 2.0 * ((np.arange(2 ** w)[:, None] >> np.arange(w)[None, :]) & 1)   # (2^w, w)
    out = np.empty(K)
    for a in range(0, K, chunk):
        sub = subsets[a:a + chunk]                      # (k, w)
        k = len(sub)
        th_S = tz[sub]                                  # (k, w)
        rows = M[sub]                                   # (k, w, n)   theta_{j k'} for j in S
        # phases for all outside qubits: (k, 2^w, n)
        phi = np.einsum('cw,kwn->kcn', signs, rows)
        c = np.cos(phi)
        # exclude the qubits inside S (their entries are theta_jj'=... we must set factor to 1)
        mask = np.ones((k, n), dtype=bool)
        np.put_along_axis(mask, sub, False, axis=1)
        c = np.where(mask[:, None, :], c, 1.0)
        # product over outside qubits in log domain for stability
        with np.errstate(divide='ignore'):
            logp = np.sum(np.log(np.abs(c) + 1e-300), axis=2)
        sgn = np.prod(np.sign(c), axis=2)
        prod = sgn * np.exp(logp)                       # (k, 2^w)
        lin = np.cos(signs @ th_S.T).T                  # (k, 2^w)
        out[a:a + k] = np.mean(lin * prod, axis=1)
    return out


def all_pairs(n: int) -> np.ndarray:
    iu = np.triu_indices(n, 1)
    return np.stack(iu, axis=1)


def random_subsets(n: int, w: int, K: int, rng: np.random.Generator) -> np.ndarray:
    """K distinct random subsets of [n] of size w, as sorted index rows."""
    seen = set()
    rows = []
    while len(rows) < K:
        S = tuple(sorted(rng.choice(n, w, replace=False).tolist()))
        if S not in seen:
            seen.add(S)
            rows.append(S)
    return np.array(rows, dtype=np.int64)


# ----------------------------------------------------------------------------
# output helpers
# ----------------------------------------------------------------------------

def _open_output(out_path: str, N: int, n: int):
    nb = (n + 7) // 8
    return np.lib.format.open_memmap(out_path, mode='w+', dtype=np.uint8, shape=(N, nb))


def _write_chunk(mm, start: int, bits: np.ndarray):
    mm[start:start + len(bits)] = np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")


def load_samples(path: str, n: int, start: int = 0, stop: int | None = None) -> np.ndarray:
    """Read bit strings [start:stop) back as an (., n) uint8 array."""
    mm = np.load(path, mmap_mode='r')
    stop = mm.shape[0] if stop is None else stop
    return np.unpackbits(np.asarray(mm[start:stop]), axis=1, bitorder="little")[:, :n]


# ============================================================================
# S6 : dichotomised-Gaussian spoofer
# ============================================================================

def _bvn_cdf00(rho: float, a: float, b: float) -> float:
    """P(g1 > a, g2 > b) for standard bivariate normal with correlation rho."""
    if abs(rho) < 1e-12:
        return (1 - ndtr(a)) * (1 - ndtr(b))
    cov = np.array([[1.0, rho], [rho, 1.0]])
    # P(g1>a, g2>b) = P(-g1 < -a, -g2 < -b) = CDF(-a, -b)
    return float(multivariate_normal(mean=[0, 0], cov=cov).cdf([-a, -b]))


def fit_dg(n: int, theta: np.ndarray, verbose: bool = False):
    """
    Fit latent-Gaussian parameters so that P(x_j = 1) and P(x_j = x_k = 1)
    match the exact values implied by <Z_j> and <Z_j Z_k>.
    Returns (mu (n,), Sigma (n,n) correlation matrix, L Cholesky factor).
    """
    tz, M = unpack_theta(theta, n)
    z1 = exact_parities(np.arange(n)[:, None], tz, M)          # <Z_j>
    pairs = all_pairs(n)
    z2 = exact_parities(pairs, tz, M)                            # <Z_j Z_k>
    p1 = 0.5 * (1.0 - z1)                                        # P(x_j = 1)   (Z=-1 <-> x=1)
    # thresholds: P(g_j > a_j) = p1_j  ->  a_j = ndtri(1 - p1_j); we sample g ~ N(0,Sigma), x_j = [g_j > a_j]
    a = ndtri(np.clip(1.0 - p1, 1e-12, 1 - 1e-12))
    Sigma = np.eye(n)
    for idx, (j, k) in enumerate(pairs):
        # P(x_j=1, x_k=1) = (1 - <Z_j> - <Z_k> + <Z_j Z_k>)/4
        p11 = 0.25 * (1.0 - z1[j] - z1[k] + z2[idx])
        lo, hi = -0.999, 0.999
        f = lambda r: _bvn_cdf00(r, a[j], a[k]) - p11
        flo, fhi = f(lo), f(hi)
        if flo > 0:
            r = lo
        elif fhi < 0:
            r = hi
        else:
            r = brentq(f, lo, hi, xtol=1e-10)
        Sigma[j, k] = Sigma[k, j] = r
    # make Sigma positive definite if needed (clip eigenvalues) and renormalise
    evals, evecs = np.linalg.eigh(Sigma)
    if evals.min() < 1e-6:
        if verbose:
            print(f"[DG] Sigma not PD (min eig {evals.min():.3e}); projecting")
        evals = np.clip(evals, 1e-6, None)
        Sigma = (evecs * evals) @ evecs.T
        d = np.sqrt(np.diag(Sigma))
        Sigma = Sigma / d[:, None] / d[None, :]
    L = np.linalg.cholesky(Sigma)
    return a, Sigma, L, z1, z2


def spoof_dg(n: int, N: int, theta: np.ndarray, rng: np.random.Generator,
             out_path: str = "samples_dg.npy", chunk: int = 1 << 20, verbose: bool = False) -> None:
    """S6: dichotomised-Gaussian spoofer. Writes N packed bit strings to out_path."""
    a, Sigma, L, *_ = fit_dg(n, theta, verbose)
    mm = _open_output(out_path, N, n)
    for start in range(0, N, chunk):
        m = min(chunk, N - start)
        g = rng.standard_normal((m, n), dtype=np.float32) @ L.T.astype(np.float32)
        bits = g > a[None, :].astype(np.float32)
        _write_chunk(mm, start, bits)
    mm.flush()
    del mm


# ============================================================================
# S7 : correlator-matched autoregressive spoofer
# ============================================================================

class ARModel:
    """
    P(x_t = 1 | x_<t) = sigmoid( b_t + sum_{i<t} W[t,i] s_i + U[t, h_t] ),
    s_i = 1 - 2 x_i,  h_t = sum_{i<t} x_i  (Hamming weight of the prefix).
    """

    def __init__(self, n: int, order: np.ndarray):
        self.n = n
        self.order = np.asarray(order)            # qubit index sampled at step t
        self.b = np.zeros(n, dtype=np.float32)
        self.W = np.zeros((n, n), dtype=np.float32)   # lower triangular used
        self.U = np.zeros((n, n + 1), dtype=np.float32)

    # ---- sampling -------------------------------------------------------
    def sample(self, m: int, rng: np.random.Generator, return_internals: bool = False, block: int = 16):
        n = self.n
        # column-major arrays: every step reads/writes one column, which is then contiguous in memory
        X = np.zeros((m, n), dtype=np.float32, order="F")       # in step order
        Sg = np.ones((m, n), dtype=np.float32, order="F")       # spins 1-2x, in step order
        h = np.zeros(m, dtype=np.int64)
        P = np.empty((m, n), dtype=np.float32, order="F") if return_internals else None
        u = np.asfortranarray(rng.random((m, n), dtype=np.float32))   # same random numbers as before
        for t0 in range(0, n, block):
            t1 = min(n, t0 + block)
            # contribution of all steps before this block to the logits of steps t0..t1-1: one GEMM
            # (same model and same random numbers as step-by-step evaluation, only faster)
            LbT = self.W[t0:t1, :t0] @ Sg[:, :t0].T if t0 > 0 else np.zeros((t1 - t0, m), dtype=np.float32)
            for t in range(t0, t1):
                logit = self.b[t] + self.U[t, h] + LbT[t - t0]
                if t > t0:
                    logit = logit + Sg[:, t0:t] @ self.W[t, t0:t]
                p = expit(logit).astype(np.float32)
                self._step(t, p, u, X, Sg, h, P)
        if return_internals:
            return X, Sg, P
        return X

    @staticmethod
    def _step(t, p, u, X, Sg, h, P):
        x = (u[:, t] < p).astype(np.float32)
        X[:, t] = x
        Sg[:, t] = 1 - 2 * x
        h += x.astype(np.int64)
        if P is not None:
            P[:, t] = p

    def to_qubit_order(self, X_steps: np.ndarray) -> np.ndarray:
        out = np.empty_like(X_steps)
        out[:, self.order] = X_steps
        return out


def _hamming_index_matrix(m: int, X: np.ndarray) -> np.ndarray:
    """prefix Hamming weights h_t (before step t) for each sample: (m, n)."""
    cs = np.cumsum(X, axis=1)
    return np.concatenate([np.zeros((m, 1), dtype=cs.dtype), cs[:, :-1]], axis=1).astype(np.int64)


def fit_ar(n: int, theta: np.ndarray, rng: np.random.Generator, m_max: int | None = None,
           n_random_per_weight: int = 500, batch: int = 4096, steps: int = 300,
           lr: float = 3e-3, lr_final: float = 2e-4, verbose: bool = False, init_from_dg: bool = True) -> ARModel:
    """
    Train the AR model by stochastic moment matching:
        L = sum_S w_S ( <Z_S>_model - <Z_S>_exact )^2
    over all weight-1 and weight-2 subsets and n_random_per_weight random subsets
    of each weight 3..m_max (m_max = ceil(log2 n) by default: the weights the
    verifier tests).  Gradients use the score-function estimator with a
    per-constraint baseline; parameters are updated with Adam.
    """
    tz, M = unpack_theta(theta, n)
    m_max = int(math.ceil(math.log2(n))) if m_max is None else m_max

    # ---- constraint set and exact targets -------------------------------
    subsets = [np.arange(n)[:, None], all_pairs(n)]
    for w in range(3, m_max + 1):
        Kw = min(n_random_per_weight, math.comb(n, w))
        subsets.append(random_subsets(n, w, Kw, rng))
    targets = [exact_parities(S, tz, M) for S in subsets]
    # indicator matrices in STEP order (so that parities can be read off X_steps)
    order = rng.permutation(n)
    pos = np.empty(n, dtype=np.int64); pos[order] = np.arange(n)
    ind_rows, tgt_rows, wts = [], [], []
    for S, tg in zip(subsets, targets):
        A = np.zeros((len(S), n), dtype=np.float32)
        np.put_along_axis(A, pos[S], 1.0, axis=1)
        ind_rows.append(A); tgt_rows.append(tg)
        # weight as in the test statistic, 1/(1 - <Z_S>^2), normalised so that every
        # weight class w = 1..m carries the same total weight (the verifier tests
        # K_w subsets of each weight)
        ww = 1.0 / np.clip(1 - tg ** 2, 1e-3, None)
        wts.append(ww / ww.sum())
    A = np.concatenate(ind_rows)                     # (C, n) 0/1
    tgt = np.concatenate(tgt_rows).astype(np.float32)
    wts = np.concatenate(wts).astype(np.float32)
    wts /= wts.mean()
    C = len(tgt)
    if verbose:
        print(f"[AR] n={n}: {C} constraints (weights 1..{m_max}); order fixed")

    model = ARModel(n, order)
    # ---- initialisation: logistic fit of each conditional to the DG spoofer's samples
    if init_from_dg:
        a_dg, _, L_dg, *_ = fit_dg(n, theta)
        g = rng.standard_normal((16384, n), dtype=np.float32) @ L_dg.T.astype(np.float32)
        Xq = (g > a_dg[None, :]).astype(np.float32)
        Xs = Xq[:, order]
        Sg = 1 - 2 * Xs
        H = _hamming_index_matrix(len(Xs), Xs)
        # logistic regression per step t (L-BFGS on the mean log-loss, small L2 ridge)
        from scipy.optimize import minimize
        for t in range(n):
            y = Xs[:, t].astype(np.float64)
            feats = Sg[:, :t].astype(np.float64)
            Hc = H[:, t]
            onehot = np.zeros((len(y), n + 1)); onehot[np.arange(len(y)), Hc] = 1.0
            F = np.concatenate([np.ones((len(y), 1)), feats, onehot], axis=1)   # [1, s_<t, onehot(h_t)]
            def fg(v):
                z = F @ v
                p = expit(z)
                loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)) + 1e-4 * np.sum(v ** 2)
                grad = F.T @ (p - y) / len(y) + 2e-4 * v
                return loss, grad
            v = minimize(fg, np.zeros(F.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=200)).x
            model.b[t], model.W[t, :t], model.U[t] = v[0], v[1:1 + t], v[1 + t:]

    # ---- Adam state -----------------------------------------------------
    params = [model.b, model.W, model.U]
    m1 = [np.zeros_like(p) for p in params]; m2 = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    tril = np.tril(np.ones((n, n), dtype=np.float32), -1)
    hist = []
    AT = A.T.copy()
    # work buffers (batch, C), allocated once; Y holds half of the parity bit (x.1_S mod 2) / 2
    Y = np.empty((batch, C), dtype=np.float32)
    Fl = np.empty((batch, C), dtype=np.float32)
    for it in range(1, steps + 1):
        lr_t = lr * (lr_final / lr) ** ((it - 1) / max(steps - 1, 1))      # geometric decay
        X, Sg, P = model.sample(batch, rng, return_internals=True)
        # parities (-1)^{x.S} = 1 - 4 Y with Y = k/2 - floor(k/2), k = x.1_S (small integer, exact in float32);
        # same values as 1 - 2 fmod(k, 2), but without the slow fmod and without extra (batch, C) temporaries
        np.matmul(X, AT, out=Y)
        np.multiply(Y, 0.5, out=Y)
        np.floor(Y, out=Fl)
        np.subtract(Y, Fl, out=Y)
        c_hat = 1.0 - 4.0 * Y.mean(axis=0, dtype=np.float64)   # model correlators
        resid = (c_hat - tgt).astype(np.float32)               # (C,)
        loss = float(np.mean(wts * resid ** 2))
        # reward per sample: r(x) = sum_S 2 w_S resid_S ( par_S(x) - c_hat_S ) / C
        #   with par = 1 - 4Y the constant parts drop out after centring, so r = -4 Y @ (2 w resid / C), centred
        r = -4.0 * (Y @ (2 * wts * resid / C))       # (batch,)
        r = (r - r.mean()).astype(np.float32)
        # score-function gradient of log q: d log q / d logit_t = x_t - p_t
        D = (X - P) * r[:, None] / batch             # (batch, n)
        g_b = D.sum(axis=0)
        g_W = (D.T @ Sg) * tril
        H = _hamming_index_matrix(batch, X)
        g_U = np.stack([np.bincount(H[:, t], weights=D[:, t], minlength=n + 1) for t in range(n)]).astype(np.float32)
        grads = [g_b, g_W, g_U]
        for p, g_, a1, a2 in zip(params, grads, m1, m2):
            a1 *= beta1; a1 += (1 - beta1) * g_
            a2 *= beta2; a2 += (1 - beta2) * g_ ** 2
            mhat = a1 / (1 - beta1 ** it); vhat = a2 / (1 - beta2 ** it)
            p -= lr_t * mhat / (np.sqrt(vhat) + eps)
        hist.append(loss)
        if verbose and (it % 100 == 0 or it == 1):
            # diagnostics by weight
            msg = []
            a0 = 0
            for S in subsets:
                k = len(S)
                msg.append(f"w{S.shape[1]}:{np.sqrt(np.mean(resid[a0:a0 + k] ** 2)):.4f}")
                a0 += k
            print(f"[AR] it {it:5d}  loss {loss:.3e}  rms err " + " ".join(msg))
    model.train_hist = hist
    return model


def spoof_ar(n: int, N: int, theta: np.ndarray, rng: np.random.Generator,
             out_path: str = "samples_ar.npy", chunk: int = 1 << 18, model: ARModel | None = None,
             verbose: bool = False, **fit_kwargs) -> None:
    """S7: correlator-matched autoregressive spoofer. Writes N packed bit strings to out_path."""
    if model is None:
        model = fit_ar(n, theta, rng, verbose=verbose, **fit_kwargs)
    mm = _open_output(out_path, N, n)
    for start in range(0, N, chunk):
        m = min(chunk, N - start)
        X = np.ascontiguousarray(model.to_qubit_order(model.sample(m, rng)))
        _write_chunk(mm, start, X)
    mm.flush()
    del mm


# ----------------------------------------------------------------------------
# instance generator (paper, eq. 3) for convenience
# ----------------------------------------------------------------------------

def draw_instance(n: int, rng: np.random.Generator, alpha: float = 0.75, beta: float = 1.0) -> np.ndarray:
    return rng.normal(alpha / math.sqrt(n), beta / math.sqrt(n), size=n * (n + 1) // 2)


if __name__ == "__main__":
    import argparse, time
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--N", type=int, default=None, help="default n^3")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--method", choices=["dg", "ar"], default="dg")
    p.add_argument("--theta", default=None, help=".npy with the angle vector; drawn from eq. (3) if omitted")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    theta = np.load(args.theta) if args.theta else draw_instance(args.n, rng)
    N = args.N or args.n ** 3
    out = args.out or f"samples_{args.method}_n{args.n}.npy"
    t0 = time.time()
    (spoof_dg if args.method == "dg" else spoof_ar)(args.n, N, theta, rng, out, verbose=True)
    print(f"wrote {N} bit strings to {out} in {time.time() - t0:.1f}s")
