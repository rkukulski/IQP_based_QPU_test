"""
Wspolne funkcje projektu "ultimate": instancja z ziarna, dokladne <Z_S> (wzor (2)), zapis probek,
test weryfikatora (Algorytm 1) i petla eksperymentu. Kod przeciwnikow jest w plikach spoofer*.py.

Obwod (konwencja Qiskit): H^n D H^n |0^n>,  D = prod_j RZ(theta_j) prod_{j<l} RZZ(theta_jl).
Katy: wektor theta_1, ..., theta_n, theta_12, theta_13, ..., theta_{n-1,n} (pary jak w np.triu_indices(n, 1)).
Probki: plik .npy uint8 o ksztalcie (N, ceil(n/8)), bity little-endian (kubit j -> bajt j // 8, bit j % 8).
"""
import os, json, math, time, importlib
from itertools import combinations, product
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2

ALPHA, BETA = 0.75, 1.0
SPOOFERS = {"S1": ("spoofer_s1", "spoof_s1"), "S2": ("spoofer_s2", "spoof_s2"), "S3": ("spoofer_s3", "spoof_s3"),
            "S4": ("spoofer_s4", "spoof_s4"), "S5": ("spoofer_s5", "spoof_s5"), "S6": ("spoofers_s6_s7", "spoof_dg"),
            "S7": ("spoofers_s6_s7", "spoof_ar"), "S8": ("spoofer_s8", "spoof_s8"), "S9": ("spoofer_s9", "spoof_s9")}

def instance(n, seed, alpha=ALPHA, beta=BETA):
    """Katy instancji z ziarna: wszystkie iid N(alpha / sqrt(n), beta^2 / n)."""
    return np.random.default_rng(seed).normal(alpha / math.sqrt(n), beta / math.sqrt(n), n + n * (n - 1) // 2)


def parse_angles(n, angles):
    """Wektor katow -> (phi1 (n,), Phi2 (n, n) symetryczna z zerami na przekatnej)."""
    a = np.asarray(angles, dtype=np.float64)
    Phi2 = np.zeros((n, n))
    Phi2[np.triu_indices(n, 1)] = a[n:]
    return a[:n].copy(), Phi2 + Phi2.T


def m_of(n):
    """m = ceil(log2 n)."""
    return (int(n) - 1).bit_length()


def zs_exact_many(phi1, Phi2, subsets, max_bytes=1.5e8):
    """Dokladne <Z_S> z wzoru (2) dla zbiorow tej samej wagi w; subsets: tablica (K, w) indeksow kubitow.
       Sumujemy po polowie wektorow znakow tau (pierwszy znak +1), bo calosc jest parzysta w tau."""
    subsets = np.atleast_2d(np.asarray(subsets, dtype=np.int64))
    K, w = subsets.shape
    n = phi1.size
    tau = np.array([(1,) + s for s in product((1, -1), repeat=w - 1)], dtype=np.float64)
    chunk = max(1, int(max_bytes // (8 * len(tau) * n)))
    out = np.empty(K)
    for a in range(0, K, chunk):
        sub = subsets[a:a + chunk]
        C = np.cos(np.einsum("hw,kwl->khl", tau, Phi2[sub]))             # cos(sum_{j in S} tau_j theta_jl)
        inside = np.zeros((len(sub), n), dtype=bool)
        np.put_along_axis(inside, sub, True, axis=1)
        C[np.broadcast_to(inside[:, None, :], C.shape)] = 1.0              # kubity l z S nie wchodza do iloczynu
        out[a:a + len(sub)] = np.mean(np.cos(phi1[sub] @ tau.T) * C.prod(axis=2), axis=1)
    return out


def one_two_body(phi1, Phi2):
    """Wszystkie <Z_j> (n,) i <Z_j Z_l> (n, n, zera na przekatnej), dokladnie."""
    n = phi1.size
    iu = np.triu_indices(n, 1)
    T2 = np.zeros((n, n))
    T2[iu] = zs_exact_many(phi1, Phi2, np.stack(iu, axis=1))
    return zs_exact_many(phi1, Phi2, np.arange(n)[:, None]), T2 + T2.T

def write_samples(out_path, N, n, sample_fn, chunk=1 << 20):
    """Zapisuje N lancuchow do pliku .npy kawalkami; sample_fn(size) zwraca tablice (size, n) zer i jedynek."""
    mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(int(N), (n + 7) // 8))
    for a in range(0, int(N), chunk):
        size = min(chunk, int(N) - a)
        mm[a:a + size] = np.packbits(np.asarray(sample_fn(size), dtype=np.uint8), axis=1, bitorder="little")
    mm.flush()
    del mm


def generate_samples(name, n, N, angles, seed, out_path, **params):
    """Uruchamia przeciwnika `name` z ziarnem `seed`, zapisuje N lancuchow do out_path i zwraca czas dzialania
       w sekundach (dopasowanie + losowanie). params trafiaja do przeciwnika, np. order=3 dla S4.
       run_experiment podaje seed = (ziarno instancji, ziarno przeciwnika), wiec instancje dostaja niezalezne losowania."""
    module, function = SPOOFERS[name]
    spoof = getattr(importlib.import_module(module), function)
    t0 = time.time()
    spoof(n, int(N), angles, np.random.default_rng(seed), out_path, **params)
    return time.time() - t0


def test_sets(n, c, seed):
    """Prywatne zbiory testowe z ziarna: dla w = 1..m, K_w = min(round(c^w), C(n, w)) roznych losowych zbiorow wagi w."""
    rng = np.random.default_rng(seed)
    out = []
    for w in range(1, m_of(n) + 1):
        K = min(max(1, round(c ** w)), math.comb(n, w))
        seen = set(combinations(range(n), w)) if K == math.comb(n, w) else set()
        while len(seen) < K:
            seen.add(tuple(sorted(rng.choice(n, w, replace=False).tolist())))
        out.append(np.array(sorted(seen), dtype=np.int64))
    return out


def _covariance(phi1, Phi2, S, t, max_bytes=2e8):
    """(C_w)_ab = <Z_{S_a Delta S_b}> - <Z_{S_a}><Z_{S_b}>, <Z_pusty> = 1; liczone blokami wierszy dla b >= a."""
    K, n = len(S), phi1.size
    ind = np.zeros((K, n), dtype=bool)
    np.put_along_axis(ind, S, True, axis=1)
    Z = np.empty((K, K))
    rows = max(1, int(max_bytes // (K * n)))
    for a0 in range(0, K, rows):
        X = ind[a0:a0 + rows, None, :] ^ ind[None, a0:, :]                  # roznice symetryczne, kolumny b >= a0
        ii, jj = np.nonzero(np.arange(X.shape[1]) >= np.arange(X.shape[0])[:, None])
        X = X[ii, jj]
        size = X.sum(axis=1)
        vals = np.ones(len(X))
        for r in np.unique(size[size > 0]):
            sel = np.nonzero(size == r)[0]
            vals[sel] = zs_exact_many(phi1, Phi2, np.nonzero(X[sel])[1].reshape(-1, r))
        Z[a0 + ii, a0 + jj] = vals
        Z[a0 + jj, a0 + ii] = vals
    return Z - np.outer(t, t)


def prepare_test(n, angles, c, seed, delta=0.05):
    """Czesc weryfikatora niezalezna od probek: zbiory testowe, dokladne <Z_S>, rozklady Choleskiego macierzy C_w
       i progi chi^2_{K_w, 1 - delta/m}. Pole `seconds` to czas tej czesci."""
    t0 = time.time()
    phi1, Phi2 = parse_angles(n, angles)
    sets = test_sets(n, c, seed)
    t = [zs_exact_many(phi1, Phi2, S) for S in sets]
    chol = [cho_factor(_covariance(phi1, Phi2, S, tw), lower=True) for S, tw in zip(sets, t)]
    threshold = [float(chi2.ppf(1 - delta / len(sets), len(S))) for S in sets]
    return dict(n=n, sets=sets, t=t, chol=chol, K=[len(S) for S in sets], threshold=threshold, seconds=time.time() - t0)


def run_test(test, path, Ns, block=1 << 20):
    """Statystyki T_w = N r_w^T C_w^{-1} r_w dla pierwszych N lancuchow z pliku, dla kazdego N z Ns (jedno przejscie
       po danych). Zwraca liste slownikow: N, T (po wagach), p-wartosci, decyzja, czas od poczatku testu probek."""
    X = np.load(path, mmap_mode="r")
    Ns = sorted(Ns)
    assert Ns[-1] <= len(X), "w pliku jest mniej lancuchow niz max(Ns)"
    sums = [np.zeros(len(S)) for S in test["sets"]]
    out, pos, t0 = [], 0, time.time()
    for N in Ns:
        while pos < N:
            end = min(N, pos + block)
            bits = np.unpackbits(X[pos:end], axis=1, count=test["n"], bitorder="little")
            for s, S in zip(sums, test["sets"]):
                for a, row in enumerate(S):
                    s[a] += (end - pos) - 2 * np.count_nonzero(np.bitwise_xor.reduce(bits[:, row], axis=1))
            pos = end
        T = [N * float((s / N - tw) @ cho_solve(f, s / N - tw)) for f, s, tw in zip(test["chol"], sums, test["t"])]
        out.append(dict(N=N, T=T, pvalue=[float(chi2.sf(x, K)) for x, K in zip(T, test["K"])],
                        reject=any(x > th for x, th in zip(T, test["threshold"])), seconds=time.time() - t0))
    return out


def load_results(path):
    """Wiersze wynikow z pliku JSON Lines jako lista slownikow (np. pandas.DataFrame(load_results(path)))."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_experiment(n, instance_seeds, spoofers, Ns, cs, results_path, spoofer_seeds=(1,), test_seeds=(0,),
                   delta=0.05, workdir="probki_tmp", verbose=True):
    """Dla kazdej instancji, przeciwnika i ziarna przeciwnika: generuje max(Ns) lancuchow, testuje pierwsze N z nich
       dla kazdego N z Ns, c z cs i ziarna zbiorow z test_seeds, dopisuje wiersze do results_path i kasuje probki.
       Przeciwnicy: 'S1', ..., 'S9' albo ('S4', {'order': k}). Wiersze juz zapisane sa pomijane."""
    def _key(r):
        return json.dumps([r[k] for k in ("n", "instance_seed", "spoofer", "spoofer_params", "spoofer_seed", "c",
                                          "test_seed", "delta", "N")], sort_keys=True)

    os.makedirs(workdir, exist_ok=True)
    Ns, cs = sorted(int(N) for N in Ns), [float(c) for c in cs]
    done = {_key(r) for r in load_results(results_path)}
    for inst in instance_seeds:
        angles, tests = instance(n, inst), {}
        for spec in spoofers:
            name, params = (spec, {}) if isinstance(spec, str) else spec
            label = name + (f"k{params.get('order', 2)}" if name == "S4" else "")
            for sseed in spoofer_seeds:
                row = dict(n=n, instance_seed=int(inst), spoofer=label, spoofer_params=params,
                           spoofer_seed=int(sseed), delta=delta)
                todo = [(c, int(ts)) for c in cs for ts in test_seeds
                        if any(_key(dict(row, c=c, test_seed=int(ts), N=N)) not in done for N in Ns)]
                if not todo:
                    continue
                path = os.path.join(workdir, f"{label}_n{n}_i{inst}_s{sseed}.npy")
                t_spoofer = generate_samples(name, n, Ns[-1], angles, (int(inst), int(sseed)), path, **params)
                for c, ts in todo:
                    test = tests[(c, ts)] = tests.get((c, ts)) or prepare_test(n, angles, c, ts, delta)
                    results = run_test(test, path, Ns)
                    with open(results_path, "a") as f:
                        for res in results:
                            r = dict(row, c=c, test_seed=ts, N=res["N"], K=test["K"], T=res["T"],
                                     threshold=test["threshold"], pvalue=res["pvalue"], reject=res["reject"],
                                     t_spoofer=t_spoofer, t_verifier_exact=test["seconds"],
                                     t_verifier_samples=res["seconds"])
                            if _key(r) not in done:
                                f.write(json.dumps(r) + "\n")
                                done.add(_key(r))
                    if verbose:
                        print(f"n={n}, instancja {inst}, {label} (ziarno {sseed}, {t_spoofer:.1f} s), c={c:g}: " + ", ".join(
                            f"N={x['N']} {'ODRZUCA' if x['reject'] else 'akceptuje'}" for x in results), flush=True)
                os.remove(path)
