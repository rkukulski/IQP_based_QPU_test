"""
S3 - przeciwnik symetryczny z przerzuceniami.

1. Szkielet: obwod z jednakowymi katami mu = srednia wszystkich katow instancji. Jego stan jest symetryczny
   wzgledem permutacji kubitow, wiec rozklad wagi Hamminga liczy sie dokladnie w bazie Dickego (n+1 amplitud);
   losujemy wage, a potem jednostajnie losowy lancuch o tej wadze.
2. Nieporzadek: jak w S1, kazda bramka g niezaleznie przerzuca swoje bity z prawdopodobienstwem sin^2((theta_g - mu)/2).
    <Z_S>_S3 = E_sym(mu, |S|) * prod_{g nieparzyscie przecinajace S} cos(theta_g - mu).
Funkcja s3_base_bits jest tez rozkladem odniesienia przeciwnika S5.

Uzycie: spoof_s3(n, N, angles, rng, out_path)
"""
import numpy as np

from common import write_samples
from spoofer_s1 import gate_qubits, apply_gate_flips
from spoofer_s2 import fixed_weight_bits


def symmetric_weight_distribution(n, mu):
    """Rozklad wagi Hamminga dla obwodu z jednakowymi katami mu na wszystkich bramkach Z i ZZ.
       W bazie Dickego: U = exp(-i mu/2 (J + (J^2 - n)/2)), J = sum_j X_j."""
    w = np.arange(n)
    off = np.sqrt((w + 1.0) * (n - w))
    ev, V = np.linalg.eigh(np.diag(off, 1) + np.diag(off, -1))
    amp = V @ (np.exp(-0.5j * mu * (ev + (ev * ev - n) / 2)) * V[0])
    P = np.abs(amp) ** 2
    return P / P.sum()


def s3_setup(n, angles):
    """Parametry rozkladu S3 dla danej instancji."""
    a = np.asarray(angles, dtype=np.float64)
    mu = float(a.mean())
    q1, q2 = gate_qubits(n)
    return dict(n=n, P=symmetric_weight_distribution(n, mu), q1=q1, q2=q2, probs=np.sin((a - mu) / 2) ** 2)


def s3_base_bits(size, rng, n, P, q1, q2, probs):
    """size lancuchow S3 jako uint8 (size, n)."""
    bits = fixed_weight_bits(rng.choice(n + 1, size=size, p=P), n, rng)
    return apply_gate_flips(bits, q1, q2, probs, rng)


def spoof_s3(n, N, angles, rng, out_path, chunk=1 << 20):
    """Zapisuje N lancuchow przeciwnika S3 do out_path."""
    p = s3_setup(n, angles)
    write_samples(out_path, N, n, lambda size: s3_base_bits(size, rng, **p), chunk)
