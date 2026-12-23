"""Privacy-preserving AI inference proxy on encrypted embeddings.

Demonstrates the workflow highlighted in the ZDNet Korea article:
    Plaintext -> Encrypt -> [Server: Linear Layer Wx + b -> Poly Activation] -> Decrypt
where the cloud server computes the neural layer without ever viewing plaintext input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openckks.ckks import CKKSParams, EducationalCKKS
from openckks.matrix import encrypt_cyclic_vector, matvec_diagonal


@dataclass
class InferenceDemoResult:
    plaintext_output: np.ndarray
    decrypted_output: np.ndarray
    max_abs_error: float
    mean_abs_error: float
    final_level: int


def run_encrypted_layer_demo(
    n: int = 32,
    dim: int = 8,
    seed: int = 7,
) -> InferenceDemoResult:
    """Run an encrypted linear projection + quadratic activation approximation.

    Activation approximation: sigma(u) ≈ 0.5 + 0.25 * u + 0.0625 * u^2
    (degree-2 polynomial avoids bootstrapping and uses 3 rescale levels total).
    """
    params = CKKSParams(n=n, scale=2.0**24, num_levels=4, base_modulus_bits=40, seed=seed)
    engine = EducationalCKKS(params)
    rng = np.random.default_rng(seed)

    x = rng.uniform(-0.8, 0.8, size=dim)
    w = rng.uniform(-0.5, 0.5, size=(dim, dim))
    b = rng.uniform(-0.2, 0.2, size=dim)

    c0, c1, c2 = 0.5, 0.25, 0.0625

    # Ground-truth plaintext computation
    u_plain = w @ x + b
    y_plain = c0 + c1 * u_plain + c2 * (u_plain**2)

    # Encrypted computation (server never sees x, u, or y in plaintext)
    enc_x = encrypt_cyclic_vector(engine, x)
    enc_wx, _ = matvec_diagonal(engine, w, enc_x)
    bias_tiled = [float(b[i % dim]) for i in range(params.slots)]
    enc_u = engine.add_plain(enc_wx, bias_tiled)
    enc_y = engine.eval_quadratic(enc_u, c0=c0, c1=c1, c2=c2)

    y_dec = engine.decrypt(enc_y)[:dim]
    err = np.abs(y_dec - y_plain)
    return InferenceDemoResult(
        plaintext_output=y_plain,
        decrypted_output=y_dec,
        max_abs_error=float(np.max(err)),
        mean_abs_error=float(np.mean(err)),
        final_level=enc_y.level,
    )
