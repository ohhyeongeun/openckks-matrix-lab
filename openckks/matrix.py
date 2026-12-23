"""Encrypted matrix-vector and matrix-matrix multiplication strategies.

Directly motivated by the ZDNet Korea interview on CKKS (4th gen) and
CKKS+ (4.5th gen, CRYPTO 2024) highlighting encrypted matrix multiplication
as the bottleneck for real-time privacy-preserving AI / LLM inference.

Compares:
1. Naive element-wise encryption: d ciphertexts for a d-vector, d^2 scalar pt-ct ops.
2. Diagonal SIMD-packed (Halevi-Shoup style): 1 ciphertext for a d-vector,
   d rotations + d pt-ct multiplications + d-1 additions (1 rescale level total).
3. Batched matrix-matrix multiply: apply diagonal SIMD packing column-by-column
   to compute W @ X without ever decrypting X.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from openckks.ckks import Ciphertext, EducationalCKKS


@dataclass
class MatVecStats:
    """Telemetry for a single encrypted matrix-vector multiplication."""

    strategy: str
    dim: int
    ciphertext_inputs: int
    rotations: int
    pt_ct_mults: int
    additions: int
    result_level: int


def encrypt_vector_naive(engine: EducationalCKKS, x: np.ndarray) -> List[Ciphertext]:
    """Encrypt each element of x in its own separate ciphertext (baseline)."""
    return [engine.encrypt([float(v)]) for v in x]


def matvec_naive(
    engine: EducationalCKKS,
    w: np.ndarray,
    enc_x: List[Ciphertext],
) -> tuple[List[Ciphertext], MatVecStats]:
    """Naive encrypted W @ x using d separate ciphertexts and d^2 pt-ct products."""
    rows, cols = w.shape
    out_cts: List[Ciphertext] = []
    pt_mults = 0
    adds = 0
    for i in range(rows):
        acc: Ciphertext | None = None
        for j in range(cols):
            prod = engine.mul_plain(enc_x[j], [float(w[i, j])], auto_rescale=True)
            pt_mults += 1
            if acc is None:
                acc = prod
            else:
                acc = engine.add(acc, prod)
                adds += 1
        assert acc is not None
        out_cts.append(acc)

    stats = MatVecStats(
        strategy="naive_elementwise",
        dim=cols,
        ciphertext_inputs=len(enc_x),
        rotations=0,
        pt_ct_mults=pt_mults,
        additions=adds,
        result_level=out_cts[0].level,
    )
    return out_cts, stats


def decrypt_vector_naive(engine: EducationalCKKS, cts: List[Ciphertext]) -> np.ndarray:
    """Decrypt a list of single-element ciphertexts."""
    return np.array([float(engine.decrypt(ct)[0]) for ct in cts], dtype=np.float64)


def diagonal_encode(w: np.ndarray) -> List[List[float]]:
    """Extract the d wrapped diagonals of a square matrix W (Halevi-Shoup layout).

    Diagonal k has entries d_k[i] = W[i, (i + k) mod d], so:
        (W @ x)[i] = sum_{k=0}^{d-1} d_k[i] * x[(i + k) mod d].
    """
    rows, cols = w.shape
    if rows != cols:
        raise ValueError(f"Expected square matrix, got shape {w.shape}")
    d = rows
    diags: List[List[float]] = []
    for k in range(d):
        diags.append([float(w[i, (i + k) % d]) for i in range(d)])
    return diags


def matvec_diagonal(
    engine: EducationalCKKS,
    w: np.ndarray,
    enc_x: Ciphertext,
) -> tuple[Ciphertext, MatVecStats]:
    """SIMD-packed diagonal encrypted W @ x using only 1 ciphertext."""
    d = w.shape[0]
    if d > engine.params.slots:
        raise ValueError(
            f"Matrix dim {d} exceeds CKKS slot count {engine.params.slots}"
        )
    if w.shape != (d, d):
        raise ValueError(f"Expected square matrix, got {w.shape}")

    diags = diagonal_encode(w)
    # Pad diagonals with zeros beyond dim d so rotations wrap cleanly.
    slots = engine.params.slots
    acc: Ciphertext | None = None
    rotations = 0
    pt_mults = 0
    adds = 0

    for k, diag in enumerate(diags):
        if k == 0:
            rotated = enc_x
        else:
            # Note: enc_x was encrypted with length d in a slots-wide ring;
            # repeat or cycle only within d when d == slots, else use cyclic tile.
            rotated = engine.rotate(enc_x, k)
            rotations += 1
        padded_diag = diag + [0.0] * (slots - d)
        prod = engine.mul_plain(rotated, padded_diag, auto_rescale=True)
        pt_mults += 1
        if acc is None:
            acc = prod
        else:
            acc = engine.add(acc, prod)
            adds += 1

    assert acc is not None
    stats = MatVecStats(
        strategy="diagonal_simd",
        dim=d,
        ciphertext_inputs=1,
        rotations=rotations,
        pt_ct_mults=pt_mults,
        additions=adds,
        result_level=acc.level,
    )
    return acc, stats


def encrypt_cyclic_vector(engine: EducationalCKKS, x: np.ndarray) -> Ciphertext:
    """Encrypt vector x tiled across slots so cyclic rotations wrap mod len(x)."""
    d = len(x)
    slots = engine.params.slots
    if slots % d != 0:
        raise ValueError(f"Vector length {d} must divide slot count {slots} for cyclic wrap")
    tiled = [float(x[i % d]) for i in range(slots)]
    return engine.encrypt(tiled)


def matmul_diagonal(
    engine: EducationalCKKS,
    w: np.ndarray,
    enc_cols: List[Ciphertext],
) -> List[Ciphertext]:
    """Compute encrypted W @ X where each column of X is a tiled ciphertext."""
    return [matvec_diagonal(engine, w, col_ct)[0] for col_ct in enc_cols]
