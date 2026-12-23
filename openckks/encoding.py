"""CKKS canonical embedding encoder and decoder (educational).

Maps a real/complex vector z in C^(N/2) into a polynomial m(X) in Z[X]/(X^N+1)
via evaluation at the primitive 2N-th roots of unity:
    zeta_j = exp(i * pi * (5^j mod 2N) / N),  j = 0, ..., N/2 - 1.

Using the generator 5 mod 2N orders slots so that the Galois automorphism
X -> X^(5^k) acts as a clean cyclic shift on the SIMD slots.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from openckks.ring import is_power_of_two, mod_center


class CKKSEncoder:
    """Canonical-embedding SIMD encoder for ring degree N (power of 2, >= 4)."""

    def __init__(self, n: int) -> None:
        if not is_power_of_two(n) or n < 4:
            raise ValueError(f"Ring degree N must be a power of 2 >= 4, got {n}")
        self.n = n
        self.slots = n // 2
        two_n = 2 * n

        # Powers of 5 mod 2N select the N/2 roots in the upper-half cyclic subgroup.
        self.rot_group = [pow(5, j, two_n) for j in range(self.slots)]
        self.roots = np.array(
            [np.exp(1j * np.pi * r / n) for r in self.rot_group],
            dtype=np.complex128,
        )

        # Full N x N Vandermonde matrix over {zeta_j} union {conj(zeta_j)}.
        all_roots = np.concatenate([self.roots, np.conj(self.roots)])
        exponents = np.arange(n, dtype=np.int64)[None, :]
        self._vandermonde = all_roots[:, None] ** exponents
        self._inv_vandermonde = np.linalg.inv(self._vandermonde)

    def encode(self, values: Sequence[float | complex], scale: float, q: int) -> List[int]:
        """Encode up to N/2 real/complex numbers into Z_q[X]/(X^N + 1)."""
        if len(values) > self.slots:
            raise ValueError(f"Too many values ({len(values)}) for {self.slots} slots")
        padded = np.zeros(self.slots, dtype=np.complex128)
        for i, v in enumerate(values):
            padded[i] = complex(v)

        full_vec = np.concatenate([padded, np.conj(padded)])
        coeffs_real = (self._inv_vandermonde @ full_vec).real
        scaled = np.rint(coeffs_real * scale).astype(object)
        return [int(c) % q for c in scaled]

    def decode(self, poly: Sequence[int], scale: float, q: int, real_only: bool = True) -> np.ndarray:
        """Decode a polynomial in Z_q[X]/(X^N + 1) back to N/2 slots."""
        if len(poly) != self.n:
            raise ValueError(f"Expected polynomial of length {self.n}, got {len(poly)}")
        centered = mod_center(list(poly), q)
        # Convert large Python ints to float safely after centering.
        coeffs_float = np.array([float(c) / scale for c in centered], dtype=np.float64)
        # Evaluate at zeta_j using Horner / Vandermonde slice.
        vals = self._vandermonde[: self.slots, :] @ coeffs_float
        if real_only:
            return vals.real.copy()
        return vals.copy()
