"""Negacyclic polynomial ring arithmetic over R_q = Z_q[X] / (X^N + 1).

Uses Python arbitrary-precision integers so intermediate CKKS products
never silently overflow 64-bit integer bounds.
"""

from __future__ import annotations

from typing import List


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def mod_center(coeffs: List[int], q: int) -> List[int]:
    """Map coefficients from [0, q) into (-q/2, q/2]."""
    half = q // 2
    out: List[int] = []
    for c in coeffs:
        v = c % q
        if v > half:
            v -= q
        out.append(v)
    return out


def poly_mod(a: List[int], q: int) -> List[int]:
    """Reduce all coefficients modulo q into [0, q)."""
    return [c % q for c in a]


def poly_add(a: List[int], b: List[int], q: int) -> List[int]:
    """Add two polynomials in R_q."""
    return [(x + y) % q for x, y in zip(a, b)]


def poly_sub(a: List[int], b: List[int], q: int) -> List[int]:
    """Subtract two polynomials in R_q."""
    return [(x - y) % q for x, y in zip(a, b)]


def poly_neg(a: List[int], q: int) -> List[int]:
    """Negate a polynomial in R_q."""
    return [(-x) % q for x in a]


def poly_scalar_mul(a: List[int], k: int, q: int) -> List[int]:
    """Multiply a polynomial by an integer scalar in R_q."""
    return [(x * k) % q for x in a]


def poly_mul(a: List[int], b: List[int], q: int) -> List[int]:
    """Schoolbook negacyclic polynomial multiplication mod (X^N + 1, q).

    Complexity: O(N^2). Chosen for transparency and exact big-int semantics
    in an educational implementation; production CKKS uses NTT in O(N log N).
    """
    n = len(a)
    if len(b) != n:
        raise ValueError(f"Polynomial length mismatch: {n} vs {len(b)}")
    res = [0] * n
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if bj == 0:
                continue
            idx = i + j
            if idx < n:
                res[idx] += ai * bj
            else:
                res[idx - n] -= ai * bj
    return [c % q for c in res]


def poly_div_round(a: List[int], divisor: int, new_q: int) -> List[int]:
    """Centered division with nearest-integer rounding, reduced mod new_q."""
    if divisor <= 0:
        raise ValueError("divisor must be positive")
    half = divisor // 2
    out: List[int] = []
    for x in a:
        if x >= 0:
            q_val = (x + half) // divisor
        else:
            q_val = -(((-x) + half) // divisor)
        out.append(q_val % new_q)
    return out


def poly_automorphism(a: List[int], k: int, q: int) -> List[int]:
    """Apply Galois automorphism X -> X^k mod (X^N + 1, q) for odd k."""
    n = len(a)
    if k % 2 == 0:
        raise ValueError("Automorphism exponent k must be odd")
    two_n = 2 * n
    res = [0] * n
    for i, ai in enumerate(a):
        exp = (i * k) % two_n
        if exp < n:
            res[exp] = (res[exp] + ai) % q
        else:
            res[exp - n] = (res[exp - n] - ai) % q
    return res
