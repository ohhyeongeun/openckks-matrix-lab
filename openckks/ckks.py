"""Educational RLWE-based CKKS approximate homomorphic encryption scheme.

Implements:
- Key generation (secret key, public key, relinearization key, rotation keys)
- SIMD encoding/encryption & decryption/decoding
- Homomorphic addition, subtraction, plaintext-ciphertext multiply
- Ciphertext-ciphertext multiply with relinearization
- Rescaling (rounding division by scale factor Delta, the 4th-gen CKKS hallmark)
- Slot rotation via Galois automorphism + key switching
- Polynomial evaluation (e.g., neural network activation approximations)

SECURITY DISCLAIMER:
This implementation uses small default parameters (e.g., N=32/64) and standard
Python PRNG/non-constant-time arithmetic for clarity and speed in education and
prototyping. It does NOT provide 128-bit cryptographic security and must NEVER
be used to protect real sensitive data. For production FHE, use audited libraries
such as HEaaN, OpenFHE, Lattigo, or Microsoft SEAL.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from openckks.encoding import CKKSEncoder
from openckks.ring import (
    is_power_of_two,
    mod_center,
    poly_add,
    poly_automorphism,
    poly_div_round,
    poly_mul,
    poly_neg,
    poly_sub,
)


@dataclass(frozen=True)
class CKKSParams:
    """Parameters for the educational CKKS scheme."""

    n: int = 32
    scale: float = 2.0**24
    num_levels: int = 4
    base_modulus_bits: int = 40
    noise_std: float = 1.5
    seed: Optional[int] = 42

    def __post_init__(self) -> None:
        if not is_power_of_two(self.n) or self.n < 4:
            raise ValueError("n must be a power of 2 >= 4")
        if self.num_levels < 1:
            raise ValueError("num_levels must be >= 1")
        if self.scale <= 1.0:
            raise ValueError("scale must be > 1.0")

    @property
    def slots(self) -> int:
        return self.n // 2

    @property
    def delta_int(self) -> int:
        return int(round(self.scale))

    def modulus_chain(self) -> List[int]:
        """Build modulus chain q_0 < q_1 < ... < q_L where q_l = q_0 * Delta^l."""
        q0 = 1 << self.base_modulus_bits
        d = self.delta_int
        return [q0 * (d**l) for l in range(self.num_levels + 1)]


@dataclass
class Ciphertext:
    """A CKKS ciphertext ct = (c0, c1) in R_q^2 with current scale and level."""

    c0: List[int]
    c1: List[int]
    scale: float
    level: int

    def serialized_bits(self, q: int) -> int:
        """Approximate raw bit size of the ciphertext (2 * N * ceil(log2(q)))."""
        return 2 * len(self.c0) * max(1, q.bit_length())


@dataclass
class Plaintext:
    """Encoded CKKS plaintext polynomial at a given scale and level."""

    poly: List[int]
    scale: float
    level: int


class EducationalCKKS:
    """Self-contained educational CKKS engine with relinearization & rotation."""

    def __init__(self, params: CKKSParams | None = None) -> None:
        self.params = params or CKKSParams()
        self.encoder = CKKSEncoder(self.params.n)
        self.moduli = self.params.modulus_chain()
        self.max_level = self.params.num_levels
        self.q_top = self.moduli[self.max_level]
        # Auxiliary modulus P for raised-modulus key switching / relinearization.
        self.aux_p = self.q_top * (1 << 20)
        self._rng = random.Random(self.params.seed)

        # Generate keys
        self.sk = self._sample_ternary()
        self.pk = self._keygen_public()
        self.rlk = self._keygen_relin()
        self._rot_keys: Dict[int, Tuple[List[int], List[int]]] = {}

    def _sample_ternary(self) -> List[int]:
        return [self._rng.choice((-1, 0, 1)) for _ in range(self.params.n)]

    def _sample_noise(self) -> List[int]:
        std = self.params.noise_std
        return [int(round(self._rng.gauss(0.0, std))) for _ in range(self.params.n)]

    def _sample_uniform(self, q: int) -> List[int]:
        return [self._rng.randrange(0, q) for _ in range(self.params.n)]

    def _keygen_public(self) -> Tuple[List[int], List[int]]:
        q = self.q_top
        a = self._sample_uniform(q)
        e = self._sample_noise()
        neg_as = poly_neg(poly_mul(a, self.sk, q), q)
        b = poly_add(neg_as, [c % q for c in e], q)
        return (b, a)

    def _keygen_switching(self, target_sk_centered: List[int]) -> Tuple[List[int], List[int]]:
        pq = self.aux_p * self.q_top
        a = self._sample_uniform(pq)
        e = self._sample_noise()
        neg_as = poly_neg(poly_mul(a, self.sk, pq), pq)
        p_target = [(self.aux_p * c) % pq for c in target_sk_centered]
        b = poly_add(poly_add(neg_as, [c % pq for c in e], pq), p_target, pq)
        return (b, a)

    def _keygen_relin(self) -> Tuple[List[int], List[int]]:
        s2_mod = poly_mul(self.sk, self.sk, self.aux_p * self.q_top)
        s2_centered = mod_center(s2_mod, self.aux_p * self.q_top)
        return self._keygen_switching(s2_centered)

    def generate_rotation_key(self, step: int) -> None:
        """Precompute Galois key-switching key for cyclic slot rotation by `step`."""
        step = step % self.params.slots
        if step == 0 or step in self._rot_keys:
            return
        k = pow(5, step, 2 * self.params.n)
        pq = self.aux_p * self.q_top
        sk_auto = poly_automorphism(self.sk, k, pq)
        sk_auto_centered = mod_center(sk_auto, pq)
        self._rot_keys[step] = self._keygen_switching(sk_auto_centered)

    def encode(
        self,
        values: Sequence[float | complex],
        level: Optional[int] = None,
        scale: Optional[float] = None,
    ) -> Plaintext:
        lvl = self.max_level if level is None else level
        scl = self.params.scale if scale is None else scale
        q = self.moduli[lvl]
        poly = self.encoder.encode(values, scl, q)
        return Plaintext(poly=poly, scale=scl, level=lvl)

    def encrypt_plaintext(self, pt: Plaintext) -> Ciphertext:
        q = self.moduli[pt.level]
        v = self._sample_ternary()
        e0 = self._sample_noise()
        e1 = self._sample_noise()
        b_top, a_top = self.pk
        b = [c % q for c in mod_center(b_top, self.q_top)]
        a = [c % q for c in mod_center(a_top, self.q_top)]

        vb = poly_mul(v, b, q)
        va = poly_mul(v, a, q)
        c0 = poly_add(poly_add(vb, pt.poly, q), [c % q for c in e0], q)
        c1 = poly_add(va, [c % q for c in e1], q)
        return Ciphertext(c0=c0, c1=c1, scale=pt.scale, level=pt.level)

    def encrypt(
        self,
        values: Sequence[float | complex],
        level: Optional[int] = None,
        scale: Optional[float] = None,
    ) -> Ciphertext:
        return self.encrypt_plaintext(self.encode(values, level=level, scale=scale))

    def decrypt(self, ct: Ciphertext, real_only: bool = True) -> np.ndarray:
        q = self.moduli[ct.level]
        c1s = poly_mul(ct.c1, self.sk, q)
        m = poly_add(ct.c0, c1s, q)
        return self.encoder.decode(m, ct.scale, q, real_only=real_only)

    def _align_level(self, a: Ciphertext, b: Ciphertext) -> Tuple[Ciphertext, Ciphertext]:
        if a.level == b.level:
            return a, b
        target = min(a.level, b.level)
        return self.mod_switch_to(a, target), self.mod_switch_to(b, target)

    def mod_switch_to(self, ct: Ciphertext, target_level: int) -> Ciphertext:
        """Drop modulus from ct.level down to target_level without changing scale."""
        if target_level > ct.level:
            raise ValueError(f"Cannot switch up from level {ct.level} to {target_level}")
        if target_level == ct.level:
            return ct
        q_old = self.moduli[ct.level]
        q_new = self.moduli[target_level]
        c0 = [c % q_new for c in mod_center(ct.c0, q_old)]
        c1 = [c % q_new for c in mod_center(ct.c1, q_old)]
        return Ciphertext(c0=c0, c1=c1, scale=ct.scale, level=target_level)

    def rescale(self, ct: Ciphertext) -> Ciphertext:
        """CKKS rescale: divide ciphertext by Delta and drop one modulus level."""
        if ct.level == 0:
            raise ValueError("Cannot rescale at level 0 (no modulus levels left)")
        q_old = self.moduli[ct.level]
        q_new = self.moduli[ct.level - 1]
        d = self.params.delta_int
        c0_centered = mod_center(ct.c0, q_old)
        c1_centered = mod_center(ct.c1, q_old)
        c0_new = poly_div_round(c0_centered, d, q_new)
        c1_new = poly_div_round(c1_centered, d, q_new)
        return Ciphertext(
            c0=c0_new,
            c1=c1_new,
            scale=ct.scale / float(d),
            level=ct.level - 1,
        )

    def add(self, a: Ciphertext, b: Ciphertext) -> Ciphertext:
        """Homomorphic ciphertext-ciphertext addition."""
        a, b = self._align_level(a, b)
        q = self.moduli[a.level]
        return Ciphertext(
            c0=poly_add(a.c0, b.c0, q),
            c1=poly_add(a.c1, b.c1, q),
            scale=a.scale,
            level=a.level,
        )

    def add_plain(self, ct: Ciphertext, values: Sequence[float | complex]) -> Ciphertext:
        """Homomorphic ciphertext + plaintext vector addition."""
        q = self.moduli[ct.level]
        pt = self.encode(values, level=ct.level, scale=ct.scale)
        return Ciphertext(
            c0=poly_add(ct.c0, pt.poly, q),
            c1=list(ct.c1),
            scale=ct.scale,
            level=ct.level,
        )

    def sub(self, a: Ciphertext, b: Ciphertext) -> Ciphertext:
        """Homomorphic ciphertext-ciphertext subtraction."""
        a, b = self._align_level(a, b)
        q = self.moduli[a.level]
        return Ciphertext(
            c0=poly_sub(a.c0, b.c0, q),
            c1=poly_sub(a.c1, b.c1, q),
            scale=a.scale,
            level=a.level,
        )

    def mul_plain(
        self,
        ct: Ciphertext,
        values: Sequence[float | complex],
        auto_rescale: bool = True,
    ) -> Ciphertext:
        """Homomorphic plaintext-ciphertext multiplication (+ optional rescale)."""
        q = self.moduli[ct.level]
        pt = self.encode(values, level=ct.level, scale=self.params.scale)
        out = Ciphertext(
            c0=poly_mul(ct.c0, pt.poly, q),
            c1=poly_mul(ct.c1, pt.poly, q),
            scale=ct.scale * pt.scale,
            level=ct.level,
        )
        return self.rescale(out) if auto_rescale and out.level > 0 else out

    def _key_switch(
        self,
        poly_in: List[int],
        swk: Tuple[List[int], List[int]],
        q: int,
    ) -> Tuple[List[int], List[int]]:
        """Key switch using raised auxiliary modulus P: (c0, c1) encrypting poly_in * target_sk."""
        pq = self.aux_p * self.q_top
        p_q = self.aux_p * q
        centered = mod_center(poly_in, q)
        b_swk = [c % p_q for c in mod_center(swk[0], pq)]
        a_swk = [c % p_q for c in mod_center(swk[1], pq)]

        u0_pq = poly_mul([c % p_q for c in centered], b_swk, p_q)
        u1_pq = poly_mul([c % p_q for c in centered], a_swk, p_q)

        u0 = poly_div_round(mod_center(u0_pq, p_q), self.aux_p, q)
        u1 = poly_div_round(mod_center(u1_pq, p_q), self.aux_p, q)
        return (u0, u1)

    def mul(self, a: Ciphertext, b: Ciphertext, auto_rescale: bool = True) -> Ciphertext:
        """Homomorphic ciphertext-ciphertext multiplication with relinearization."""
        a, b = self._align_level(a, b)
        q = self.moduli[a.level]

        d0 = poly_mul(a.c0, b.c0, q)
        d1 = poly_add(poly_mul(a.c0, b.c1, q), poly_mul(a.c1, b.c0, q), q)
        d2 = poly_mul(a.c1, b.c1, q)

        ks0, ks1 = self._key_switch(d2, self.rlk, q)
        out = Ciphertext(
            c0=poly_add(d0, ks0, q),
            c1=poly_add(d1, ks1, q),
            scale=a.scale * b.scale,
            level=a.level,
        )
        return self.rescale(out) if auto_rescale and out.level > 0 else out

    def rotate(self, ct: Ciphertext, step: int) -> Ciphertext:
        """Cyclically rotate SIMD slots left by `step` (ct'[i] = ct[(i + step) % slots])."""
        step = step % self.params.slots
        if step == 0:
            return ct
        self.generate_rotation_key(step)
        q = self.moduli[ct.level]
        k = pow(5, step, 2 * self.params.n)

        c0_auto = poly_automorphism(ct.c0, k, q)
        c1_auto = poly_automorphism(ct.c1, k, q)
        ks0, ks1 = self._key_switch(c1_auto, self._rot_keys[step], q)
        return Ciphertext(
            c0=poly_add(c0_auto, ks0, q),
            c1=ks1,
            scale=ct.scale,
            level=ct.level,
        )

    def eval_quadratic(self, ct: Ciphertext, c0: float, c1: float, c2: float) -> Ciphertext:
        """Evaluate c0 + c1*x + c2*x^2 on encrypted SIMD slots."""
        # Branch 1: c2 * x^2 (consumes 2 levels if auto_rescale on both)
        x2 = self.mul(ct, ct, auto_rescale=True)
        term2 = self.mul_plain(x2, [c2] * self.params.slots, auto_rescale=True)
        # Branch 2: c1 * x (consumes 1 level)
        term1 = self.mul_plain(ct, [c1] * self.params.slots, auto_rescale=True)
        # Align and sum
        total = self.add(term1, term2)
        return self.add_plain(total, [c0] * self.params.slots)
