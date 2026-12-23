"""Comprehensive unit tests for OpenCKKS Matrix Lab."""

from __future__ import annotations

import numpy as np
import pytest

from openckks.ckks import CKKSParams, EducationalCKKS
from openckks.encoding import CKKSEncoder
from openckks.inference import run_encrypted_layer_demo
from openckks.matrix import (
    decrypt_vector_naive,
    encrypt_cyclic_vector,
    encrypt_vector_naive,
    matmul_diagonal,
    matvec_diagonal,
    matvec_naive,
)
from openckks.ring import mod_center, poly_add, poly_automorphism, poly_mul


def test_ring_mul_negacyclic() -> None:
    # In Z_17[X]/(X^4 + 1), X^3 * X = X^4 = -1 = 16 mod 17
    q = 17
    a = [0, 0, 0, 1]
    b = [0, 1, 0, 0]
    prod = poly_mul(a, b, q)
    assert prod == [16, 0, 0, 0]


def test_ring_automorphism_preserves_mul() -> None:
    q = 97
    a = [1, 2, 3, 4]
    b = [5, 0, 2, 1]
    k = 5
    lhs = poly_automorphism(poly_mul(a, b, q), k, q)
    rhs = poly_mul(poly_automorphism(a, k, q), poly_automorphism(b, k, q), q)
    assert lhs == rhs


def test_ring_add_and_center() -> None:
    q = 11
    a = [2, 9, 5, 0]
    b = [3, 4, 8, 1]
    s = poly_add(a, b, q)
    assert s == [5, 2, 2, 1]
    assert mod_center([0, 5, 6, 10], q) == [0, 5, -5, -1]


def test_encoder_roundtrip() -> None:
    enc = CKKSEncoder(n=16)
    scale = 2.0**24
    q = 1 << 60
    vec = np.array([1.25, -0.75, 3.14159, 0.0, 2.5, -1.5, 0.33, 4.2])
    poly = enc.encode(vec, scale=scale, q=q)
    dec = enc.decode(poly, scale=scale, q=q)
    assert np.max(np.abs(dec - vec)) < 1e-5


def test_encrypt_decrypt_roundtrip() -> None:
    params = CKKSParams(n=16, scale=2.0**24, num_levels=3, base_modulus_bits=40, seed=1)
    engine = EducationalCKKS(params)
    vec = np.array([0.5, -1.25, 2.75, 0.0, 1.1, -0.9, 3.3, -2.2])
    ct = engine.encrypt(vec)
    dec = engine.decrypt(ct)
    assert np.max(np.abs(dec - vec)) < 1e-4


def test_homomorphic_add_and_sub() -> None:
    params = CKKSParams(n=16, scale=2.0**24, num_levels=3, base_modulus_bits=40, seed=2)
    engine = EducationalCKKS(params)
    x = np.array([1.5, -2.0, 3.25, 0.5, -0.75, 4.0, 1.2, -1.8])
    y = np.array([0.5, 1.25, -1.0, 2.5, 0.25, -3.0, 0.8, 1.8])
    ct_x = engine.encrypt(x)
    ct_y = engine.encrypt(y)

    assert np.max(np.abs(engine.decrypt(engine.add(ct_x, ct_y)) - (x + y))) < 1e-4
    assert np.max(np.abs(engine.decrypt(engine.sub(ct_x, ct_y)) - (x - y))) < 1e-4


def test_homomorphic_mul_plain_and_rescale() -> None:
    params = CKKSParams(n=16, scale=2.0**24, num_levels=3, base_modulus_bits=40, seed=3)
    engine = EducationalCKKS(params)
    x = np.array([1.0, -2.0, 0.5, 3.0, -1.5, 2.5, 0.25, -0.75])
    p = np.array([0.5, 1.5, -2.0, 0.25, 2.0, -0.5, 4.0, 1.0])
    ct_x = engine.encrypt(x)
    ct_prod = engine.mul_plain(ct_x, p, auto_rescale=True)
    assert ct_prod.level == ct_x.level - 1
    assert np.max(np.abs(engine.decrypt(ct_prod) - (x * p))) < 1e-3


def test_homomorphic_ct_ct_mul_and_relin() -> None:
    params = CKKSParams(n=16, scale=2.0**24, num_levels=3, base_modulus_bits=40, seed=4)
    engine = EducationalCKKS(params)
    x = np.array([1.2, -0.8, 2.0, 0.5, -1.5, 0.3, 1.7, -0.4])
    y = np.array([0.5, 1.5, -0.75, 2.0, 0.4, -1.0, 0.6, 2.5])
    ct_x = engine.encrypt(x)
    ct_y = engine.encrypt(y)
    ct_prod = engine.mul(ct_x, ct_y, auto_rescale=True)
    assert ct_prod.level == ct_x.level - 1
    assert np.max(np.abs(engine.decrypt(ct_prod) - (x * y))) < 1e-3


def test_slot_rotation_cyclic() -> None:
    params = CKKSParams(n=16, scale=2.0**24, num_levels=3, base_modulus_bits=40, seed=5)
    engine = EducationalCKKS(params)
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    ct = engine.encrypt(x)
    for step in (1, 2, 3, 5):
        rot = engine.rotate(ct, step)
        expected = np.roll(x, -step)
        assert np.max(np.abs(engine.decrypt(rot) - expected)) < 1e-3


def test_matvec_naive_vs_diagonal_equivalence() -> None:
    params = CKKSParams(n=16, scale=2.0**24, num_levels=3, base_modulus_bits=40, seed=6)
    engine = EducationalCKKS(params)
    rng = np.random.default_rng(6)
    d = 4
    w = rng.uniform(-1.0, 1.0, size=(d, d))
    x = rng.uniform(-1.0, 1.0, size=d)
    expected = w @ x

    enc_naive = encrypt_vector_naive(engine, x)
    out_naive, stats_naive = matvec_naive(engine, w, enc_naive)
    dec_naive = decrypt_vector_naive(engine, out_naive)

    enc_diag = encrypt_cyclic_vector(engine, x)
    out_diag, stats_diag = matvec_diagonal(engine, w, enc_diag)
    dec_diag = engine.decrypt(out_diag)[:d]

    assert np.max(np.abs(dec_naive - expected)) < 1e-3
    assert np.max(np.abs(dec_diag - expected)) < 1e-3
    assert stats_diag.ciphertext_inputs == 1
    assert stats_naive.ciphertext_inputs == d
    assert stats_diag.pt_ct_mults == d
    assert stats_naive.pt_ct_mults == d * d


def test_matmul_diagonal_columns() -> None:
    params = CKKSParams(n=16, scale=2.0**24, num_levels=3, base_modulus_bits=40, seed=8)
    engine = EducationalCKKS(params)
    rng = np.random.default_rng(8)
    d = 4
    w = rng.uniform(-0.8, 0.8, size=(d, d))
    mat_x = rng.uniform(-0.8, 0.8, size=(d, 3))
    expected = w @ mat_x

    enc_cols = [encrypt_cyclic_vector(engine, mat_x[:, c]) for c in range(mat_x.shape[1])]
    out_cols = matmul_diagonal(engine, w, enc_cols)
    dec = np.column_stack([engine.decrypt(ct)[:d] for ct in out_cols])
    assert np.max(np.abs(dec - expected)) < 1e-3


def test_encrypted_ai_layer_demo() -> None:
    res = run_encrypted_layer_demo(n=32, dim=8, seed=7)
    assert res.max_abs_error < 1e-2
    assert res.final_level == 1
