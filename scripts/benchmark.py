"""Reproducible benchmark measuring runtime, ciphertext expansion, and error.

Writes real measured outputs to:
- data/benchmark_results.json
- data/benchmark_results.csv
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openckks.ckks import CKKSParams, EducationalCKKS
from openckks.inference import run_encrypted_layer_demo
from openckks.matrix import (
    decrypt_vector_naive,
    encrypt_cyclic_vector,
    encrypt_vector_naive,
    matvec_diagonal,
    matvec_naive,
)


def run_benchmark() -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    configs = [
        (16, 4),
        (32, 4),
        (32, 8),
        (64, 8),
    ]

    for n, dim in configs:
        params = CKKSParams(n=n, scale=2.0**24, num_levels=4, base_modulus_bits=40, seed=42)
        t0 = time.perf_counter()
        engine = EducationalCKKS(params)
        # Pre-generate rotation keys needed for diagonal method
        for k in range(1, dim):
            engine.generate_rotation_key(k)
        keygen_ms = (time.perf_counter() - t0) * 1000.0

        rng = np.random.default_rng(42)
        w = rng.uniform(-0.8, 0.8, size=(dim, dim))
        x = rng.uniform(-0.8, 0.8, size=dim)
        expected = w @ x

        # Plaintext baseline
        t0 = time.perf_counter()
        _ = w @ x
        plain_ms = (time.perf_counter() - t0) * 1000.0

        # Naive element-wise encrypted matvec
        t0 = time.perf_counter()
        enc_naive = encrypt_vector_naive(engine, x)
        enc_naive_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        out_naive, stats_naive = matvec_naive(engine, w, enc_naive)
        eval_naive_ms = (time.perf_counter() - t0) * 1000.0

        dec_naive = decrypt_vector_naive(engine, out_naive)
        err_naive = np.abs(dec_naive - expected)

        q_top = engine.moduli[params.num_levels]
        plain_bits = dim * 64  # float64 baseline
        naive_ct_bits = sum(ct.serialized_bits(q_top) for ct in enc_naive)

        results.append(
            {
                "ring_n": n,
                "slots": params.slots,
                "matrix_dim": dim,
                "strategy": "naive_elementwise",
                "ciphertext_count": stats_naive.ciphertext_inputs,
                "rotations": stats_naive.rotations,
                "pt_ct_mults": stats_naive.pt_ct_mults,
                "keygen_ms": round(keygen_ms, 3),
                "encrypt_ms": round(enc_naive_ms, 3),
                "eval_ms": round(eval_naive_ms, 3),
                "plaintext_ms": round(plain_ms, 5),
                "max_abs_error": float(f"{np.max(err_naive):.3e}"),
                "mean_abs_error": float(f"{np.mean(err_naive):.3e}"),
                "ct_expansion_ratio": round(naive_ct_bits / plain_bits, 2),
                "input_ct_bytes": naive_ct_bits // 8,
            }
        )

        # Diagonal SIMD-packed encrypted matvec
        t0 = time.perf_counter()
        enc_diag = encrypt_cyclic_vector(engine, x)
        enc_diag_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        out_diag, stats_diag = matvec_diagonal(engine, w, enc_diag)
        eval_diag_ms = (time.perf_counter() - t0) * 1000.0

        dec_diag = engine.decrypt(out_diag)[:dim]
        err_diag = np.abs(dec_diag - expected)
        diag_ct_bits = enc_diag.serialized_bits(q_top)

        results.append(
            {
                "ring_n": n,
                "slots": params.slots,
                "matrix_dim": dim,
                "strategy": "diagonal_simd",
                "ciphertext_count": stats_diag.ciphertext_inputs,
                "rotations": stats_diag.rotations,
                "pt_ct_mults": stats_diag.pt_ct_mults,
                "keygen_ms": round(keygen_ms, 3),
                "encrypt_ms": round(enc_diag_ms, 3),
                "eval_ms": round(eval_diag_ms, 3),
                "plaintext_ms": round(plain_ms, 5),
                "max_abs_error": float(f"{np.max(err_diag):.3e}"),
                "mean_abs_error": float(f"{np.mean(err_diag):.3e}"),
                "ct_expansion_ratio": round(diag_ct_bits / plain_bits, 2),
                "input_ct_bytes": diag_ct_bits // 8,
            }
        )

    ai_demo = run_encrypted_layer_demo(n=32, dim=8, seed=7)
    payload = {
        "project": "openckks-matrix-lab",
        "disclaimer": (
            "Educational pure-Python/NumPy prototype with small parameters (N=16..64). "
            "NOT production cryptography and NOT comparable to audited C++/RNS libraries."
        ),
        "source_article": {
            "title": '[보안리더] 천정희 서울대 교수 "동형암호, 4세대부터 우리가 세계 최고"',
            "outlet": "ZDNet Korea",
            "author": "방은주 기자",
            "published": "2026-05-05T09:28:00+09:00",
            "url": "https://zdnet.co.kr/view/?no=20260505092858",
        },
        "matvec_benchmarks": results,
        "encrypted_ai_layer_demo": {
            "ring_n": 32,
            "dim": 8,
            "activation": "0.5 + 0.25*u + 0.0625*u^2",
            "max_abs_error": float(f"{ai_demo.max_abs_error:.3e}"),
            "mean_abs_error": float(f"{ai_demo.mean_abs_error:.3e}"),
            "final_level": ai_demo.final_level,
        },
    }

    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    json_path = data_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_path = data_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved {json_path} and {csv_path}")
    for row in results:
        print(
            f"N={row['ring_n']:2d} d={row['matrix_dim']:2d} {row['strategy']:18s} | "
            f"cts={row['ciphertext_count']:2d} mults={row['pt_ct_mults']:2d} rots={row['rotations']:2d} | "
            f"eval={row['eval_ms']:7.2f} ms | exp={row['ct_expansion_ratio']:6.1f}x | "
            f"max_err={row['max_abs_error']:.2e}"
        )
    print(
        f"AI layer demo (N=32, d=8): max_err={ai_demo.max_abs_error:.2e}, "
        f"mean_err={ai_demo.mean_abs_error:.2e}, final_level={ai_demo.final_level}"
    )
    return payload


if __name__ == "__main__":
    run_benchmark()
