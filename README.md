# OpenCKKS Matrix Lab

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Lean 4.37.1](https://img.shields.io/badge/Lean-4.37.1-informational.svg)](lean/HomomorphicInvariants.lean)

> **Security Warning / 보안 경고**:  
> This repository is an **educational and research prototype** written in pure Python + NumPy (small parameters `N = 16..64`, non-constant-time arithmetic, seeded PRNG). It is **NOT** production cryptography and must **NOT** be used to protect real sensitive data. See [SECURITY.md](SECURITY.md).

---

## 한국어 소개

**OpenCKKS Matrix Lab**은 지디넷코리아(ZDNet Korea)의 아래 인터뷰 기사를 계기로 설계·구현한 **오픈소스(MIT) 교육·연구용 동형암호(Homomorphic Encryption) 실습 및 벤치마크 저장소**입니다.

### 출처 기사 (Source Attribution)
- **제목**: `[보안리더] 천정희 서울대 교수 "동형암호, 4세대부터 우리가 세계 최고"`
- **매체 / 기자**: 지디넷코리아 (ZDNet Korea) / 방은주 기자
- **발행일**: 2026-05-05 (수정 2026-05-06)
- **URL**: <https://zdnet.co.kr/view/?no=20260505092858>
- **기사 핵심 맥락**:
  - 기존 암호는 `암호화 → 복호화 → 계산 → 재암호화` 절차를 거치지만, 동형암호는 **복호화 없이 암호화 상태에서 연산**(`암호화 → 계산 → 결과 복호화`)을 수행합니다.
  - 한국(서울대 천정희 교수 연구팀)이 개발한 **4세대 동형암호 CKKS**(Cheon–Kim–Kim–Song, 2017)는 반올림·나눗셈(rescale) 기반 근사 실수 연산을 가능하게 했습니다.
  - 이어 발표된 **4.5세대 CKKS+**(CRYPTO 2024, Bae–Cheon–Hanrot–Park–Stehlé, *"Plaintext-Ciphertext Matrix Multiplication and FHE Bootstrapping: Fast and Fused"*)는 암호화된 **행렬 연산(Matrix Multiplication)** 을 크게 가속해 실시간 AI·LLM 추론 보호의 기반을 열었습니다.
  - 본 저장소는 원문 기사의 저작권 텍스트를 복제하지 않으며, 기사에서 다룬 **CKKS(근사 연산·rescale) → SIMD 대각 행렬 곱셈 → 암호화 AI 레이어 추론** 흐름을 독립적인 오픈소스 코드로 재현합니다.

### 구현 내용

| 모듈 | 역할 |
| --- | --- |
| `openckks/ring.py` | 순환 다항식 환 $R_q = \mathbb{Z}_q[X]/(X^N + 1)$ 연산 (Python 임의정밀도 정수 기반, Galois 자기동형사상 $X \mapsto X^k$) |
| `openckks/encoding.py` | CKKS 정규 매장(Canonical Embedding) 기반 SIMD 인코더/디코더 ($N/2$ 슬롯, 스케일링 팩터 $\Delta$) |
| `openckks/ckks.py` | 교육용 RLWE 기반 CKKS 엔진 (`keygen`, `encrypt`, `decrypt`, `add`, `sub`, `mul_plain`, `mul`+재선형화, `rescale`, `rotate`, `eval_quadratic`) |
| `openckks/matrix.py` | **원소별 Naive 암호화 행렬곱** vs **대각 패킹(Halevi–Shoup 스타일) SIMD 행렬곱** 비교 및 배치 행렬곱(`W @ X`) |
| `openckks/inference.py` | 암호화 입력에 대한 **선형 계층($Wx + b$) + 2차 다항 활성화 근사($0.5 + 0.25u + 0.0625u^2$)** 데모 |
| `lean/HomomorphicInvariants.lean` | 순수 Lean 4.37.1(Mathlib 없음, `sorry` 0개, 커스텀 `axiom` 0개) 대수적 준동형 불변성 형식 검증 |
| `scripts/benchmark.py` | 실행 시간, 암호문 확장률, 최대/평균 절대오차를 측정하여 `data/benchmark_results.{json,csv}` 저장 |

### 실측 벤치마크 결과

아래 수치는 본 프로젝트의 `scripts/benchmark.py`를 Linux VM(Python 3.11.2, NumPy 2.1.3)에서 직접 실행해 측정한 값입니다. 원본 데이터는 [`data/benchmark_results.json`](data/benchmark_results.json) 및 [`data/benchmark_results.csv`](data/benchmark_results.csv)에 저장되어 있습니다.

| Ring `N` | Matrix `d` | 전략 | 입력 암호문 수 | 평문-암호문 곱셈 | 회전(rot) | 평가 시간 (ms) | 암호문 확장률 | 최대 절대오차 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 4 | `naive_elementwise` | 4 | 16 | 0 | 1.01 | 68.5x | `6.33e-07` |
| 16 | 4 | `diagonal_simd` | 1 | 4 | 3 | 0.56 | 17.1x | `1.51e-06` |
| 32 | 4 | `naive_elementwise` | 4 | 16 | 0 | 2.95 | 137.0x | `5.50e-06` |
| 32 | 4 | `diagonal_simd` | 1 | 4 | 3 | 1.62 | 34.2x | `1.82e-06` |
| 32 | 8 | `naive_elementwise` | 8 | 64 | 0 | 11.47 | 137.0x | `9.14e-06` |
| 32 | 8 | `diagonal_simd` | 1 | 8 | 7 | 3.49 | 17.1x | `9.12e-06` |
| 64 | 8 | `naive_elementwise` | 8 | 64 | 0 | 41.27 | 274.0x | `4.01e-06` |
| 64 | 8 | `diagonal_simd` | 1 | 8 | 7 | 12.56 | 34.2x | `9.16e-06` |

- **암호화 AI 레이어 데모 (`N=32, d=8`)**: 선형 계층 + 2차 활성화 근사 → `max_abs_error = 6.05e-07`, `mean_abs_error = 2.64e-07`, `final_level = 1`
- **테스트 & 검증**: `pytest -v` **12/12 통과**, `lean lean/HomomorphicInvariants.lean` **통과 (에러 0, `sorry` 0)**

---

## English Overview

**OpenCKKS Matrix Lab** is a zero-bloat, MIT-licensed educational Python + NumPy prototype implementing core mechanics of 4th-generation **CKKS** approximate homomorphic encryption (canonical embedding, RLWE encryption, relinearization, rescaling, Galois slot rotation) and comparing **naive element-wise** vs. **diagonal SIMD-packed (Halevi–Shoup style)** encrypted matrix-vector multiplication, plus a small encrypted AI inference layer proxy.

It is inspired by the May 5, 2026 [ZDNet Korea interview](https://zdnet.co.kr/view/?no=20260505092858) with Prof. Jung Hee Cheon (Seoul National University) on CKKS and 4.5th-gen CKKS+ matrix multiplication acceleration (CRYPTO 2024: Bae, Cheon, Hanrot, Park, Stehlé).

### Quick Start

```bash
git clone https://github.com/ohhyeongeun/openckks-matrix-lab.git
cd openckks-matrix-lab
python3 -m pip install -e ".[dev]"

# Run unit tests
pytest -v

# Reproduce benchmark JSON/CSV
python3 scripts/benchmark.py

# Optional: verify pure Lean 4 algebraic homomorphism invariants
lean lean/HomomorphicInvariants.lean
```

### Dependencies
- Runtime: `numpy>=1.24` (zero proprietary or closed-source dependencies)
- Dev: `pytest>=7.0`
- Optional formal check: Lean `4.37.1` (pure core, zero Mathlib)

### Limitations & Formal Verification Scope
- **No bootstrapping**: Multiplicative depth is fixed by `num_levels`.
- **Schoolbook polynomial multiply ($O(N^2)$)**: Chosen for clarity rather than NTT ($O(N \log N)$).
- **Lean 4 scope**: `lean/HomomorphicInvariants.lean` verifies exact *internal algebraic homomorphism* invariants (`decrypt_hAdd`, `decrypt_hScale`, `hAdd_comm`, `hAdd_assoc`, `decrypt_affine`, `decrypt_dot2`). It does **not** prove RLWE cryptographic hardness, approximate rounding error bounds, or side-channel security.

---

## Author & Attribution

- **Author**: Hyeon-Geun Oh (오현근) — GitHub: [@ohhyeongeun](https://github.com/ohhyeongeun) — ORCID: [0009-0007-6327-2520](https://orcid.org/0009-0007-6327-2520)
- **License**: [MIT](LICENSE)
- **Source Article**: ZDNet Korea, *"천정희 서울대 교수 '동형암호, 4세대부터 우리가 세계 최고'"* (2026-05-05), <https://zdnet.co.kr/view/?no=20260505092858>
- **AI-Assistance Disclosure**: This repository's code structure, tests, benchmark script, Lean 4 invariant proof, and bilingual documentation were drafted and verified with AI assistance (Gemini) under user direction, with all test runs, benchmark outputs, and Lean 4 checks executed directly in a live sandbox environment.
