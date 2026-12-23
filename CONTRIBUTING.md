# Contributing to OpenCKKS Matrix Lab

Thank you for your interest in contributing to **OpenCKKS Matrix Lab**!  
This project is an open-source (MIT) educational and research sandbox exploring approximate homomorphic encryption (CKKS, 4th gen) and SIMD-packed encrypted matrix multiplication (inspired by 4.5th-gen CKKS+ developments).

## Ways to Contribute

- **Algorithms & Benchmarks**: Add baby-step giant-step (BSGS) matrix multiplication, NTT polynomial multiplication ($O(N \log N)$), or Chebyshev/minimax polynomial activation approximations.
- **Tests & Edge Cases**: Expand `tests/test_openckks.py` with additional numerical stability checks, noise growth experiments, or parameter sweeps.
- **Formal Verification**: Extend `lean/HomomorphicInvariants.lean` with pure Lean 4 algebraic lemmas (no `sorry`, no custom `axiom`).
- **Documentation**: Improve Korean/English explanations, diagrams, or reproducible walkthroughs.

## Local Setup

```bash
git clone https://github.com/ohhyeongeun/openckks-matrix-lab.git
cd openckks-matrix-lab
python3 -m pip install -e ".[dev]"
pytest -v
python3 scripts/benchmark.py
```

If Lean 4 is installed:

```bash
lean lean/HomomorphicInvariants.lean
```

## Pull Request Guidelines

1. Keep dependencies minimal and open-source (no proprietary or closed-source libraries).
2. Never claim production cryptographic security for educational parameters or non-constant-time Python code.
3. Ensure `pytest -v` passes and include reproducible benchmark outputs if you change performance-critical paths.
4. Keep commits focused and well-described.

---

## 기여 안내 (한국어)

- 오픈소스(MIT) 프로젝트로, 비독점/오픈소스 의존성만 유지합니다.
- 교육·연구용 프로토타입 코드에 대해 실전 암호 보안(128비트 보안, 부채널 방어 등)을 보장한다고 표기하지 않습니다.
- PR 제출 전 `pytest -v` 통과를 확인해 주세요.
