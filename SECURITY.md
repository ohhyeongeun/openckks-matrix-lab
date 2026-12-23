# Security Policy & Educational Disclaimer

## NOT for Production Use

**OpenCKKS Matrix Lab is strictly an educational and research prototype.** It must **NOT** be used to encrypt, store, transmit, or process real sensitive, personal, financial, medical, or classified data.

### Why this code is not production-safe

1. **Toy Parameters**: Default ring degrees (`N = 16, 32, 64`) are chosen for fast, transparent Python execution and do **not** provide 128-bit RLWE security (production CKKS typically requires `N >= 2^13`–`2^16` under Homomorphic Encryption Standard guidelines).
2. **Non-Constant-Time Arithmetic**: Python arbitrary-precision integer arithmetic and schoolbook polynomial multiplication leak timing information and are vulnerable to side-channel attacks.
3. **Standard PRNG**: Uses Python's `random.Random` for reproducible educational benchmarks rather than a cryptographically secure PRNG (`secrets` / OS CSPRNG).
4. **No Bootstrapping**: Multiplicative depth is bounded by `num_levels` (fixed modulus chain without CKKS bootstrapping).

### Recommended Production FHE Libraries

For real-world homomorphic encryption deployments, use audited, production-grade open-source libraries such as:
- [OpenFHE](https://github.com/openfheorg/openfhe-development)
- [Lattigo](https://github.com/tuneinsight/lattigo)
- [Microsoft SEAL](https://github.com/microsoft/SEAL)
- [HEaaN](https://heaan.it/) (commercial/academic ecosystem developed by CryptoLab / SNU)

## Reporting Bugs in Educational Code

If you spot a mathematical bug, numerical edge case, or documentation inaccuracy, please open a GitHub issue.
