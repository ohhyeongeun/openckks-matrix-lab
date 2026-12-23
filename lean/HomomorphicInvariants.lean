/-
  OpenCKKS Matrix Lab — Algebraic Homomorphism Invariants (Lean 4.37.1)

  Pure Lean 4 verification (0 sorry, 0 custom axioms, zero Mathlib dependency).
  NOTE: This checks internal *algebraic homomorphism* invariants over a
  commutative ring model (representing exact message/ciphertext structure).
  It does NOT prove RLWE cryptographic hardness, approximate rounding error
  bounds, or side-channel resistance.
-/

namespace OpenCKKS

/-- Abstract two-component ciphertext pair (c0, c1) over integers. -/
structure CipherPair where
  c0 : Int
  c1 : Int
  deriving Repr, DecidableEq

/-- Component-wise homomorphic addition. -/
def hAdd (a b : CipherPair) : CipherPair :=
  ⟨a.c0 + b.c0, a.c1 + b.c1⟩

/-- Plaintext-scalar homomorphic multiplication. -/
def hScale (k : Int) (a : CipherPair) : CipherPair :=
  ⟨k * a.c0, k * a.c1⟩

/-- Linear decryption functional under secret key s: Dec_s(c0, c1) = c0 + c1 * s. -/
def decrypt (s : Int) (a : CipherPair) : Int :=
  a.c0 + a.c1 * s

/-- Theorem 1: Addition homomorphism — decrypt(a + b) = decrypt(a) + decrypt(b). -/
theorem decrypt_hAdd (s : Int) (a b : CipherPair) :
    decrypt s (hAdd a b) = decrypt s a + decrypt s b := by
  simp only [decrypt, hAdd]
  rw [Int.add_mul]
  omega

/-- Theorem 2: Scalar multiplication homomorphism — decrypt(k * a) = k * decrypt(a). -/
theorem decrypt_hScale (s k : Int) (a : CipherPair) :
    decrypt s (hScale k a) = k * decrypt s a := by
  simp only [decrypt, hScale]
  rw [Int.mul_add, Int.mul_assoc]

/-- Theorem 3: Homomorphic addition is commutative. -/
theorem hAdd_comm (a b : CipherPair) :
    hAdd a b = hAdd b a := by
  simp only [hAdd]
  congr 1 <;> omega

/-- Theorem 4: Homomorphic addition is associative. -/
theorem hAdd_assoc (a b c : CipherPair) :
    hAdd (hAdd a b) c = hAdd a (hAdd b c) := by
  simp only [hAdd]
  congr 1 <;> omega

/-- Theorem 5: Plaintext-ciphertext affine layer preserves linearity:
    decrypt(k * a + b) = k * decrypt(a) + decrypt(b). -/
theorem decrypt_affine (s k : Int) (a b : CipherPair) :
    decrypt s (hAdd (hScale k a) b) = k * decrypt s a + decrypt s b := by
  rw [decrypt_hAdd, decrypt_hScale]

/-- 2x2 homomorphic matrix-vector inner product invariant for a single row. -/
def dot2 (w0 w1 : Int) (x0 x1 : CipherPair) : CipherPair :=
  hAdd (hScale w0 x0) (hScale w1 x1)

/-- Theorem 6: Encrypted row dot product decrypts to exact plaintext dot product. -/
theorem decrypt_dot2 (s w0 w1 : Int) (x0 x1 : CipherPair) :
    decrypt s (dot2 w0 w1 x0 x1) = w0 * decrypt s x0 + w1 * decrypt s x1 := by
  unfold dot2
  rw [decrypt_hAdd, decrypt_hScale, decrypt_hScale]

end OpenCKKS
