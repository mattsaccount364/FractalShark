module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Execution
import Mathlib.Tactic.Ring

/-! B20 uses the B16 field, cached roots, inverse scale and 32-bit carry
protocol. Only packing and the signed gather depend on the digit width. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Wide
open FusedCarry ParallelCarry Spectral Products
open Montgomery (prime)

def limbs (offset : ℕ) : List ℤ → List ℤ
  | [] => []
  | x :: xs => addLimbs (place offset x) (limbs (offset + 20) xs)

theorem exact (o : ℕ) (xs : List ℤ) :
    value (limbs o xs) = decode 1048576 xs * 2^o := by
  induction xs generalizing o with
  | nil => simp [limbs, decode, value]
  | cons x xs ih =>
    rw [limbs, value_add, place_value, ih, decode, pow_add]
    norm_num
    ring

/-- Only the last five coefficient starts below a word's upper edge
can contribute. Clipping is done after computing this window. -/
theorem window {k i o : ℕ} (x : ℤ) (fit : x.natAbs < 2^64)
    (nz : word (place (o+20*k) x) i ≠ 0) :
    k ≤ ((i+1)*32-1-o)/20 ∧ ((i+1)*32-1-o)/20 < k+5 := by
  obtain ⟨_,_,_⟩ := (place_range x (o+20*k) i fit).resolve_left nz
  omega

def remaining20 (o i : ℕ) := min 5 (((i+1)*32 + 19 - o) / 20)

theorem range20 (xs : List ℤ) (o i : ℕ) (h : ∀ x ∈ xs, x.natAbs < 2^64) :
    (word (limbs o xs) i).natAbs ≤ remaining20 o i * 4294967295 := by
  induction xs generalizing o with
  | nil => simp [word, limbs]
  | cons x xs ih =>
    have tail := ih (o+20) (fun a ha => h a (by simp [ha]))
    rw [limbs, word_add]
    unfold remaining20 at tail ⊢
    rcases place_range x o i (h x (by simp)) with z | ⟨l,r,b⟩
    · rw [z, zero_add]
      exact tail.trans (Nat.mul_le_mul_right _ (by omega))
    · apply (Int.natAbs_add_le _ _).trans
      apply (Nat.add_le_add b tail).trans
      rw [Nat.add_comm, ← Nat.succ_mul]
      exact Nat.mul_le_mul_right _ (by omega)

theorem safe (xs linear : List ℤ) (o : ℕ) (h : ∀ x ∈ xs, x.natAbs < 2^64)
    (hl : ∀ i, (word linear i).natAbs ≤ 4294967295) :
    Safe (addLimbs (limbs o xs) linear) := by
  intro x hx
  obtain ⟨i,hi,rfl⟩ := List.getElem_of_mem hx
  have e : (addLimbs (limbs o xs) linear)[i] = word (limbs o xs) i + word linear i := by
    rw [← word_add]; simp [word, hi]
  have a := range20 xs o i h
  have b := hl i
  unfold remaining20 at a
  rw [e]
  unfold base
  omega

theorem eligible {s : ℕ} (cap : s ≤ 19) : admissible 20 (2^s) = true := by
  have h : (2:ℕ)^s ≤ 524288 := Nat.pow_le_pow_right (by decide) cap
  unfold admissible
  apply decide_eq_true
  unfold prime
  norm_num
  omega

/-- Includes the sums and differences of a Karatsuba derivative center.
The intermediate product of two sums costs four envelopes. -/
theorem stream_bounds {a b c d : List ℤ} {n : ℕ}
    (ha : Bounded a 1048575) (hb : Bounded b 1048575)
    (hc : Bounded c 1048575) (hd : Bounded d 1048575)
    (la : a.length ≤ n) (lb : b.length ≤ n) :
    let p := convolution a c
    let q := convolution b d
    let r := convolution (addLimbs a b) (addLimbs c d)
    let budget := 12*n*1048575^2
    Bounded ((addLimbs p (q.map ((-1:ℤ)*·))).map ((2:ℤ)*·)) budget ∧
    Bounded ((addLimbs r ((addLimbs p q).map ((-1:ℤ)*·))).map ((2:ℤ)*·)) budget := by
  dsimp only
  have h := ha.product hc
  have k := hb.product hd
  have l := (ha.add hb).product (hc.add hd)
  rw [length_add] at l
  constructor
  · apply ((h.add (k.scale (-1))).scale 2).weaken
    norm_num; omega
  · apply ((l.add ((h.add k).scale (-1))).scale 2).weaken
    norm_num; omega

/-- Any exact signed spectrum in the proved envelope, with arbitrary
linear alignment and partition boundaries, recovers the integer sum. -/
theorem finish20 {s : ℕ} (lo : 1 ≤ s) (cap : s ≤ 19)
    (xs linear : List ℤ) (f : ℕ → K) (o : ℕ)
    (spec : ∀ k, f k = factor s * atRoot (root s ^ k) xs)
    (fits : xs.length ≤ 2^s) (small : Bounded xs (12*2^s*(2^20-1)^2))
    (hl : ∀ i, (word linear i).natAbs ≤ 4294967295)
    (parts : List (List ℤ))
    (layout : parts.flatten = addLimbs (limbs o (recover s xs.length f)) linear) :
    value (emit 0 parts).1 + base^parts.flatten.length * (emit 0 parts).2 =
      decode 1048576 xs * 2^o + value linear := by
  rw [recover_wide lo (by omega) (eligible cap) xs f spec fits small] at layout
  have h : ∀ x ∈ xs, x.natAbs < 2^64 := by
    have k := of_decide_eq_true (eligible cap)
    unfold prime at k
    intro x hx
    have := small x hx
    norm_num at k this ⊢
    omega
  rw [segmented parts (by rw [layout]; exact safe _ _ _ h hl) 0 (by decide), layout,
      carryAll_value, value_add, exact, add_zero]

/-- Each unaligned source window fits two limbs. A short high window is
zero-extended and a residual shift may need one leading coefficient. -/
theorem packing (n shift k : ℕ) :
    k%32+20 ≤ 64 ∧
    32*n+shift ≤ 20*(shift/20+(32*n+19)/20+(if shift%20 = 0 then 0 else 1)) := by
  split <;> omega

theorem speed_gate (n baseWide baseNarrow pack carry : ℕ) :
    n*(baseWide+pack+carry) < n*baseNarrow ↔
    0 < n ∧ pack+carry < baseNarrow-baseWide := by
  cases n with
  | zero => simp
  | succ n => rw [Nat.mul_lt_mul_left (by omega : 0 < n+1)]; omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Wide
