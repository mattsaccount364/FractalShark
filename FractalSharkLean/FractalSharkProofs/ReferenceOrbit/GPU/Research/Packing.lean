module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dispatch
import Mathlib.Tactic.Ring

/-! A fixed digit size per storage family. The active length, alignment,
prepared roots, and available carry space are still checked per step. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Packing
open FusedCarry ParallelCarry Spectral Products
open Montgomery (prime)

def width (n : ℕ) := if n ≤ 32768 then 22 else if n ≤ 131072 then 21 else 20
def limit (w : ℕ) := if w = 22 then 32768 else if w = 21 then 131072 else 524288
def Digit (w : ℕ) := w = 20 ∨ w = 21 ∨ w = 22

theorem selected (n : ℕ) : Digit (width n) := by
  unfold Digit width
  split_ifs <;> simp

theorem admissible_limit {w n : ℕ} (hw : Digit w) (h : n ≤ limit w) :
    admissible w n = true := by
  simp only [admissible, decide_eq_true_eq]
  rcases hw with rfl | rfl | rfl <;> norm_num [limit, prime] at h ⊢ <;> omega

/-- The planner only chooses powers of two. The next power violates the
twelve-envelope test even if the actual centered stream might be smaller. -/
theorem caps {w : ℕ} (hw : Digit w) :
    admissible w (limit w) = true ∧ admissible w (2*limit w) = false := by
  rcases hw with rfl | rfl | rfl <;> decide +kernel

def support (w l : ℕ) := 2*((32*l+w-1)/w)-1
def eligible (w l n : ℕ) := decide
  (1024 < n ∧ n ≤ limit w ∧ n < 4*l-1 ∧ support w l ≤ n)

theorem band {w : ℕ} (hw : Digit w) (l s : ℕ) :
    support w l ≤ 2*s ↔ 32*l ≤ w*s := by
  rcases hw with rfl | rfl | rfl <;> unfold support <;> omega

theorem bounds {w : ℕ} (hw : Digit w) (n shift k : ℕ) :
    k%32+w ≤ 64 ∧
    32*n+shift ≤ w*(shift/w+(32*n+w-1)/w+(if shift%w = 0 then 0 else 1)) := by
  rcases hw with rfl | rfl | rfl <;> split <;> omega

def limbs (w o : ℕ) : List ℤ → List ℤ
  | [] => []
  | x :: xs => addLimbs (place o x) (limbs w (o+w) xs)

theorem exact (w o : ℕ) (xs : List ℤ) :
    value (limbs w o xs) = decode (2^w) xs * 2^o := by
  induction xs generalizing o with
  | nil => simp [limbs, decode, value]
  | cons x xs ih =>
    rw [limbs, value_add, place_value, ih, decode, pow_add]
    ring

/-- The five-start gather can serve wider experimental digits too. -/
def Gather (w : ℕ) := Digit w ∨ w = 23 ∨ w = 24 ∨ w = 25 ∨ w = 26 ∨ w = 27

theorem window {w k i o : ℕ} (hw : Gather w) (x : ℤ) (fit : x.natAbs < 2^64)
    (nz : word (place (o+w*k) x) i ≠ 0) :
    k ≤ ((i+1)*32-1-o)/w ∧ ((i+1)*32-1-o)/w < k+5 := by
  obtain ⟨_,_,_⟩ := (place_range x (o+w*k) i fit).resolve_left nz
  rcases hw with (rfl | rfl | rfl) | rfl | rfl | rfl | rfl | rfl <;> omega

def remaining (w o i : ℕ) := min 5 (((i+1)*32 + w-1 - o) / w)

theorem rangeBound {w : ℕ} (hw : Gather w) (xs : List ℤ) (o i : ℕ)
    (h : ∀ x ∈ xs, x.natAbs < 2^64) :
    (word (limbs w o xs) i).natAbs ≤ remaining w o i * 4294967295 := by
  induction xs generalizing o with
  | nil => simp [word, limbs]
  | cons x xs ih =>
    have tail := ih (o+w) (fun a ha => h a (by simp [ha]))
    rw [limbs, word_add]
    unfold remaining at tail ⊢
    rcases place_range x o i (h x (by simp)) with z | ⟨l,r,b⟩
    · rw [z, zero_add]
      exact tail.trans (Nat.mul_le_mul_right _ (by rcases hw with (rfl | rfl | rfl) | rfl | rfl | rfl | rfl | rfl <;> omega))
    · apply (Int.natAbs_add_le _ _).trans
      apply (Nat.add_le_add b tail).trans
      rw [Nat.add_comm, ← Nat.succ_mul]
      exact Nat.mul_le_mul_right _ (by rcases hw with (rfl | rfl | rfl) | rfl | rfl | rfl | rfl | rfl <;> omega)

theorem safe {w : ℕ} (hw : Gather w) (xs linear : List ℤ) (o : ℕ)
    (h : ∀ x ∈ xs, x.natAbs < 2^64)
    (hl : ∀ i, (word linear i).natAbs ≤ 4294967295) :
    Safe (addLimbs (limbs w o xs) linear) := by
  intro x hx
  obtain ⟨i,hi,rfl⟩ := List.getElem_of_mem hx
  have e : (addLimbs (limbs w o xs) linear)[i] =
      word (limbs w o xs) i + word linear i := by
    rw [← word_add]; simp [word, hi]
  have a := rangeBound hw xs o i h
  have b := hl i
  unfold remaining at a
  rw [e]
  unfold base
  omega

/-- Bound the real and imaginary streams by their actual padded lengths.
The real stream subtracts two squares and the imaginary stream doubles
one product. Both fit the more conservative twelve-envelope dispatch. -/
theorem streams {a b : List ℤ} {u n : ℕ}
    (ha : Bounded a u) (hb : Bounded b u)
    (la : a.length ≤ n) (lb : b.length ≤ n) :
    Bounded (addLimbs (convolution a a) ((convolution b b).map ((-1:ℤ)*·))) (2*n*u^2) ∧
    Bounded ((convolution a b).map ((2:ℤ)*·)) (2*n*u^2) ∧ 2*n*u^2 ≤ 12*n*u^2 := by
  have x := Nat.mul_le_mul_right (u*u) la
  have y := Nat.mul_le_mul_right (u*u) lb
  rw [sq, Nat.mul_assoc 2, Nat.mul_assoc 12]
  refine ⟨((ha.product ha).add ((hb.product hb).scale (-1))).weaken ?_,
    ((ha.product hb).scale 2).weaken ?_, ?_⟩ <;> norm_num <;> omega

/-- Centered lift, signed assembly, and arbitrary parallel partitions.
As in Wide.finish20 the spectrum and layout are implementation obligations. -/
theorem finish {w s : ℕ} (hw : Digit w) (lo : 1 ≤ s) (cap : 2^s ≤ limit w)
    (xs linear : List ℤ) (f : ℕ → K) (o : ℕ)
    (spec : ∀ k, f k = factor s * atRoot (root s ^ k) xs)
    (fits : xs.length ≤ 2^s) (small : Bounded xs (12*2^s*(2^w-1)^2))
    (hl : ∀ i, (word linear i).natAbs ≤ 4294967295)
    (parts : List (List ℤ))
    (layout : parts.flatten = addLimbs (limbs w o (recover s xs.length f)) linear) :
    value (emit 0 parts).1 + base^parts.flatten.length * (emit 0 parts).2 =
      decode (2^w) xs * 2^o + value linear := by
  have ok := admissible_limit hw cap
  have hi : s ≤ 25 := by
    by_contra! hs
    have := Nat.pow_le_pow_right (by decide : 0 < 2) (show 26 ≤ s by omega)
    unfold limit at cap
    split_ifs at cap <;> omega
  rw [recover_wide lo hi ok xs f spec fits small] at layout
  have h : ∀ x ∈ xs, x.natAbs < 2^64 := by
    have k := of_decide_eq_true ok
    unfold prime at k
    intro x hx
    exact lt_of_le_of_lt (small x hx) (lt_of_lt_of_le k (by decide))
  rw [segmented parts (by rw [layout]; exact safe (.inl hw) _ _ _ h hl) 0 (by decide), layout,
      carryAll_value, value_add, exact, add_zero]

/-- Extra cost includes altered packing and carry, setup, retries and
publication. Equal weight is applied to complete rendering and solving
time ratios by cross multiplication, without rounding the ratios. -/
theorem margin (old small extra fixed : ℕ) :
    100*(small+extra+fixed) ≤ 95*(old+fixed) ↔
    100*extra + 5*fixed + 100*small ≤ 95*old := by omega

def qualifies (r rNext n nNext : ℕ) : Bool :=
  decide (0 < r ∧ 0 < n ∧ 100*(rNext*n+nNext*r) ≤ 190*r*n)

theorem unchangedNewton (r rNext n : ℕ) (hr : 0 < r) (hn : 0 < n) :
    qualifies r rNext n n = true ↔ 10*rNext ≤ 9*r := by
  simp only [qualifies, decide_eq_true_eq, hr, hn, true_and]
  rw [Nat.mul_comm n r, ← Nat.add_mul, ← Nat.mul_assoc, Nat.mul_le_mul_right_iff hn]
  omega

-- Worst observed eligible launch and best observed ineligible launch,
-- after warmup, with a further 5% surcharge on the former. Units: µs.
theorem measured : qualifies 787000 (657000*105/100) 1 1 = true ∧
    eligible 20 10241 32768 = false ∧ eligible 22 10241 32768 = true ∧
    eligible 22 11264 32768 = true ∧ eligible 22 11265 32768 = false := by
  decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Packing

