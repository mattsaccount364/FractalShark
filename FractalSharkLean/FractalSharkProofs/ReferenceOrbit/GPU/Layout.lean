module

public import FractalSharkProofs.ReferenceOrbit.GPU.Spectral
import Mathlib.Tactic.Ring

/-! Logical indexing of the release transform. The operands of a butterfly
are observations of the preceding stage, independent of the lane mapping. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Layout
open Spectral

def dft (N : ℕ) (w : K) (a : ℕ → K) (k : ℕ) :=
  ∑ j ∈ Finset.range N, a j * w^(j*k)

def samples (xs : List ℤ) (j : ℕ) : K := (xs[j]?.getD 0 : ℤ)

theorem padded (N : ℕ) (w : K) (xs : List ℤ) (k : ℕ) (h : xs.length ≤ N) :
    dft N w (samples xs) k = atRoot (w^k) xs := by
  induction N generalizing xs with
  | zero =>
    have hx := List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero h)
    simp [hx, dft, atRoot]
  | succ n ih =>
    cases xs with
    | nil => simp [samples, dft, atRoot]
    | cons x xs =>
      rw [dft, Finset.sum_range_succ', atRoot, ← ih xs (by simpa using h), dft, Finset.mul_sum]
      simp only [samples, List.getElem?_cons_zero, Option.getD_some,
        List.getElem?_cons_succ, zero_mul, pow_zero, mul_one, add_mul, one_mul, pow_add]
      rw [add_comm]
      congr 1
      exact Finset.sum_congr rfl fun _ _ => by ring

/-- DIF pair. The phase w^(half*k) is +1 or -1 for a primitive
2*half-th root. Odd lanes also multiply by the local twiddle. -/
def pair (w : K) (half : ℕ) (a : ℕ → K) (k j : ℕ) : K :=
  (a j + a (j+half) * w^(half*k)) * w^(j*(k%2))

theorem pair_sign (w : K) (half : ℕ) (a : ℕ → K) (k j : ℕ) (h : w^half = -1) :
    pair w half a k j =
    (a j + a (j+half) * (-1)^k) * w^(j*(k%2)) := by rw [pair, pow_mul, h]

theorem split_dft (n : ℕ) (w : K) (a : ℕ → K) (k : ℕ) :
    dft (n+n) w a k = dft n (w^2) (pair w n a k) (k/2) := by
  rw [dft, Finset.sum_range_add, dft, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  have he : w^(j*k) = w^(j*(k%2)) * (w^2)^(j*(k/2)) := by
    rw [← pow_mul, ← pow_add]
    congr 1
    calc
      _ = j * (k%2 + 2*(k/2)) := by rw [Nat.mod_add_div]
      _ = _ := by ring
  rw [Nat.add_comm n j, Nat.add_mul, pow_add, he, pair]
  ring

def dif : ℕ → K → (ℕ → K) → ℕ → K
  | 0, _, a, _ => a 0
  | s+1, w, a, k => dif s (w^2) (pair w (2^s) a k) (k/2)

theorem radix (s : ℕ) (w : K) (a : ℕ → K) (k : ℕ) :
    dif s w a k = dft (2^s) w a k := by
  induction s generalizing w a k with
  | zero => simp [dif, dft]
  | succ s ih =>
    rw [dif, ih, pow_succ (2:ℕ) s, Nat.mul_two, split_dft]

theorem radix4 (s : ℕ) (w : K) (a : ℕ → K) (k : ℕ) :
    dif s ((w^2)^2) (pair (w^2) (2^s) (pair w (2^(s+1)) a k) (k/2)) (k/2/2) =
      dft (2^(s+2)) w a k := by rw [← radix]; rfl

theorem tiles (r c : ℕ) (f : ℕ → K) :
    ∑ j ∈ Finset.range (r*c), f j =
      ∑ col ∈ Finset.range c, ∑ row ∈ Finset.range r, f (row+r*col) := by
  induction c with
  | zero => simp
  | succ c ih =>
    rw [Nat.mul_succ, Finset.sum_range_add, ih, Finset.sum_range_succ]
    simp only [Nat.add_comm (r*c)]

/-- The diagonal phase sits between the two local transforms. Output
frequency is column-major in the transposed coordinate system. -/
def matrix (r c : ℕ) (w : K) (a : ℕ → K) (kr kc : ℕ) :=
  dft r (w^c) (fun row =>
    w^(row*kc) * dft c (w^r) (fun col => a (row+r*col)) kc) kr

theorem matrix_eq (r c : ℕ) (w : K) (a : ℕ → K) (kr kc : ℕ) (h : w^(r*c) = 1) :
    matrix r c w a kr kc = dft (r*c) w a (kc+c*kr) := by
  unfold matrix dft
  rw [tiles, Finset.sum_comm (s := Finset.range c)]
  refine Finset.sum_congr rfl fun i _ => ?_
  dsimp only
  rw [Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Transform.matrix_weight w r c i j kr kc h, ← pow_mul, ← pow_mul,
    Nat.mul_assoc c, Nat.mul_assoc r]
  ring

theorem address (r i j : ℕ) (hi : i < r) :
    (i+r*j)%r = i ∧ (i+r*j)/r = j := by
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi, Nat.add_mul_div_left _ _ (by omega),
    Nat.div_eq_of_lt hi, zero_add]
  exact ⟨rfl,rfl⟩

theorem forward_dif (s k : ℕ) (xs : List ℤ) (h : xs.length ≤ 2^s) :
    (Field.inputScale s : K) * Montgomery.radix * dif s (root s) (samples xs) k =
      forward s xs k := by rw [radix, padded _ _ _ _ h, forward]

theorem inverse_dif (s i : ℕ) (bins : ℕ → K) :
    dif s (root s)⁻¹ bins i = inverse s bins i := by
  rw [radix, dft, inverse]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [inv_pow, pow_mul]

/-- The logical matrix factorization may be applied recursively with
any split of the stage bits. No shape-specific root is assumed. -/
def scheduled (s bits : ℕ) (w : K) (a : ℕ → K) (k : ℕ) : K :=
  if 1024 < 2^s then
    let c := 2^(s-bits)
    matrix (2^bits) c w a (k/c) (k%c)
  else dif s w a k

theorem scheduled_eq (s bits : ℕ) (w : K) (a : ℕ → K) (k : ℕ)
    (hb : bits ≤ s) (h : w^(2^s) = 1) :
    scheduled s bits w a k = dft (2^s) w a k := by
  unfold scheduled
  split
  · have hn : (2:ℕ)^bits * 2^(s-bits) = 2^s := by rw [← pow_add, Nat.add_sub_of_le hb]
    rw [matrix_eq _ _ _ _ _ _ (by rwa [hn]), hn, Nat.mod_add_div]
  · exact radix _ _ _ _

theorem scheduled_forward (s bits k : ℕ) (xs : List ℤ) (h : xs.length ≤ 2^s)
    (hb : bits ≤ s) (hs : s ≤ 25) :
    (Field.inputScale s : K) * Montgomery.radix *
      scheduled s bits (root s) (samples xs) k = forward s xs k := by
  rw [scheduled_eq _ _ _ _ _ hb (twiddle_period hs), padded _ _ _ _ h, forward]

theorem scheduled_inverse (s bits i : ℕ) (bins : ℕ → K) (hb : bits ≤ s) (hs : s ≤ 25) :
    scheduled s bits (root s)⁻¹ bins i = inverse s bins i := by
  rw [scheduled_eq _ _ _ _ _ hb (by rw [inv_pow, twiddle_period hs, inv_one]), ← radix,
    inverse_dif]

/-- A DIT merge consumes even and odd frequency streams. Their indexing
is logical, so a common bit-reversal of all center operands is free. -/
def dit : ℕ → K → (ℕ → K) → ℕ → K
  | 0, _, a, _ => a 0
  | s+1, w, a, k =>
    dit s (w^2) (fun j => a (2*j)) k + w^k * dit s (w^2) (fun j => a (1+2*j)) k

theorem merge (s : ℕ) (w : K) (a : ℕ → K) (k : ℕ) :
    dit s w a k = dft (2^s) w a k := by
  induction s generalizing w a with
  | zero => simp [dit,dft]
  | succ s ih =>
    rw [dit, ih, ih, pow_succ' (2:ℕ) s]
    unfold dft
    rw [tiles, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only
    rw [Finset.sum_range_succ, Finset.sum_range_one, zero_add, ← pow_mul, add_mul,
      one_mul, mul_assoc, pow_add]
    ring

def inversePlan (s : ℕ) (a : ℕ → K) (i : ℕ) : K :=
  if 1024 < 2^s then scheduled s (s/2) (root s)⁻¹ a i else dit s (root s)⁻¹ a i

theorem inversePlan_eq (s : ℕ) (a : ℕ → K) (i : ℕ) (hs : s ≤ 25) :
    inversePlan s a i = inverse s a i := by
  rw [inversePlan]
  split
  · exact scheduled_inverse _ _ _ _ (by omega) hs
  · rw [merge, ← radix, inverse_dif]

end FractalSharkProofs.ReferenceOrbit.GPU.Layout
