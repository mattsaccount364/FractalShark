module

public import FractalSharkProofs.ReferenceOrbit.GPU.Streams
public import FractalSharkProofs.ReferenceOrbit.GPU.Protocol
import Mathlib.Tactic.Ring

/-! A range proof for the B16 gather, and a refinement of any ordered
partition into prefix summaries followed by local digit emission. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.ParallelCarry
open FusedCarry

def word (xs : List ℤ) (i : ℕ) : ℤ := xs[i]?.getD 0

theorem word_add (xs ys : List ℤ) (i : ℕ) :
    word (addLimbs xs ys) i = word xs i + word ys i := by
  induction xs generalizing ys i with
  | nil => simp [word, addLimbs]
  | cons x xs ih =>
    cases ys with
    | nil => simp [word, addLimbs]
    | cons y ys =>
      cases i with
      | zero => rfl
      | succ i => exact ih _ _

/-- A limb can see at most the three words beginning at floor(offset/32).
Earlier words belong to the left padding and later words are absent. -/
theorem place_range (x : ℤ) (offset i : ℕ) (hx : x.natAbs < 2^64) :
    word (place offset x) i = 0 ∨
    (offset / 32 ≤ i ∧ i < offset / 32 + 3 ∧
      (word (place offset x) i).natAbs ≤ 4294967295) := by
  by_cases l : i < offset / 32
  · left
    simp [word, place, List.getElem?_append_left (by simpa : i < (List.replicate (offset/32) (0:ℤ)).length),
      l]
  by_cases r : i < offset / 32 + 3
  · right
    refine ⟨by omega,r,?_⟩
    have idx : i - offset/32 < (pieces x (offset%32)).length := by
      simp only [pieces, List.length_cons, List.length_nil]
      omega
    have h := pieces_fit x (Nat.mod_lt offset (by decide : 0 < 32)) hx _
      (List.getElem_mem idx)
    unfold base at h
    simp only [word, place, List.getElem?_append_right (by
      simp only [List.length_replicate]; omega : (List.replicate (offset/32) (0:ℤ)).length ≤ i),
      List.length_replicate, List.getElem?_eq_getElem idx, Option.getD_some]
    omega
  · left
    have h : (place offset x).length ≤ i := by
      simp only [place, List.length_append, List.length_replicate, pieces,
        List.length_cons, List.length_nil]
      omega
    simp [word, List.getElem?_eq_none h]

/-- Counting the still-reachable 16-bit positions gives a decreasing
budget across the six potentially contributing pieces of a word. -/
def remaining (offset i : ℕ) := min 6 (((i+1)*32 + 15 - offset) / 16)

theorem product_range (xs : List ℤ) (offset i : ℕ)
    (h : ∀ x ∈ xs, x.natAbs < 2^64) :
    (word (productLimbs offset xs) i).natAbs ≤ remaining offset i * 4294967295 := by
  induction xs generalizing offset with
  | nil => simp [word, productLimbs]
  | cons x xs ih =>
    have tail := ih (offset+16) (fun a ha => h a (by simp [ha]))
    rw [productLimbs, word_add]
    unfold remaining at tail ⊢
    rcases place_range x offset i (h x (by simp)) with z | ⟨l,r,b⟩
    · rw [z, zero_add]
      exact tail.trans (Nat.mul_le_mul_right _ (by omega))
    · apply (Int.natAbs_add_le _ _).trans
      apply (Nat.add_le_add b tail).trans
      rw [Nat.add_comm, ← Nat.succ_mul]
      exact Nat.mul_le_mul_right _ (by omega)

def Safe (xs : List ℤ) := ∀ a ∈ xs, -7 * (base - 1) ≤ a ∧ a ≤ 7 * (base - 1)

theorem safe_gather (xs linear : List ℤ) (offset : ℕ)
    (h : ∀ x ∈ xs, x.natAbs < 2^64)
    (hl : ∀ i, (word linear i).natAbs ≤ 4294967295) : Safe (fuse offset xs linear) := by
  intro x hx
  obtain ⟨i,hi,rfl⟩ := List.getElem_of_mem hx
  have e : (fuse offset xs linear)[i] = word (productLimbs offset xs) i + word linear i := by
    rw [← word_add]
    change _ = word (fuse offset xs linear) i
    simp [word, hi]
  have h₁ := product_range xs offset i h
  have h₂ := hl i
  unfold remaining at h₁
  rw [e]
  unfold base
  omega

theorem carry_append (a b : List ℤ) (k : ℤ) :
    carryAll k (a++b) =
      ((carryAll k a).1 ++ (carryAll (carryAll k a).2 b).1, (carryAll (carryAll k a).2 b).2) := by
  induction a generalizing k with
  | nil => rfl
  | cons x xs ih => simp only [List.cons_append, carryAll, ih]

theorem closed (xs : List ℤ) (h : Safe xs) (k : ℤ) (hk : -8 ≤ k ∧ k ≤ 7) :
    -8 ≤ (carryAll k xs).2 ∧ (carryAll k xs).2 ≤ 7 := by
  induction xs generalizing k with
  | nil => exact hk
  | cons x xs ih =>
    exact ih (fun a ha => h a (by simp [ha])) _ (carry_closed (h x (by simp)) hk)

/-- Lookback may stop at any already completed prefix. The remaining
descriptors are applied oldest first, independently of discovery order. -/
def lookback (parts : List (List ℤ)) : Transfer :=
  summarize (parts.map fun xs => summarize (xs.map limbTransfer))

theorem lookback_eq (parts : List (List ℤ)) (k : ℤ) :
    (lookback parts).apply k = (summarize (parts.flatten.map limbTransfer)).apply k := by
  induction parts generalizing k with
  | nil => rfl
  | cons xs rest ih =>
    simp only [lookback, List.map_cons, List.flatten_cons, List.map_append,
      summarize_append, summarize, Transfer.compose_apply]
    exact ih _

/-- Each partition emits its own digits using only the carry obtained
from summaries of previous partitions. -/
def emit (k : ℤ) : List (List ℤ) → List ℤ × ℤ
  | [] => ([], k)
  | xs :: rest =>
    let next := (summarize (xs.map limbTransfer)).apply k
    let tail := emit next rest
    ((carryAll k xs).1 ++ tail.1, tail.2)

theorem segmented (parts : List (List ℤ)) (h : Safe parts.flatten)
    (k : ℤ) (hk : -8 ≤ k ∧ k ≤ 7) : emit k parts = carryAll k parts.flatten := by
  induction parts generalizing k with
  | nil => rfl
  | cons xs rest ih =>
    have ha : Safe xs := fun x hx => h x (by simp [hx])
    have hb : Safe rest.flatten := fun x hx => h x (by simp [hx])
    simp only [emit, List.flatten_cons, carry_append, summary_matches_serial xs k ha hk,
      ih hb _ (closed xs ha k hk)]

theorem parallel_fused (parts : List (List ℤ)) (xs linear : List ℤ) (offset : ℕ)
    (layout : parts.flatten = fuse offset xs linear)
    (h : ∀ x ∈ xs, x.natAbs < 2^64)
    (hl : ∀ i, (word linear i).natAbs ≤ 4294967295) :
    value (emit 0 parts).1 + base ^ parts.flatten.length * (emit 0 parts).2 =
      polynomial xs * 2^offset + value linear := by
  rw [segmented parts (by rw [layout]; exact safe_gather _ _ _ h hl) 0 (by decide), layout]
  exact fused_carry_exact _ _ _

/-- All threads together recover the signed product plus its linear word
stream. The descriptor partition is arbitrary, including a short last part. -/
theorem parallel_finish {s u : ℕ} (out : Spectral.Output s u)
    (lo : 1 ≤ s) (hi : s ≤ 25) (hu : u ≤ 12*2^s*65535^2)
    (parts : List (List ℤ)) (offset : ℕ) (linear : List ℤ)
    (layout : parts.flatten = fuse offset (Spectral.recover s out.words.length out.bins) linear)
    (hl : ∀ i, (word linear i).natAbs ≤ 4294967295) :
    value (emit 0 parts).1 + base ^ parts.flatten.length * (emit 0 parts).2 =
      Spectral.finish s out.words.length out.bins offset linear := by
  have small := out.small.weaken hu
  rw [Spectral.recover_eq lo hi _ _ out.eq out.len small] at layout
  rw [Spectral.finish_exact out lo hi hu]
  refine parallel_fused _ _ _ _ layout ?_ hl
  intro x hx
  exact (Field.coefficient_headroom (Nat.pow_le_pow_right (by decide : 0 < 2) hi)
    (small x hx)).trans (by decide)

end FractalSharkProofs.ReferenceOrbit.GPU.ParallelCarry
