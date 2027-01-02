module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalDevice
public import Mathlib.Algebra.Polynomial.Coeff
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Host error planning for derivative fitting. Treat diagonal k as a
polynomial in a bookkeeping variable: slot i holds the coefficient of
t^i b^(k-i). Its budget is a bound on the sum of absolute coefficients,
not the maximum of individual coefficients. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchical.Majorant
noncomputable section

open Polynomial HierarchicalReference.DeviceFit

local instance : Layout := .derivative

abbrev Diagonal := Polynomial ℂ

/-- Adding like terms cannot increase this budget. A decomposition need
not be unique. In particular we can reason before collecting terms. -/
inductive Paid : Diagonal → ℝ → Prop where
  | slot (a : ℂ) (i : ℕ) : Paid (C a * X^i) ‖a‖
  | add {p q : Diagonal} {m n : ℝ} (h : Paid p m) (g : Paid q n) : Paid (p+q) (m+n)
  | widen {p : Diagonal} {m n : ℝ} (h : Paid p m) (le : m ≤ n) : Paid p n

variable {p q : Diagonal} {m n : ℝ}

theorem Paid.constant (a : ℂ) : Paid (C a) ‖a‖ := by
  simpa using Paid.slot a 0

theorem Paid.zero : Paid 0 0 := by simpa using Paid.constant 0

theorem Paid.nonneg (h : Paid p m) : 0 ≤ m := by
  induction h with
  | slot => exact norm_nonneg _
  | add _ _ l r => exact add_nonneg l r
  | widen _ le ih => exact ih.trans le

theorem Paid.cell (h : Paid p m) (i : ℕ) : ‖p.coeff i‖ ≤ m := by
  induction h with
  | slot =>
    rw [coeff_C_mul_X_pow]
    split
    · exact le_rfl
    · simp
  | add _ _ l r => rw [coeff_add]; exact (norm_add_le _ _).trans (add_le_add l r)
  | widen _ le ih => exact ih.trans le

theorem Paid.mul (h : Paid p m) (g : Paid q n) : Paid (p*q) (m*n) := by
  induction h with
  | slot a i =>
    induction g with
    | slot b j =>
      rw [show (C a * X^i)*(C b * X^j) = C (a*b)*X^(i+j) by rw [map_mul,pow_add]; ring,
        ← norm_mul]
      exact .slot _ _
    | add _ _ l r => rw [mul_add,mul_add]; exact l.add r
    | widen _ le ih => exact ih.widen (mul_le_mul_of_nonneg_left le (norm_nonneg _))
  | add _ _ l r => rw [add_mul,add_mul]; exact l.add r
  | widen _ le ih => exact ih.widen (mul_le_mul_of_nonneg_right le g.nonneg)

theorem Paid.sum {α : Type} (s : Finset α) (a : α → Diagonal) (b : α → ℝ)
    (h : ∀ i ∈ s, Paid (a i) (b i)) : Paid (∑ i ∈ s, a i) (∑ i ∈ s, b i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using Paid.zero
  | @insert i s hi ih =>
    rw [Finset.sum_insert hi,Finset.sum_insert hi]
    exact (h i (Finset.mem_insert_self _ _)).add (ih fun j hj => h j (Finset.mem_insert_of_mem hj))

/-- k+1 mixed coefficients or one axis coefficient. Terms on all other
diagonals are accounted separately. The signed reducer costs eight
units per complex coefficient, including the top and discarded digits. -/
theorem folding (slots : Finset ℕ) {x y : ℕ → ℂ} {unit : ℝ} (hu : 0 ≤ unit)
    (folds : ∀ i ∈ slots, Nonempty (Folded (x i) (y i) unit))
    {count : ℕ} (cap : slots.card ≤ count) :
    Paid (∑ i ∈ slots, C (x i-y i)*X^i) (8*unit*count) := by
  have step (i : ℕ) (hi : i ∈ slots) :
      Paid (C (x i-y i)*X^i) (8*unit) :=
    (Paid.slot _ _).widen (folds i hi).some.bound
  refine (Paid.sum slots (fun i => C (x i-y i)*X^i) (fun _ => 8*unit) step).widen ?_
  rw [Finset.sum_const,nsmul_eq_mul,mul_comm]
  exact mul_le_mul_of_nonneg_left (by exact_mod_cast cap) (mul_nonneg (by norm_num) hu)

def convolution (n : ℕ) (a b : ℕ → Diagonal) : Diagonal :=
  ∑ i ∈ Finset.range n, a (i+1) * b (n-i)

def cost (n : ℕ) (a b : ℕ → ℝ) : ℝ :=
  ∑ i ∈ Finset.range n, a (i+1) * b (n-i)

theorem product {a b : ℕ → Diagonal} {A B : ℕ → ℝ}
    (n : ℕ) (left : ∀ j, 0 < j → j ≤ n → Paid (a j) (A j))
    (right : ∀ j, 0 < j → j ≤ n → Paid (b j) (B j)) :
    Paid (convolution n a b) (cost n A B) := by
  apply Paid.sum
  intro i hi
  rw [Finset.mem_range] at hi
  exact (left (i+1) (by omega) hi).mul (right (n-i) (by omega) (by omega))

theorem swap (n : ℕ) (a b : ℕ → Diagonal) :
    convolution n a b = convolution n b a := by
  unfold convolution
  rw [← Finset.sum_range_reflect (fun i => a (i+1)*b (n-i)) n]
  apply Finset.sum_congr rfl
  intro i hi
  rw [Finset.mem_range] at hi
  rw [show n-1-i+1 = n-i by omega,show n-(n-1-i) = i+1 by omega,mul_comm]

/-- In the summed cross terms the two mixed contributions are equal
by reflection. This is why a row charges (2 M_a + E_a) E_b. -/
theorem square_error (n : ℕ) {exact stored : ℕ → Diagonal} {M E : ℕ → ℝ}
    (bounds : ∀ j, 0 < j → j ≤ n → Paid (stored j) (M j))
    (errors : ∀ j, 0 < j → j ≤ n → Paid (exact j-stored j) (E j)) :
    Paid (convolution n exact exact - convolution n stored stored)
      (cost n (fun i => 2*M i + E i) E) := by
  let diff := fun j => exact j-stored j
  have cancel : convolution n exact exact - convolution n stored stored =
        convolution n (fun i => stored i + stored i + diff i) diff +
          (convolution n diff stored - convolution n stored diff) := by
    unfold convolution diff
    rw [← Finset.sum_sub_distrib,← Finset.sum_sub_distrib,← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [cancel,swap n diff stored,sub_self,add_zero]
  apply product n _ errors
  intro j lo hi
  rw [two_mul]
  exact ((bounds j lo hi).add (bounds j lo hi)).add (errors j lo hi)

/-- The true and stored scalar inputs can differ in two independent
ways: the scalar replay has an enclosure, and packing clips its center.
Any new rounding enters after the convolution, on the destination grid. -/
def row (n : ℕ) (h : ℂ) (p : ℕ → Diagonal) (b : Diagonal) :=
  C (2*h) * p (n+1) + b + convolution n p p

theorem row_paid (n : ℕ) {H packed : ℂ} {exact stored : ℕ → Diagonal}
    {b value : Diagonal} {M E : ℕ → ℝ} {size replay clip addend fold : ℝ}
    (bounds : ∀ j, 0 < j → j ≤ n+1 → Paid (stored j) (M j))
    (errors : ∀ j, 0 < j → j ≤ n+1 → Paid (exact j-stored j) (E j))
    (hp : ‖packed‖ ≤ size) (hz : ‖H‖ ≤ size+replay)
    (difference : ‖H-packed‖ ≤ replay+clip)
    (offset : Paid b addend)
    (rounding : Paid (row n packed stored b - value) fold) :
    Paid value (2*size*M (n+1) + addend + cost n M M + fold) ∧
    Paid (row n H exact b - value)
        (2*(size+replay)*E (n+1) + 2*(replay+clip)*M (n+1) +
          cost n (fun i => 2*M i + E i) E + fold) := by
  have twice (z : ℂ) {r : ℝ} (h : ‖z‖ ≤ r) : Paid (C (2*z)) (2*r) :=
    (Paid.constant _).widen (by rw [norm_mul]; norm_num; linarith)
  have head := bounds (n+1) (by omega) le_rfl
  have arm := errors (n+1) (by omega) le_rfl
  have small (j : ℕ) (lo : 0 < j) (hi : j ≤ n) := bounds j lo (by omega)
  have delta (j : ℕ) (lo : 0 < j) (hi : j ≤ n) := errors j lo (by omega)
  constructor
  · have raw : Paid (row n packed stored b) (2*size*M (n+1)+addend+cost n M M) :=
      (((twice _ hp).mul head).add offset).add (product n small small)
    have neg : Paid (C (-1:ℂ)) 1 := by simpa using Paid.constant (-1)
    have e := neg.mul rounding
    rw [map_neg,map_one,neg_one_mul,neg_sub,one_mul] at e
    simpa only [add_sub_cancel] using raw.add e
  · have charge := ((((twice _ hz).mul arm).add ((twice _ difference).mul head)).add
      (square_error n small delta)).add rounding
    convert charge using 1
    simp only [row,map_mul,map_sub]
    ring

/-- These concrete cardinalities are the power-of-two charges used by
PlanRow: 1 for the entrance axis, and at least k+1 for a mixed diagonal. -/
theorem slots (k : ℕ) (positive : 1 ≤ k) (limit : k ≤ 7) :
    (Finset.range (k+1)).card ≤ 2^k.log2.succ ∧ 2^k.log2.succ ≤ 8 := by
  have cases : k=1 ∨ k=2 ∨ k=3 ∨ k=4 ∨ k=5 ∨ k=6 ∨ k=7 := by omega
  rcases cases with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> decide

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchical.Majorant
