module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalReturnMap
import Mathlib.LinearAlgebra.Lagrange
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Endpoint interpolation in the hierarchical reference generator. The nodes are
the *stored dyadic squares*. The input discrepancy is charged to the value at
each node. Interpolating uncertain abscissas as if they were exact would leave
an unaccounted error in every denominator.

The choice of length, nodes and precision is untrusted. We bound the analytic
remainder and the error in evaluating the interpolant separately. All radii
are real upper bounds, so the hypotheses allow outward rounding. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.InterpolatedReturnMap
noncomputable section

open HierarchicalReturnMap
open scoped Classical

/-- A certificate for the sum of absolute polynomial coefficients weighted by
R^degree. An expression tree suffices even for polynomials of enormous degree.
In particular the implementation never constructs a dense coefficient array. -/
inductive Weighted (R : ℝ) : (ℂ → ℂ) → ℝ → Prop where
  | const (z : ℂ) : Weighted R (fun _ => z) ‖z‖
  | input : Weighted R (fun t => t) R
  | add {f g : ℂ → ℂ} {M N : ℝ} :
      Weighted R f M → Weighted R g N → Weighted R (fun t => f t + g t) (M + N)
  | mul {f g : ℂ → ℂ} {M N : ℝ} :
      Weighted R f M → Weighted R g N → Weighted R (fun t => f t * g t) (M * N)
  | up {f : ℂ → ℂ} {M N : ℝ} : Weighted R f M → M ≤ N → Weighted R f N

variable {R M N : ℝ} {f g : ℂ → ℂ} {a t : ℂ}

theorem Weighted.at_point (h : Weighted R f M) (inside : ‖t‖ ≤ R) : ‖f t‖ ≤ M := by
  induction h with
  | const => exact le_rfl
  | input => exact inside
  | add _ _ left right => exact (norm_add_le _ _).trans (add_le_add left right)
  | mul _ _ left right =>
    rw [norm_mul]
    exact mul_le_mul left right (norm_nonneg _) ((norm_nonneg _).trans left)
  | up _ larger ih => exact ih.trans larger

/-- Synthetic division, retaining enough slack to compose products. In a
product fg the quotient is q_f g + f(a) q_g. Simply using the triangle
inequality on the two quotients independently would lose a factor of two
at every multiplication, even before a second node is removed. -/
theorem Weighted.divide (h : Weighted R f M) (inside : ‖a‖ ≤ R) :
    ∃ (q : ℂ → ℂ) (Q : ℝ), Weighted R q Q ∧
      (∀ z, f z = f a + (z-a)*q z) ∧ ‖f a‖ + (R-‖a‖)*Q ≤ M := by
  induction h with
  | const z =>
    refine ⟨_, _, .const 0, ?_, ?_⟩ <;> simp
  | input =>
    refine ⟨_, _, .const 1, ?_, ?_⟩ <;> simp
  | @add f g M N _ _ left right =>
    obtain ⟨p,P,hp,ep,bp⟩ := left
    obtain ⟨q,Q,hq,eq,bq⟩ := right
    refine ⟨_, _, .add hp hq, ?_, ?_⟩
    · intro z
      dsimp only
      rw [ep z, eq z]
      ring
    · linarith only [norm_add_le (f a) (g a), bp, bq]
  | @mul f g M N _ hg left right =>
    obtain ⟨p,P,hp,ep,bp⟩ := left
    obtain ⟨q,Q,hq,eq,bq⟩ := right
    refine ⟨_, _, .add (.mul hp hg) (.mul (.const (f a)) hq), ?_, ?_⟩
    · intro z
      dsimp only
      rw [ep z, eq z]
      ring
    · rw [norm_mul]
      have n := (norm_nonneg _).trans (hg.at_point inside)
      linarith only [mul_le_mul_of_nonneg_right bp n,
        mul_le_mul_of_nonneg_left bq (norm_nonneg (f a))]
  | up _ larger ih =>
    obtain ⟨q,Q,hq,eq,bq⟩ := ih
    exact ⟨q,Q,hq,eq,bq.trans larger⟩

/-- Lagrange weights at fixed, distinct complex nodes. -/
def weight (s : Finset ℂ) (i t : ℂ) : ℂ :=
  ∏ j ∈ s.erase i, (t-j)/(i-j)

def interpolate (s : Finset ℂ) (f : ℂ → ℂ) (t : ℂ) : ℂ :=
  ∑ i ∈ s, weight s i t * f i

variable {s : Finset ℂ}

theorem weights_one (nodes : s.Nonempty) (t : ℂ) :
    ∑ i ∈ s, weight s i t = 1 := by
  have e := congrArg (Polynomial.eval t)
    (Lagrange.sum_basis (v := id) (Set.injOn_id (s := (s : Set ℂ))) nodes)
  simpa only [Polynomial.eval_finsetSum, Lagrange.basis, Polynomial.eval_prod,
    Lagrange.basisDivisor, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_sub,
    Polynomial.eval_X, Polynomial.eval_one, id_eq, weight, div_eq_inv_mul] using e

theorem centered (nodes : s.Nonempty) (f : ℂ → ℂ) (t b : ℂ) :
    interpolate s f t = b + interpolate s (fun z => f z - b) t := by
  simp only [interpolate, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, weights_one nodes]
  ring

theorem peel (fresh : a ∉ s) (q : ℂ → ℂ)
    (divide : ∀ z, f z = f a + (z-a)*q z) (t : ℂ) :
    interpolate (insert a s) f t = f a + (t-a)*interpolate s q t := by
  rw [centered (Finset.insert_nonempty _ _) _ _ (f a)]
  unfold interpolate
  dsimp only
  rw [Finset.sum_insert fresh, sub_self, mul_zero, zero_add, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl ?_
  intro i member
  have h : a ≠ i := by rintro rfl; contradiction
  have h' : i-a ≠ 0 := sub_ne_zero.mpr (Ne.symm h)
  rw [divide i, add_sub_cancel_left]
  unfold weight
  rw [Finset.erase_insert_of_ne h, Finset.prod_insert (by simp [fresh])]
  field_simp

/-- The remainder bound used by InterpolateEndpoint. No separation
hypothesis is needed here. Closely spaced nodes make *evaluation* harder,
which is checked separately with a residual after each division. -/
theorem remainder (pos : 0 < R) (target : ‖t‖ ≤ R)
    (nodes : ∀ i ∈ s, ‖i‖ ≤ R/2) (h : Weighted R f M) :
    ‖f t - interpolate s f t‖ ≤ M * ∏ i ∈ s, (2*‖t-i‖/R) := by
  induction s using Finset.induction_on generalizing f M with
  | empty => simpa [interpolate] using h.at_point target
  | @insert a s fresh ih =>
    have half := nodes a (Finset.mem_insert_self _ _)
    obtain ⟨q,Q,hq,eq,bq⟩ := h.divide (show ‖a‖ ≤ R by linarith)
    have nn := (norm_nonneg _).trans (hq.at_point target)
    have quotient : Q * R ≤ 2 * M := by
      linarith only [bq, norm_nonneg (f a), mul_le_mul_of_nonneg_right half nn]
    have tail := ih (fun i hi => nodes i (Finset.mem_insert_of_mem hi)) hq
    rw [peel fresh q eq, eq t, add_sub_add_left_eq_sub, ← mul_sub, norm_mul,
      Finset.prod_insert fresh]
    refine (mul_le_mul_of_nonneg_left tail (norm_nonneg _)).trans ?_
    rw [← mul_assoc, ← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ (Finset.prod_nonneg fun _ _ => by positivity)
    rw [← mul_div_assoc, le_div_iff₀ pos]
    linarith only [mul_le_mul_of_nonneg_left quotient (norm_nonneg (t-a))]

/-! ### From a finite reference prefix to the analytic bound

The first step of a return starting at u is c + u². Both the old
prefix h and the finite reference v incur at most ν local error.
The analytic map F is exact at the fixed square t. The three radii
D, A, B model Variation, Sensitivity and Floor respectively. -/

structure Disk (R : ℝ) (F : ℂ → ℂ) (h v t : ℂ) (D A B e : ℝ) : Prop where
  expression : Weighted R (fun z => F z - h) D
  interior : ‖v-h‖ ≤ D
  transfer : ‖F t-v‖ ≤ A*e+B

variable {D A B e ν H : ℝ} {c h v u : ℂ}

theorem squared_input {x : ℂ} {d r : ℝ} (approx : ‖x-u‖ ≤ d) (round : ‖t-x*x‖ ≤ r) :
    ‖t-u*u‖ ≤ r+(2*‖x‖+d)*d := by
  have nn := (norm_nonneg _).trans approx
  have size : ‖x+u‖ ≤ 2*‖x‖+d := by
    have triangle := norm_sub_le x (x-u)
    rw [sub_sub_cancel] at triangle
    linarith only [triangle, norm_add_le x u, approx]
  rw [show t-u*u = (t-x*x)+(x+u)*(x-u) by ring]
  refine (norm_add_le _ _).trans (add_le_add round ?_)
  rw [norm_mul]
  exact mul_le_mul size approx (norm_nonneg _) ((norm_nonneg _).trans size)

theorem first_step (old : ‖c-h‖ ≤ ν) (new : ‖c+u*u-v‖ ≤ ν)
    (input : ‖t-u*u‖ ≤ e) (inside : ‖u*u‖ ≤ R) :
    Disk R (fun z => c+z) h v t (R+2*ν) 1 ν e := by
  have nn := (norm_nonneg _).trans old
  constructor
  · have eq : (fun z : ℂ => c+z-h) = (fun z => z+(c-h)) := by funext; ring
    rw [eq]
    exact .up (.add .input (.const _)) (by linarith)
  · rw [show v-h = u*u+((c-h)-(c+u*u-v)) by ring]
    exact (norm_add_le _ _).trans
      (add_le_add inside ((norm_sub_le _ _).trans (by linarith only [old, new])))
  · rw [one_mul, show c+t-v = (t-u*u)+(c+u*u-v) by ring]
    exact (norm_add_le _ _).trans (add_le_add input new)

/-- An outward-rounded step. The local error allowance is required for
both finite ST steps. No noise is charged to the analytic polynomial. -/
theorem Disk.advance {nextH nextV : ℂ} {D' A' B' : ℝ}
    (prev : Disk R f h v t D A B e) (inside : ‖t‖ ≤ R) (pos : 0 ≤ e)
    (upper : ‖h‖ ≤ H) (old : ‖h*h+c-nextH‖ ≤ ν) (new : ‖v*v+c-nextV‖ ≤ ν)
    (variation : (2*H+D)*D+2*ν ≤ D')
    (sensitivity : 2*(H+D)*A ≤ A') (floor : 2*(H+D)*B+ν ≤ B') :
    Disk R (fun z => f z*f z+c) nextH nextV t D' A' B' e := by
  have nn := (norm_nonneg _).trans old
  have hv : ‖v‖ ≤ H+D := by
    have step := norm_add_le h (v-h)
    rw [add_sub_cancel] at step
    exact step.trans (add_le_add upper prev.interior)
  constructor
  · have eq : (fun z => f z*f z+c-nextH) =
        (fun z => (h+h+(f z-h))*(f z-h)+(h*h+c-nextH)) := by funext; ring
    rw [eq]
    have twice : Weighted R (fun _ => h+h) (2*H) :=
      .up (.const _) ((norm_add_le _ _).trans (by linarith))
    exact .up (.add (.mul (.add twice prev.expression) prev.expression) (.const _))
      ((add_le_add le_rfl (by linarith only [old, nn])).trans variation)
  · have size : ‖v+h‖ ≤ 2*H+D := (norm_add_le _ _).trans (by linarith only [upper, hv])
    rw [show nextV-nextH =
      (v+h)*(v-h)+((h*h+c-nextH)-(v*v+c-nextV)) by ring]
    refine (norm_add_le _ _).trans (le_trans (add_le_add ?_ ?_) variation)
    · rw [norm_mul]
      exact mul_le_mul size prev.interior (norm_nonneg _) ((norm_nonneg _).trans size)
    · exact (norm_sub_le _ _).trans (by linarith only [old, new])
  · have hf : ‖f t‖ ≤ H+D := by
      have step := norm_add_le h (f t-h)
      rw [add_sub_cancel] at step
      exact step.trans (add_le_add upper (prev.expression.at_point inside))
    have size : ‖f t+v‖ ≤ 2*(H+D) :=
      (norm_add_le _ _).trans (by linarith only [hf, hv])
    rw [show f t*f t+c-nextV = (f t+v)*(f t-v)+(v*v+c-nextV) by ring]
    refine (norm_add_le _ _).trans (le_trans (b := 2*(H+D)*(A*e+B)+ν) (add_le_add ?_ new) ?_)
    · rw [norm_mul]
      exact mul_le_mul size prev.transfer (norm_nonneg _) ((norm_nonneg _).trans size)
    · linarith only [mul_le_mul_of_nonneg_right sensitivity pos, floor]

/-- The same transport converts a measured ordinate to an observation at
the stored node, and an interpolated center back to the next finite state. -/
theorem Disk.ordinate {y : ℂ} {r : ℝ} (d : Disk R f h v t D A B e)
    (measured : ‖y-v‖ ≤ r) : ‖y-f t‖ ≤ r+(A*e+B) := by
  rw [← sub_sub_sub_cancel_right y (f t) v]
  exact (norm_sub_le _ _).trans (add_le_add measured d.transfer)

theorem Disk.resume {y : ℂ} {r : ℝ} (d : Disk R f h v t D A B e)
    (interpolation : ‖y-f t‖ ≤ r) : ‖y-v‖ ≤ r+(A*e+B) := by
  rw [← sub_add_sub_cancel y (f t) v]
  exact (norm_add_le _ _).trans (add_le_add interpolation d.transfer)

/-! ### Numerical certification of the Lagrange formula

Each MPIR result is a proposal. Only the bound for its residual is
used. In particular no accuracy of complex division is assumed. -/

theorem enclosed_product {x y z p q : ℂ} {d r b : ℝ}
    (left : ‖p-x‖ ≤ d) (right : ‖q-y‖ ≤ r) (round : ‖z-x*y‖ ≤ b) :
    ‖z-p*q‖ ≤ b+((‖x‖+d)*r+‖y‖*d) := by
  have size : ‖p‖ ≤ ‖x‖+d := by
    have step := norm_add_le x (p-x)
    rw [add_sub_cancel] at step
    exact step.trans (add_le_add le_rfl left)
  rw [show z-p*q = (z-x*y)-(p*(q-y)+y*(p-x)) by ring]
  refine (norm_sub_le _ _).trans (add_le_add round ((norm_add_le _ _).trans ?_))
  rw [norm_mul, norm_mul]
  exact add_le_add (mul_le_mul size right (norm_nonneg _) ((norm_nonneg _).trans size))
    (mul_le_mul_of_nonneg_left left (norm_nonneg _))

/-- Each fixed input factor and the centered value use this subtraction.
The second value may have its own independently transported error. -/
theorem enclosed_difference {x y z p q : ℂ} {d r b : ℝ}
    (left : ‖p-x‖ ≤ d) (right : ‖q-y‖ ≤ r) (round : ‖z-(x-y)‖ ≤ b) :
    ‖p-q-z‖ ≤ b+(d+r) := by
  have h := (norm_sub_le _ _).trans
    (add_le_add round ((norm_sub_le _ _).trans (add_le_add left right)))
  rw [norm_sub_rev]
  exact (by convert h using 2; ring)

/-- One pass of the product loop in InterpolationMath::Term. Each factor
may be a rounded difference, and each multiply may lose low limbs.
The prefix starts at either one or the noisy difference of ordinates. -/
inductive Product (seed : ℂ) (factor : ℂ → ℂ) : Finset ℂ → ℂ → ℝ → Prop where
  | start {x : ℂ} {r : ℝ} (seedError : ‖seed-x‖ ≤ r) : Product seed factor ∅ x r
  | step {p : Finset ℂ} {i x y z : ℂ} {r b d r' : ℝ} (fresh : i ∉ p)
      (prev : Product seed factor p x r)
      (difference : ‖factor i-y‖ ≤ b) (round : ‖z-x*y‖ ≤ d)
      (budget : d+((‖x‖+r)*b+‖y‖*r) ≤ r') :
      Product seed factor (insert i p) z r'

theorem Product.bound {seed x : ℂ} {r : ℝ} {factor : ℂ → ℂ}
    (prod : Product seed factor s x r) : ‖seed * (∏ j ∈ s, factor j) - x‖ ≤ r := by
  induction prod with
  | start h => simpa using h
  | @step p i x y z r b d r' fresh _ delta rounded budget ih =>
    have h := (enclosed_product ih delta rounded).trans budget
    rw [Finset.prod_insert fresh, norm_sub_rev]
    convert h using 2
    ring

/-- The rounded multiply and subtraction in the residual are not
assumed exact. Their absolute rounding bounds are charged as well. -/
theorem residual_bound {d₀ n₀ q mul sub : ℂ} {x y : ℝ}
    (product : ‖mul-d₀*q‖ ≤ x) (difference : ‖sub-(n₀-mul)‖ ≤ y) :
    ‖n₀-d₀*q‖ ≤ ‖sub‖+(x+y) := by
  rw [show n₀-d₀*q = sub+((mul-d₀*q)-(sub-(n₀-mul))) by ring]
  exact (norm_add_le _ _).trans
    (add_le_add le_rfl ((norm_sub_le _ _).trans (add_le_add product difference)))

theorem denominator {d d₀ : ℂ} {b r : ℝ}
    (component : 2*b ≤ ‖d₀‖) (uncertainty : ‖d-d₀‖ ≤ r) (small : r < b) :
    b < ‖d‖ := by
  have tri := norm_sub_le d (d-d₀)
  rw [sub_sub_cancel] at tri
  linarith only [component, uncertainty, small, tri]

theorem quotient {n d n₀ d₀ q : ℂ} {b r x y : ℝ} (pos : 0 < b) (lower : b ≤ ‖d‖)
    (num : ‖n-n₀‖ ≤ x) (den : ‖d-d₀‖ ≤ y) (residual : ‖n₀-d₀*q‖ ≤ r) :
    ‖q-n/d‖ ≤ (r+(x+y*‖q‖))/b := by
  have nz := norm_pos_iff.mp (pos.trans_le lower)
  apply (le_div_iff₀ pos).mpr
  refine (mul_le_mul_of_nonneg_left lower (norm_nonneg _)).trans ?_
  rw [norm_sub_rev, ← norm_mul, sub_mul, div_mul_cancel₀ _ nz,
    show n-q*d = (n₀-d₀*q)+((n-n₀)-(d-d₀)*q) by ring]
  refine (norm_add_le _ _).trans (add_le_add residual ((norm_sub_le _ _).trans ?_))
  rw [norm_mul]
  exact add_le_add num (mul_le_mul_of_nonneg_right den (norm_nonneg _))

/-- Compose the two independently rounded product chains with the actual
lower-bound and residual tests. No condition on how q was chosen. -/
theorem checked_term {i n₀ d₀ q : ℂ} {x y r b : ℝ}
    (num : Product (f i - f 0) (fun j => t-j) (s.erase i) n₀ x)
    (den : Product 1 (fun j => i-j) (s.erase i) d₀ y)
    (pos : 0 < b) (component : 2*b ≤ ‖d₀‖) (small : y < b)
    (residual : ‖n₀-d₀*q‖ ≤ r) :
    ‖q - ((f i-f 0) * ∏ j ∈ s.erase i, (t-j)) /
      (∏ j ∈ s.erase i, (i-j))‖ ≤ (r+(x+y*‖q‖))/b := by
  have d := den.bound
  rw [one_mul] at d
  exact quotient pos (denominator component d small).le num.bound d residual

/-- The proposed correction at a nonzero node equals a single complex
quotient before rounding. Zero is included in both products. -/
theorem term (f : ℂ → ℂ) (s : Finset ℂ) (i t : ℂ) :
    weight s i t * (f i - f 0) =
    ((f i-f 0) * ∏ j ∈ s.erase i, (t-j)) / ∏ j ∈ s.erase i, (i-j) := by
  rw [weight, Finset.prod_div_distrib, mul_comm, mul_div_assoc]

theorem centered_zero (zero : (0:ℂ) ∈ s) (f : ℂ → ℂ) (t : ℂ) :
    interpolate s f t = f 0 + ∑ i ∈ s.erase 0, weight s i t * (f i - f 0) := by
  rw [centered ⟨_,zero⟩ f t (f 0)]
  unfold interpolate
  rw [← Finset.add_sum_erase _ _ zero]
  simp

/-- Accumulation includes the rounding of every addition. This recursion
is independent of the order in which the indices were selected. -/
inductive Accumulate (f : ℂ → ℂ) (s : Finset ℂ) (t : ℂ) :
    Finset ℂ → ℂ → ℝ → Prop where
  | base {z : ℂ} {r : ℝ} (first : ‖z-f 0‖ ≤ r) : Accumulate f s t ∅ z r
  | next {p : Finset ℂ} {i z z' q : ℂ} {r b d r' : ℝ} (fresh : i ∉ p)
      (prev : Accumulate f s t p z r)
      (fraction : ‖q - ((f i-f 0) * ∏ j ∈ s.erase i, (t-j)) /
          (∏ j ∈ s.erase i, (i-j))‖ ≤ b)
      (rounded : ‖z'-(z+q)‖ ≤ d) (budget : r+(b+d) ≤ r') :
      Accumulate f s t (insert i p) z' r'

theorem Accumulate.bound {p : Finset ℂ} {z : ℂ} {r : ℝ}
    (data : Accumulate f s t p z r) :
    ‖z - (f 0 + ∑ i ∈ p, weight s i t * (f i-f 0))‖ ≤ r := by
  induction data with
  | base first => simpa using first
  | @next p i z z' q r b d r' fresh _ fraction rounded budget ih =>
    rw [Finset.sum_insert fresh, term]
    have h := (norm_add_le _ _).trans
      (add_le_add ih ((norm_add_le _ _).trans (add_le_add fraction rounded)))
    exact (by convert h.trans budget using 2; ring)

/-- Combined analytic and numerical endpoint bound. The constant h may
be large relative to the variation of the return. It cancels exactly
because the exact weights sum to one. -/
theorem endpoint_error {z : ℂ} {r : ℝ} (zero : (0:ℂ) ∈ s)
    (pos : 0 < R) (target : ‖t‖ ≤ R) (nodes : ∀ i ∈ s, ‖i‖ ≤ R/2)
    (analytic : Weighted R (fun x => f x-h) D) (data : Accumulate f s t (s.erase 0) z r) :
    ‖z-f t‖ ≤ r + D * ∏ i ∈ s, (2*‖t-i‖/R) := by
  have rem := remainder pos target nodes analytic
  have measured := data.bound
  rw [← centered_zero zero] at measured
  rw [← sub_add_sub_cancel z (interpolate s f t) (f t)]
  refine (norm_add_le _ _).trans (add_le_add measured ?_)
  rw [norm_sub_rev, centered ⟨_,zero⟩ f t h, ← sub_sub]
  exact rem

/-! ### The words inside a jump

An endpoint estimate says nothing about a skipped word by itself.
SparseReturns::Reserve checks the ordinary conversion a second time with
extra radius. A fast prefix already has slack in the current binade.
The first row without such a proof caps the usable prefix. -/

variable {fmt : SampleConversion.Format} {x y w g₀ E m : ℝ}

/-- Use the smaller component margin for a complex displacement. A
window is centered on the occurrence that passed the integer check.
Subsequent copies must pay for their displacement from that occurrence.
They do not get a fresh 1/32 spacing at every level. -/
inductive Reserved (fmt : SampleConversion.Format) (x m w : ℝ) : Prop where
  | general {g E : ℝ} (current : |g-x| ≤ E) (gate : Bounded fmt g (E+m) w)
  | window {g E origin : ℝ} (current : |g-origin| ≤ E) (gate : PrefixWindow fmt g E w)
      (margin : |origin-x| + m ≤ (2:ℝ)^(gate.e-digits fmt) / 32)

theorem Reserved.fast {g : ℝ} (current : |g-x| ≤ E) (gate : PrefixWindow fmt g E w)
    (margin : m ≤ (2:ℝ)^(gate.e-digits fmt) / 32) : Reserved fmt x m w :=
  .window current gate (by simpa using margin)

/-- Residual margin after a displacement. Both checks retain their
original evidence, so the conclusion can serve as an interior source
in the very same jump theorem, with no bound on nesting depth. -/
theorem Reserved.transfer {b : ℝ} (ready : Reserved fmt x m w)
    (pay : |x-y| + b ≤ m) : Reserved fmt y b w := by
  cases ready with
  | @general g E current gate =>
    refine .general (g := g) (E := E+m-b) ?_ (by rwa [sub_add_cancel])
    have tri := abs_add_le (g-x) (x-y)
    rw [sub_add_sub_cancel] at tri
    linarith only [tri, current, pay]
  | @window g E origin current gate margin =>
    refine .window current gate ?_
    have tri := abs_add_le (origin-x) (x-y)
    rw [sub_add_sub_cancel] at tri
    linarith only [tri, margin, pay]

theorem Reserved.shift (ready : Reserved fmt x m w) (moved : |x-y| ≤ m) :
    |w-y| < spacing fmt y := by
  cases ready with
  | @general g E current gate =>
    have d := (abs_add_le (g-x) (x-y)).trans (add_le_add current moved)
    rw [sub_add_sub_cancel] at d
    exact (checked_word gate d).2
  | @window g E origin current gate margin =>
    have a := (abs_add_le (w-g) (g-origin)).trans (add_le_add (prefix_distance gate) current)
    rw [sub_add_sub_cancel] at a
    have d := abs_add_le (origin-x) (x-y)
    rw [sub_add_sub_cancel] at d
    have b := (abs_add_le (w-origin) (origin-y)).trans (add_le_add a d)
    rw [sub_add_sub_cancel] at b
    have pos : 0 < (2:ℝ)^(gate.e-digits fmt) := by positivity
    have close : |w-y| < (2:ℝ)^(gate.e-digits fmt) := by
      linarith only [b, gate.small, margin, pos, moved]
    have step := abs_add_le (w-y) y
    rw [sub_add_cancel] at step
    have lower : (2:ℝ)^(gate.e-1) ≤ |y| := by
      linarith only [step, close, gate.interior]
    have log := (Int.zpow_le_iff_le_log (by decide : (1:ℕ) < 2)
      ((zpow_pos (by norm_num) _).trans_le lower)).mp lower
    apply close.trans_le
    apply spacing_lower
    unfold SampleConversion.exponent
    omega

/-- Justification of SparseReturns::Upper. A published word cannot
understate its center's exponent by more than one, even at a binade edge.
Use unbounded exponent units here, including for native subnormals. -/
theorem upper {k : ℤ} (base : (2:ℝ)^(k-1) ≤ |g₀|)
    (distance : |w-g₀|+E < (2:ℝ)^(k-digits fmt)) (disk : |g₀-x| ≤ E) :
    |x| ≤ |w| + 2 * (2:ℝ)^(SampleConversion.exponent w-digits fmt) := by
  have two : 2 ≤ digits fmt := by unfold digits; split <;> norm_num
  have one : (2:ℝ)^(k-digits fmt) ≤ 2^(k-2) :=
    zpow_le_zpow_right₀ (by norm_num) (by omega)
  have twice : (2:ℝ)^(k-1) = 2^(k-2)*2 := by
    rw [show k-1 = k-2+1 by omega, zpow_add₀ (by norm_num)]
    norm_num
  have left := abs_sub (w) (w-g₀)
  rw [sub_sub_cancel] at left
  have lower : (2:ℝ)^(k-2) ≤ |w| := by
    linarith only [left, base, distance, disk, abs_nonneg (g₀-x), twice, one]
  have log := (Int.zpow_le_iff_le_log (by decide : (1:ℕ) < 2)
    ((zpow_pos (by norm_num) _).trans_le lower)).mp lower
  have large : (2:ℝ)^(k-digits fmt) ≤ 2*(2:ℝ)^(SampleConversion.exponent w-digits fmt) := by
    rw [mul_comm, ← zpow_add_one₀ (by norm_num : (2:ℝ) ≠ 0)]
    apply zpow_le_zpow_right₀ (by norm_num)
    unfold SampleConversion.exponent
    omega
  have diff := (abs_add_le (w-g₀) (g₀-x)).trans (add_le_add le_rfl disk)
  rw [sub_add_sub_cancel] at diff
  have tri := abs_sub w (w-x)
  rw [sub_sub_cancel] at tri
  linarith only [tri, diff, distance, large]

/-- Both checks that can feed a prefix prove the upper bound used by the
next disk step. A nonzero margin rules out the exact-zero shortcut. -/
theorem Reserved.magnitude (ready : Reserved fmt x m w) (margin : 0 < m) :
    |x| ≤ |w| + 2 * (2:ℝ)^(SampleConversion.exponent w-digits fmt) := by
  cases ready with
  | @general g E current gate =>
    cases gate with
    | zero _ he _ => linarith only [current, margin, he, abs_nonneg (g-x)]
    | finite checked =>
      have base : (2:ℝ)^(checked.safeExponent-1) ≤ |g| :=
        (zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2)
          (sub_le_sub_right checked.small (1:ℤ))).trans checked.lower
      exact upper base checked.distance
        (current.trans (le_add_of_nonneg_right margin.le))
  | @window g E origin current gate room =>
    have pos : 0 < (2:ℝ)^(gate.e-digits fmt) := by positivity
    have close : |w-g|+(E + (2:ℝ)^(gate.e-digits fmt)/32) < (2:ℝ)^(gate.e-digits fmt) := by
      linarith only [prefix_distance gate, gate.small, pos]
    have step := abs_add_le (w-g) g
    rw [sub_add_cancel] at step
    have base : (2:ℝ)^(gate.e-1) ≤ |g| := by
      linarith only [step, gate.interior, prefix_distance gate, pos]
    apply upper base close
    have tri := abs_add_le (g-origin) (origin-x)
    rw [sub_add_sub_cancel] at tri
    linarith only [tri, current, room, margin]

/-- Every output still has its original logical index. A reused interior
is covered by a disk about a prefix value, even if that prefix itself
was obtained with the fast capture gate. -/
inductive Published (fmt : SampleConversion.Format) (st : ℕ → ℂ) (i : ℕ) (word : ℂ) : Prop where
  | checked {z : ℂ} {a b : ℝ} (row : Issued fmt st i z word a b)
  | interior {j : ℕ} {F : ℂ → ℂ} {t : ℂ} {R D A B e m : ℝ}
      (earlier : j < i) (disk : Disk R F (st j) (st i) t D A B e)
      (spare : D ≤ m) (real : Reserved fmt (st j).re m word.re)
      (imag : Reserved fmt (st j).im m word.im)

variable {st : ℕ → ℂ} {i : ℕ} {word z : ℂ}

theorem Published.bound (row : Published fmt st i word) :
    |word.re-(st i).re| < spacing fmt (st i).re ∧
    |word.im-(st i).im| < spacing fmt (st i).im := by
  cases row with
  | checked sample => exact sample.bound
  | interior _ disk spare real imag =>
    have d := disk.interior.trans spare
    rw [norm_sub_rev] at d
    exact ⟨real.shift (by simpa using (Complex.abs_re_le_norm _).trans d),
      imag.shift (by simpa using (Complex.abs_im_le_norm _).trans d)⟩

/-- A successful jump is both a new checkpoint with inherited uncertainty
and a publishable word. The same radius has to be transported on the
next jump or on resumption of the ordinary recurrence. -/
theorem endpoint {r extra total : ℝ} (zero : (0:ℂ) ∈ s) (pos : 0 < R)
    (target : ‖t‖ ≤ R) (nodes : ∀ j ∈ s, ‖j‖ ≤ R/2)
    (disk : Disk R f h (st i) t D A B e) (data : Accumulate f s t (s.erase 0) z r)
    (analytic : r + D * ∏ j ∈ s, (2*‖t-j‖/R) ≤ extra)
    (budget : extra + (A*e+B) ≤ total)
    (real : Bounded fmt z.re total word.re) (imag : Bounded fmt z.im total word.im) :
    ‖z-st i‖ ≤ total ∧ Published fmt st i word := by
  have estimate := endpoint_error zero pos target nodes disk.expression data
  have radius := (disk.resume (estimate.trans analytic)).trans budget
  exact ⟨radius, .checked (.ordinary (.mapped (.record radius)) real imag)⟩

open HybridReturnMap

/-- Covers an arbitrary stopped prefix, including a stop in the middle
of a jump. The word bound is before any lossy encoder. As for ordinary
Hierarchical, agreement with the ST stopping index is not required. -/
theorem commit {Storage Stop : Type} (words : ℕ → ℂ) (indices : List ℕ)
    (push : Storage → ℂ → Storage) (initial : Storage)
    (ordinary : Producer → Option (Storage × Stop)) (selected : Producer) (stop : Stop)
    (accepted : ∀ j ∈ indices, Published fmt st j (words j)) :
    finish push ordinary selected stop ((indices.map words).map Event.append) initial =
      some ((indices.map words).foldl push initial, stop) ∧
    ∀ j ∈ indices, |(words j).re-(st j).re| < spacing fmt (st j).re ∧
      |(words j).im-(st j).im| < spacing fmt (st j).im :=
  ⟨whole_commit .., fun j hj => (accepted j hj).bound⟩

/-! ### Capture and work accounting -/

/-- Layout in 32-bit words, conditioned on the optional wide capture.
Two control words and two tags precede the pair of full anchor components.
The two projections in each ordinary row have their own tags. -/
theorem capture_layout (wide narrow j count : ℕ) (row : j < count) :
    let first := 4+2*wide
    let stride := 2*(narrow+1)
    2+2+2*wide ≤ first + stride*j ∧
    first + stride*j + stride ≤ first + stride*count := by
  intro first stride
  have bound := Nat.mul_le_mul_left stride row
  change stride * (j+1) ≤ stride * count at bound
  rw [Nat.mul_succ] at bound
  unfold first
  omega

/-- A preflight rejection leaves the active cursor untouched.
A successful jump issues the p-1 frozen interior positions and one
endpoint. Either branch can be followed by a period or cancellation. -/
def proposed (i p : ℕ) (accepted : Bool) : ℕ × List ℕ :=
  if accepted then (i+p, (List.range (p-1)).map (fun j => i+j+1) ++ [i+p]) else (i, [])

theorem rejected (i p : ℕ) : proposed i p false = (i, []) := rfl

theorem committed_indices (i p : ℕ) (pos : 0 < p) :
    (proposed i p true).2 = (List.range p).map (fun j => i+j+1) := by
  obtain ⟨q,rfl⟩ := Nat.exists_eq_succ_of_ne_zero pos.ne'
  simp [proposed, List.range_succ, Nat.add_assoc]

/-- With one partially used batch and one outstanding batch, a cut
costs at most two batches, including the duplicate seed on resumption.
Restores for reasons other than the cut are accounted for separately. -/
theorem cut_cost {batch used queued seed : ℕ}
    (took : 1 ≤ used) (active : used ≤ batch)
    (lookahead : queued ≤ batch) (resume : seed ≤ 1) :
    batch - used + queued + seed ≤ 2*batch := by omega

/-- With the production minimum length (16 batches) at least 7/8 of the
GPU row work of *completed* jumps is avoided after charging cuts, across
any number of levels. Partial terminal jumps need no credit here. -/
theorem charged_cuts {batch n : ℕ} (length cut : ℕ → ℕ)
    (long : ∀ j < n, 16*batch ≤ length j) (charge : ∀ j < n, cut j ≤ 2*batch) :
    8 * ∑ j ∈ Finset.range n, cut j ≤ ∑ j ∈ Finset.range n, length j := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun j hj => ?_
  have mem := Finset.mem_range.mp hj
  have a := long j mem
  have b := charge j mem
  omega

/-- A sufficient condition for a strict improvement in GPU work including
unrelated retries, speculative captures and discarded terminal rows.
This is a deterministic count, not a wall-clock speedup claim. -/
theorem gpu_saving {ordinary skipped cut extra gpu : ℕ}
    (account : gpu ≤ ordinary + cut + extra)
    (cuts : 8 * cut ≤ skipped) (other : 8 * extra < 7 * skipped) :
    gpu < ordinary + skipped := by omega

end
end FractalSharkProofs.ReferenceOrbit.InterpolatedReturnMap
