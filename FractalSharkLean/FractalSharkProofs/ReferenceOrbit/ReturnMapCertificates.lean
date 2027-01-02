module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapReuse
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! # Local certificates used by the sparse return implementation

Bridge arithmetic comparisons to the abstract enclosures. The measured
bounds on MPIR operations, upward norms and copies remain hypotheses.
Neither the quotient selected by a division routine nor the heuristic
ranking of possible observations has to be accurate by itself. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapCertificates
noncomputable section

open HierarchicalReturnMap InterpolatedReturnMap
open scoped Classical

variable {R D a b m : ℝ} {fmt : SampleConversion.Format}
    {t x y u v : ℂ} {s : Finset ℂ} {f : ℂ → ℂ}

/-- SampleEnvelope::Accept computes the center-to-word error by a
finite subtraction. The distance charge includes both this rounding
and the inherited radius. A conservative crossing test may choose the
smaller binade unnecessarily. -/
theorem measured_gate {g w diff ρ E floor : ℝ} {k : ℤ} {cross : Bool}
    (conversion : SampleConversion.convert fmt g = some w)
    (lo : (2:ℝ)^(k-1) ≤ |g|) (lower : floor ≤ |g|)
    (guard : cross = false → (2:ℝ)^(k-1) + E < floor)
    (rounded : |diff-(g-w)| ≤ ρ)
    (accept : E + (ρ+|diff|) < (2:ℝ)^(k-digits fmt-(if cross then 1 else 0))) :
    Bounded fmt g E w := by
  have d := abs_sub diff (diff-(g-w))
  rw [sub_sub_cancel,abs_sub_comm g w] at d
  apply Bounded.finite
  refine ⟨k,k-(if cross then 1 else 0),conversion,lo,?_,?_,?_⟩
  · cases cross <;> simp
  · cases cross
    · exact .inr ⟨by simp,(guard rfl).le.trans lower⟩
    · exact .inl (by simp)
  · rw [sub_right_comm]
    linarith only [accept,d,rounded]

/-- The coordinate upper estimates used by SparseReturns::Upper imply
the complex magnitude bound needed by the disk scan. -/
theorem prefix_upper {H : ℝ} (pos : 0 < m)
    (rx : Reserved fmt x.re m y.re) (ry : Reserved fmt x.im m y.im)
    (nonneg : 0 ≤ H)
    (norm : (|y.re| + 2*(2:ℝ)^(SampleConversion.exponent y.re-digits fmt))^2 +
      (|y.im| + 2*(2:ℝ)^(SampleConversion.exponent y.im-digits fmt))^2 ≤ H^2) :
    ‖x‖ ≤ H := by
  apply (sq_le_sq₀ (norm_nonneg _) nonneg).mp
  have a := pow_le_pow_left₀ (abs_nonneg _) (rx.magnitude pos) 2
  have b := pow_le_pow_left₀ (abs_nonneg _) (ry.magnitude pos) 2
  rw [sq_abs] at a b
  rw [Complex.sq_norm,Complex.normSq_apply,← pow_two,← pow_two]
  exact (add_le_add a b).trans norm

/-- The lower bound used by Term need only hold on one component of
the calculated denominator. Both coordinate lower estimates may be
rounded down independently. -/
theorem component_lower {d : ℂ} {loX loY : ℝ}
    (rx : loX ≤ |d.re|) (ry : loY ≤ |d.im|) (select : 2*b ≤ max loX loY) :
    2*b ≤ ‖d‖ :=
  select.trans (max_le (rx.trans (Complex.abs_re_le_norm _))
    (ry.trans (Complex.abs_im_le_norm _)))

/-- A list of observations is indexed by slots before it becomes a set
of nodes. Passing the denominator check at every nonzero slot forces
injectivity, even with rounded denominator products. The multiplier
is one for the omitted-factor loop and t minus the selected node for
the shared-product loop. -/
theorem distinct_scaled {ι : Type} [DecidableEq ι] {slots : Finset ι}
    (zero : ι) (node extra den : ι → ℂ) (gap error : ι → ℝ)
    (checks : ∀ i ∈ slots, i ≠ zero →
      2*gap i ≤ ‖den i‖ ∧ error i < gap i ∧
      ‖extra i * (∏ j ∈ slots.erase i, (node i-node j))-den i‖ ≤ error i) :
    Set.InjOn node (slots : Set ι) := by
  have different (i j : ι) (hi : i ∈ slots) (hj : j ∈ slots) (nz : i ≠ zero)
      (diff : i ≠ j) : node i ≠ node j := by
    intro equal
    obtain ⟨lower,small,product⟩ := checks i hi nz
    have proved := denominator lower product small
    have pos := lt_of_le_of_lt ((norm_nonneg _).trans product) small
    rw [Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨diff.symm,hj⟩) (sub_eq_zero.mpr equal),
      mul_zero, norm_zero] at proved
    exact (not_lt_of_ge pos.le) proved
  intro i hi j hj equal
  by_contra diff
  by_cases base : i = zero
  · exact different j i hj hi (by rw [← base]; exact Ne.symm diff) (Ne.symm diff) equal.symm
  exact different i j hi hj base diff equal

theorem distinct {ι : Type} [DecidableEq ι] {slots : Finset ι}
    (zero : ι) (node : ι → ℂ) (den : ι → ℂ) (gap error : ι → ℝ)
    (checks : ∀ i ∈ slots, i ≠ zero →
      2*gap i ≤ ‖den i‖ ∧ error i < gap i ∧
      ‖(∏ j ∈ slots.erase i, (node i-node j))-den i‖ ≤ error i) :
    Set.InjOn node (slots : Set ι) := by
  apply distinct_scaled zero node (fun _ => 1) den gap error
  simpa only [one_mul] using checks

/-- One pass of the outward remainder-product loop. Each observed
gap is its own rounded subtraction and each multiplication can round up.
Only arithmetic already paid for by the scan may enter the charge. -/
inductive Remainder (R D : ℝ) (t : ℂ) : Finset ℂ → ℝ → Prop where
  | start : Remainder R D t ∅ D
  | factor {p : Finset ℂ} {i gap : ℂ} {r ρ ratio next : ℝ} (fresh : i ∉ p)
      (prev : Remainder R D t p r) (round : ‖gap-(t-i)‖ ≤ ρ)
      (scale : 2*(‖gap‖+ρ)/R ≤ ratio) (up : r*ratio ≤ next) :
      Remainder R D t (insert i p) next

theorem Remainder.bound (charge : Remainder R D t s a) (pos : 0 < R) (nn : 0 ≤ D) :
    D * ∏ i ∈ s, (2*‖t-i‖/R) ≤ a := by
  induction charge with
  | start => simp
  | @factor p i gap r ρ ratio next fresh _ round scale up ih =>
    have norm := norm_sub_le gap (gap-(t-i))
    rw [sub_sub_cancel] at norm
    have frac : 2*‖t-i‖/R ≤ ratio := by
      refine le_trans ?_ scale
      exact div_le_div_of_nonneg_right (by linarith only [norm,round]) pos.le
    rw [Finset.prod_insert fresh,mul_left_comm,mul_comm (2*‖t-i‖/R)]
    exact (mul_le_mul ih frac (by positivity)
      ((mul_nonneg nn (Finset.prod_nonneg fun _ _ => by positivity)).trans ih)).trans up

/-- The common numerator P(t) contains the factor omitted in the usual
i-th Lagrange basis. Multiplying the denominator by that same factor
preserves the term. At an exact hit the evaluator uses the original
formula instead, so no assertion about division by zero is needed. -/
theorem shared_term {i : ℂ} (mem : i ∈ s) (away : t ≠ i) (v : ℂ) :
    (v * ∏ j ∈ s, (t-j)) / (∏ j ∈ s, if j = i then t-j else i-j) =
      (v * ∏ j ∈ s.erase i, (t-j)) / (∏ j ∈ s.erase i, (i-j)) := by
  rw [← Finset.mul_prod_erase s (fun j => t-j) mem,
      ← Finset.mul_prod_erase s (fun j => if j = i then t-j else i-j) mem, ite_eq_left rfl]
  have reduce : (∏ j ∈ s.erase i, if j = i then t-j else i-j) =
      ∏ j ∈ s.erase i, (i-j) :=
    Finset.prod_congr rfl fun _ hj => ite_eq_right (Finset.mem_erase.mp hj).1
  rw [reduce, mul_left_comm v (t-i), mul_div_mul_left _ _ (sub_ne_zero.mpr away)]

/-- The checked shared-product quotient supplies exactly the fraction
bound required by InterpolatedReturnMap.Accumulate.next. The grid for
the ordinate difference, each multiplication and the quotient may differ.
The common product error is charged to every term, with no independence
assumption and no hypothesis on the accuracy of the trial division. -/
theorem checked_shared_term {i w p n d q : ℂ} {dw dp dn dx dd r b : ℝ}
    (mem : i ∈ s)
    (offset : ‖(f i-f 0)-w‖ ≤ dw)
    (common : Product 1 (fun j => t-j) s p dp)
    (rounded : ‖n-w*p‖ ≤ dn)
    (paid : dn+((‖w‖+dw)*dp+‖p‖*dw) ≤ dx)
    (den : Product 1 (fun j => if j = i then t-j else i-j) s d dd)
    (pos : 0 < b) (component : 2*b ≤ ‖d‖) (small : dd < b)
    (residual : ‖n-d*q‖ ≤ r) :
    ‖q - ((f i-f 0) * ∏ j ∈ s.erase i, (t-j)) / (∏ j ∈ s.erase i, (i-j))‖ ≤
      (r+(dx+dd*‖q‖))/b := by
  have num := common.bound
  have denom := den.bound
  rw [one_mul] at num denom
  have mul := enclosed_product offset num rounded
  rw [norm_sub_rev] at mul
  have lo := denominator component denom small
  have away : t ≠ i := by
    intro hit
    rw [Finset.prod_eq_zero mem (by simp [hit]), norm_zero] at lo
    exact (not_lt_of_ge pos.le) lo
  rw [← shared_term mem away]
  exact quotient pos lo.le (mul.trans paid) denom residual

/-- Both execution paths certify the same centered correction. The
shared case charges a possibly different product grid for each term. -/
inductive CorrectionProducts (f : ℂ → ℂ) (s : Finset ℂ) (i t n d : ℂ) (x y : ℝ) : Prop where
  | separate (num : Product (f i-f 0) (fun j => t-j) (s.erase i) n x)
      (den : Product 1 (fun j => i-j) (s.erase i) d y)
  | shared {w p : ℂ} {dw dp dn : ℝ} (mem : i ∈ s)
      (offset : ‖(f i-f 0)-w‖ ≤ dw)
      (common : Product 1 (fun j => t-j) s p dp)
      (rounded : ‖n-w*p‖ ≤ dn)
      (paid : dn+((‖w‖+dw)*dp+‖p‖*dw) ≤ x)
      (den : Product 1 (fun j => if j = i then t-j else i-j) s d y)

/-- A computed correction may be arbitrary. A residual check with
independently rounded multiply and subtract certifies the quotient. -/
structure Correction (f : ℂ → ℂ) (s : Finset ℂ) (i t q : ℂ) (cost : ℝ) where
  num : ℂ
  den : ℂ
  mul : ℂ
  sub : ℂ
  x : ℝ
  y : ℝ
  base : ℝ
  productCost : ℝ
  subtractCost : ℝ
  factors : CorrectionProducts f s i t num den x y
  pos : 0 < base
  component : 2*base ≤ ‖den‖
  small : y < base
  product : ‖mul-den*q‖ ≤ productCost
  difference : ‖sub-(num-mul)‖ ≤ subtractCost
  charge : (‖sub‖+(productCost+subtractCost)+(x+y*‖q‖))/base ≤ cost

theorem Correction.bound {i q : ℂ} (corr : Correction f s i t q a) :
    ‖q - ((f i-f 0) * ∏ j ∈ s.erase i, (t-j)) / (∏ j ∈ s.erase i, (i-j))‖ ≤ a := by
  have residual := residual_bound corr.product corr.difference
  refine le_trans ?_ corr.charge
  cases corr.factors with
  | separate num den =>
    exact checked_term num den corr.pos corr.component corr.small residual
  | shared mem offset common rounded paid den =>
    exact checked_shared_term mem offset common rounded paid den corr.pos corr.component corr.small residual

/-- The numerical certificate includes the analytic allowance *before*
the first term. Keep the real lower bound of that allowance through
all later additions. This matches InterpolateEndpoint's evaluation order. -/
inductive Evaluation (f : ℂ → ℂ) (s : Finset ℂ) (t : ℂ) (rem : ℝ) :
    Finset ℂ → ℂ → ℝ → Prop where
  | base {z measured : ℂ} {obs copy cost : ℝ}
      (observed : ‖measured-f 0‖ ≤ obs) (round : ‖z-measured‖ ≤ copy)
      (paid : rem + obs + copy ≤ cost) : Evaluation f s t rem ∅ z cost
  | add {p : Finset ℂ} {i z z' q : ℂ} {r a b r' : ℝ} (fresh : i ∉ p)
      (prev : Evaluation f s t rem p z r) (term : Correction f s i t q a)
      (round : ‖z'-(z+q)‖ ≤ b) (up : r+(a+b) ≤ r') :
      Evaluation f s t rem (insert i p) z' r'

theorem Evaluation.separate {rem : ℝ} {p : Finset ℂ}
    (evaluation : Evaluation f s t rem p y a) :
    ∃ r, Accumulate f s t p y r ∧ r + rem ≤ a := by
  induction evaluation with
  | base observed round paid =>
    have d := (norm_add_le _ _).trans (add_le_add round observed)
    rw [sub_add_sub_cancel] at d
    exact ⟨_,.base d, by linarith only [paid]⟩
  | @add p i z z' q r a b r' fresh _ term round up ih =>
    obtain ⟨prior,acc,covered⟩ := ih
    have check := term.bound
    exact ⟨prior+(a+b),.next fresh acc check round le_rfl, by linarith only [up,covered]⟩

/-- A single bound joining the performed remainder scan, copy and
finite correction steps, applicable directly to the next checkpoint. -/
theorem evaluated {h : ℂ} {rem : ℝ}
    (pos : 0 < R) (zero : 0 ∈ s) (inside : ‖t‖ ≤ R)
    (nodes : ∀ i ∈ s, ‖i‖ ≤ R/2) (weighted : Weighted R (fun u => f u-h) D)
    (charge : Remainder R D t s rem) (calcSteps : Evaluation f s t rem (s.erase 0) y a) :
    ‖y-f t‖ ≤ a := by
  obtain ⟨_,parts,budget⟩ := calcSteps.separate
  have paid := charge.bound pos ((norm_nonneg _).trans (weighted.at_point inside))
  exact (endpoint_error zero pos inside nodes weighted parts).trans
    ((add_le_add le_rfl paid).trans budget)

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapCertificates
