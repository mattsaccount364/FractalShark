module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalTransport
public import FractalSharkProofs.ReferenceOrbit.MPIRArithmetic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! The positive binary64 specialization of PropagateJetFinite. The
assumption on a native rounded operation applies only to normal inputs
with a full bit of headroom. Interval endpoints below are integer
exponents, independent of any view or engine. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalRounds
noncomputable section

open NewtonHierarchicalTransport

def span (lo hi : ℤ) (v : ℝ) := (2:ℝ)^lo ≤ v ∧ v ≤ (2:ℝ)^hi

/-- A positive arithmetic result rounded to binary64 and incremented
one encoding. Only the inequalities are trusted, and only in range. -/
def Outward (up : ℝ → ℝ) := ∀ v, span (-1022) 1022 v → v ≤ up v ∧ up v ≤ 2*v

structure Paid (lo hi : ℤ) (exactValue stored : ℝ) : Prop where
  exactPos : 0 ≤ exactValue
  enough : exactValue ≤ stored
  range : span lo hi stored

variable {l h j k : ℤ} {x y a b : ℝ} {up : ℝ → ℝ}

theorem start (r : span l h x) : Paid l h x x :=
  ⟨(by positivity : (0:ℝ) ≤ 2^l).trans r.1, le_rfl, r⟩

private theorem mono {i j : ℤ} (ij : i ≤ j) : (2:ℝ)^i ≤ 2^j :=
  zpow_le_zpow_right₀ (by norm_num) ij

private theorem twice_pow (i : ℤ) : (2:ℝ)^(i+1) = 2*2^i := by
  rw [zpow_add₀ (by norm_num),zpow_one,mul_comm]

theorem Paid.round (w : Paid l h x a) (rule : Outward up)
    (low : -1022 ≤ l) (high : h ≤ 1022) : Paid l (h+1) x (up a) := by
  obtain ⟨under,over⟩ := rule a ⟨(mono low).trans w.range.1, w.range.2.trans (mono high)⟩
  exact ⟨w.exactPos, w.enough.trans under,w.range.1.trans under,
    over.trans (by rw [twice_pow]; exact mul_le_mul_of_nonneg_left w.range.2 (by norm_num))⟩

theorem Paid.twice (w : Paid l h x a) :
    Paid (l+1) (h+1) (2*x) (2*a) := by
  have zero : (0:ℝ) ≤ 2 := by norm_num
  refine ⟨mul_nonneg zero w.exactPos,mul_le_mul_of_nonneg_left w.enough zero,?_⟩
  unfold span
  rw [twice_pow,twice_pow]
  exact ⟨mul_le_mul_of_nonneg_left w.range.1 zero,mul_le_mul_of_nonneg_left w.range.2 zero⟩

theorem Paid.mul (w : Paid l h x a) (v : Paid j k y b) (rule : Outward up)
    (low : -1022 ≤ l+j) (high : h+k ≤ 1022) :
    Paid (l+j) (h+k+1) (x*y) (up (a*b)) := by
  have ap := w.exactPos.trans w.enough
  have bp := v.exactPos.trans v.enough
  apply Paid.round _ rule low high
  refine ⟨mul_nonneg w.exactPos v.exactPos,mul_le_mul w.enough v.enough v.exactPos ap,?_⟩
  unfold span
  rw [zpow_add₀ (by norm_num),zpow_add₀ (by norm_num : (2:ℝ) ≠ 0) h]
  exact ⟨mul_le_mul w.range.1 v.range.1 (by positivity) ap,
    mul_le_mul w.range.2 v.range.2 bp (by positivity)⟩

theorem Paid.add (w : Paid l h x a) (v : Paid j k y b) (rule : Outward up)
    (low : -1022 ≤ max l j) (high : max h k + 1 ≤ 1022) :
    Paid (max l j) (max h k + 1 + 1) (x+y) (up (a+b)) := by
  apply Paid.round _ rule low high
  refine ⟨add_nonneg w.exactPos v.exactPos, add_le_add w.enough v.enough,?_,?_⟩
  · rcases le_total l j with h | h
    · rw [max_eq_right h]
      exact v.range.1.trans (le_add_of_nonneg_left (w.exactPos.trans w.enough))
    · rw [max_eq_left h]
      exact w.range.1.trans (le_add_of_nonneg_right (v.exactPos.trans v.enough))
  · rw [twice_pow,two_mul]
    exact add_le_add (w.range.2.trans (mono (le_max_left _ _)))
      (v.range.2.trans (mono (le_max_right _ _)))

/-- Bids converted to local absolute charges by the two projected
complex products. Each input is the same *upper* norm as in the HDR
version, scaled into binary64 without loss. -/
def charge (u noise : Radii) : Radii :=
  ⟨noise.z, noise.d * (1+u.d), noise.q * (u.z*u.q+u.d*u.d)⟩

def advance (up : ℝ → ℝ) (u e noise : Radii) : Radii :=
  let add := fun a b => up (a+b)
  let mul := fun a b => up (a*b)
  let upper := add u.z e.z
  let cross := add (mul u.q e.z) (mul (add (2*u.d) e.d) e.d)
  ⟨add (mul (add (2*u.z) e.z) e.z) noise.z,
    add (2 * add (mul upper e.d) (mul u.d e.z)) (mul noise.d (add 1 u.d)),
    add (2 * add (mul upper e.q) cross)
      (mul noise.q (add (mul u.z u.q) (mul u.d u.d)))⟩

/-- No products of two arbitrarily small radii are formed. For example
the mixed term (2D+eD)eD borrows its lower bound from D. Every call
of Paid.add and Paid.mul checks both exponent ends independently. -/
theorem transport (rule : Outward up) (u e noise : Radii)
    (z : span (-128) 241 u.z) (d : span (-128) 241 u.d) (q : span (-128) 241 u.q)
    (ez : span (-880) 241 e.z) (ed : span (-880) 241 e.d) (eq : span (-880) 241 e.q)
    (nz : span (-880) 241 noise.z) (nd : span (-880) 241 noise.d) (nq : span (-128) 241 noise.q) :
    (propagate u e (charge u noise)).Dom (advance up u e noise) := by
  have one := start (show span 0 0 1 by simp [span])
  have upper := (start z).add (start ez) rule (by decide) (by decide)
  have z1 := (start z).twice.add (start ez) rule (by decide) (by decide)
  have z2 := z1.mul (start ez) rule (by decide) (by decide)
  have value := z2.add (start nz) rule (by decide) (by decide)
  have d1 := upper.mul (start ed) rule (by decide) (by decide)
  have d2 := (start d).mul (start ez) rule (by decide) (by decide)
  have d3 := d1.add d2 rule (by decide) (by decide)
  have d4 := one.add (start d) rule (by decide) (by decide)
  have d5 := (start nd).mul d4 rule (by decide) (by decide)
  have slope := d3.twice.add d5 rule (by decide) (by decide)
  have q1 := (start q).mul (start ez) rule (by decide) (by decide)
  have q2 := (start d).twice.add (start ed) rule (by decide) (by decide)
  have q3 := q2.mul (start ed) rule (by decide) (by decide)
  have q4 := q1.add q3 rule (by decide) (by decide)
  have q5 := upper.mul (start eq) rule (by decide) (by decide)
  have q6 := q5.add q4 rule (by decide) (by decide)
  have q7 := (start z).mul (start q) rule (by decide) (by decide)
  have q8 := (start d).mul (start d) rule (by decide) (by decide)
  have q9 := q7.add q8 rule (by decide) (by decide)
  have q10 := (start nq).mul q9 rule (by decide) (by decide)
  have curvature := q6.twice.add q10 rule (by decide) (by decide)
  exact ⟨value.enough,slope.enough,curvature.enough⟩

/-- Common-exponent norm. The smaller component may be 511 binary
orders down before its square leaves the normal range. The larger
component is at least 1. The square root is charged separately. -/
theorem norm (rule : Outward up) (u : span (-511) 1 x) (v : span (-511) 1 y)
    (dominant : 1 ≤ x ∨ 1 ≤ y) :
    Real.sqrt (x*x+y*y) ≤ up (Real.sqrt (up (up (x*x)+up (y*y)))) := by
  have xx := (start u).mul (start u) rule (by decide) (by decide)
  have yy := (start v).mul (start v) rule (by decide) (by decide)
  have s := xx.add yy rule (by decide) (by decide)
  refine (Real.sqrt_le_sqrt s.enough).trans (rule _ ?_).1
  constructor
  · refine (mono (show -1022 ≤ (0:ℤ) by decide)).trans ?_
    rw [zpow_zero,← Real.sqrt_one]
    apply Real.sqrt_le_sqrt
    refine le_trans ?_ s.enough
    rcases dominant with hx | hy
    · nlinarith [mul_self_nonneg y]
    · nlinarith [mul_self_nonneg x]
  · refine le_trans ?_ (mono (show 8 ≤ (1022:ℤ) by decide))
    refine (Real.sqrt_le_sqrt s.range.2).trans ?_
    change Real.sqrt ((2:ℝ)^(5:ℤ)) ≤ (2:ℝ)^(8:ℤ)
    apply Real.sqrt_le_iff.mpr
    norm_num

/-- A product in the two CPU implementations of 2 Z D + 1.
At the slope width the host copies a coordinate component, doubles it,
and multiplies it by one slope component. All three relative bounds
are assumptions on the MPIR primitives. -/
def HostProduct (ε x d p : ℝ) : Prop :=
  ∃ a b, |a-x| ≤ ε*|x| ∧ |b-2*a| ≤ ε*|2*a| ∧ |p-b*d| ≤ ε*|b*d|

/-- Sum of two signed products followed by a store. The real branch
absorbs the sign of the subtract into its second component. -/
def HostAxis (ε x y u v result : ℝ) : Prop :=
  ∃ p q t, HostProduct ε x u p ∧ HostProduct ε y v q ∧
    |t-(p+q)| ≤ ε*(|p|+|q|) ∧ |result-t| ≤ ε*|t|

variable {ε z d x₀ y₀ u v p : ℝ}

private theorem size_of_error {s t cost bound : ℝ}
    (err : |s-t| ≤ cost) (exactBound : |t| ≤ bound) : |s| ≤ cost + bound := by
  simpa using (abs_sub_le s t 0).trans (add_le_add err (by simpa using exactBound))

theorem HostProduct.price (h : HostProduct ε x₀ u p)
    (small : ε ≤ 1/16) (pos : 0 ≤ ε) (hx : |x₀| ≤ z) (hu : |u| ≤ d) :
    |p - 2*x₀*u| ≤ 9*ε*(z*d) ∧ |p| ≤ 3*(z*d) := by
  obtain ⟨a,b,ha,hb,hp⟩ := h
  have hz := (abs_nonneg _).trans hx
  have hd := (abs_nonneg _).trans hu
  have copy := ha.trans (mul_le_mul_of_nonneg_left hx pos)
  have ca : |a| ≤ 2*z := by
    have hh := size_of_error copy hx
    nlinarith only [hh,hz,mul_le_mul_of_nonneg_right small hz]
  have doubleAbs (s : ℝ) : |2*s| = 2*|s| := by rw [abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 2)]
  have dbl : |b-2*x₀| ≤ 6*ε*z := by
    have bill := (abs_sub_le b (2*a) (2*x₀)).trans (add_le_add hb (le_refl _))
    rw [← mul_sub, doubleAbs, doubleAbs] at bill
    nlinarith only [bill,copy,mul_le_mul_of_nonneg_left ca pos]
  have cb : |b| ≤ 3*z := by
    have hh := size_of_error dbl (le_of_eq (doubleAbs x₀))
    nlinarith only [hh,hx,hz,mul_le_mul_of_nonneg_right small hz]
  have paid : |p - 2*x₀*u| ≤ 9*ε*(z*d) := by
    have bill := (abs_sub_le p (b*u) (2*x₀*u)).trans (add_le_add hp (le_refl _))
    rw [← sub_mul, abs_mul, abs_mul] at bill
    have h1 := mul_le_mul cb hu (abs_nonneg _) (by positivity)
    have h2 := mul_le_mul dbl hu (abs_nonneg _) (by positivity)
    nlinarith only [bill,h2,mul_le_mul_of_nonneg_left h1 pos]
  refine ⟨paid,?_⟩
  have cast : |2*x₀*u| ≤ 2*(z*d) := by
    rw [abs_mul, doubleAbs, mul_assoc]
    exact mul_le_mul_of_nonneg_left (mul_le_mul hx hu (abs_nonneg _) hz) (by norm_num)
  nlinarith only [size_of_error paid cast,mul_le_mul_of_nonneg_right small (mul_nonneg hz hd),
    mul_nonneg hz hd]

theorem HostAxis.price (h : HostAxis ε x₀ y₀ u v p)
    (small : ε ≤ 1/16) (pos : 0 ≤ ε) (hx : |x₀| ≤ z) (hy : |y₀| ≤ z)
    (hu : |u| ≤ d) (hv : |v| ≤ d) :
    |p-(2*x₀*u+2*y₀*v)| ≤ 31*ε*(z*d) ∧ |p| ≤ 8*(z*d) := by
  obtain ⟨a,b,t,ha,hb,ht,hp⟩ := h
  obtain ⟨ea,ca⟩ := ha.price small pos hx hu
  obtain ⟨eb,cb⟩ := hb.price small pos hy hv
  have nonneg := mul_nonneg ((abs_nonneg _).trans hx) ((abs_nonneg _).trans hu)
  have price := mul_le_mul_of_nonneg_right small nonneg
  have m : |t| ≤ 7*(z*d) := by
    have hh := size_of_error ht ((abs_add_le a b).trans (add_le_add ca cb))
    nlinarith only [hh,price,nonneg,mul_le_mul_of_nonneg_left (add_le_add ca cb) pos]
  have paid : |p-(2*x₀*u+2*y₀*v)| ≤ 31*ε*(z*d) := by
    have pair : |(a+b)-(2*x₀*u+2*y₀*v)| ≤ |a-2*x₀*u|+|b-2*y₀*v| := by
      rw [add_sub_add_comm]
      exact abs_add_le _ _
    have shift := (abs_sub_le t (a+b) _).trans (add_le_add ht (pair.trans (add_le_add ea eb)))
    have bill := (abs_sub_le p t _).trans (add_le_add hp shift)
    nlinarith only [bill,mul_le_mul_of_nonneg_left m pos,
      mul_le_mul_of_nonneg_left (add_le_add ca cb) pos]
  refine ⟨paid,?_⟩
  nlinarith only [size_of_error hp m,price,nonneg,mul_le_mul_of_nonneg_left m pos]

/-- Includes the final unit addition and all four real products at their
own exponents. The magnitude of the derivative alone need not be paid.
With ε = 2^(3-w), even the uniform estimate on |Z| ≤ 4 fits 2^(12-w). -/
theorem host_slope {Z D result : ℂ} {r : ℝ}
    (small : ε ≤ 1/16) (pos : 0 ≤ ε) (hz : ‖Z‖ ≤ z) (hd : ‖D‖ ≤ d)
    (realAxis : HostAxis ε Z.re (-Z.im) D.re D.im r)
    (imagAxis : HostAxis ε Z.re Z.im D.im D.re result.im)
    (addOne : |result.re-(r+1)| ≤ ε*(|r|+1)) :
    ‖result - (2*Z*D+1)‖ ≤ 128*ε*(1+z*d) := by
  have x := (Complex.abs_re_le_norm Z).trans hz
  have y := (Complex.abs_im_le_norm Z).trans hz
  have a := (Complex.abs_re_le_norm D).trans hd
  have b := (Complex.abs_im_le_norm D).trans hd
  obtain ⟨er,mr⟩ := realAxis.price small pos x (by rwa [abs_neg]) a b
  have ei := (imagAxis.price small pos x y b a).1
  have realPrice := (abs_sub_le result.re (r+1) (2*Z.re*D.re+2*(-Z.im)*D.im+1)).trans
    (add_le_add addOne (by simpa only [add_sub_add_right_eq_sub] using er))
  refine (Complex.norm_le_abs_re_add_abs_im _).trans ?_
  have rr : (result - (2*Z*D+1)).re = result.re - (2*Z.re*D.re+2*(-Z.im)*D.im+1) := by
    simp [Complex.mul_re, Complex.mul_im]
    ring
  have ii : (result - (2*Z*D+1)).im = result.im - (2*Z.re*D.im+2*Z.im*D.re) := by
    simp [Complex.mul_re, Complex.mul_im]
  rw [rr,ii]
  have nonneg := mul_nonneg ((norm_nonneg _).trans hz) ((norm_nonneg _).trans hd)
  nlinarith only [realPrice,ei,pos,mul_le_mul_of_nonneg_left mr pos,mul_nonneg pos nonneg]

/-- The exponent test in HostSlopeNoise. Half of the scaled allowance
pays for the +1. The other half pays for the product. A zero coordinate
may use any certified upper exponent. -/
theorem host_scale {i j : ℤ} (ez : i < -2) (ed : 1 < j)
    (hz : z ≤ (2:ℝ)^(i+1)) (hd : (2:ℝ)^j ≤ d) :
    let f := (2:ℝ)^max (i+2) (1-j)
    1+z*d ≤ f*(1+d) ∧ f ≤ 1/2 := by
  have u := mono (le_max_left (i+2) (1-j))
  rw [show i+2 = (i+1)+1 by omega,twice_pow,show i+1+1 = i+2 by omega] at u
  have v := mul_le_mul (mono (le_max_right (i+2) (1-j))) hd (by positivity) (by positivity)
  rw [← zpow_add₀ (by norm_num),sub_add_cancel,zpow_one] at v
  have dp : 0 ≤ d := (by positivity : 0 ≤ (2:ℝ)^j).trans hd
  have fp : 0 ≤ (2:ℝ)^max (i+2) (1-j) := by positivity
  refine ⟨?_,?_⟩
  · nlinarith only [v,fp,mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left hz
      (by norm_num : (0:ℝ) ≤ 2)).trans u) dp]
  · exact (mono (show max (i+2) (1-j) ≤ -1 by omega)).trans (by norm_num)

/-- One native derivative operation on a safeguarded CPU step. Both
execution orders consume the same four products. The contraction alters
only the local charge, leaving the propagated history unchanged. -/
theorem slope_bill {err f : ℝ} (pos : 0 ≤ ε)
    (scale : 1+z*d ≤ 4*(f*(1+d))) (paid : err ≤ 128*ε*(1+z*d)) :
    err ≤ (512*ε*f)*(1+d) := by
  nlinarith only [paid,mul_le_mul_of_nonneg_left scale pos]

/-- Link the primitive model and both branches to the exact local term
used by PropagateJetFinite, with n = 512 ε = 2^(12-w). -/
theorem host_charge {Z D result : ℂ} {r f : ℝ} (small : ε ≤ 1/16) (pos : 0 ≤ ε)
    (hz : ‖Z‖ ≤ z) (hd : ‖D‖ ≤ d) (disk : z ≤ 4)
    (realAxis : HostAxis ε Z.re (-Z.im) D.re D.im r)
    (imagAxis : HostAxis ε Z.re Z.im D.im D.re result.im)
    (addOne : |result.re-(r+1)| ≤ ε*(|r|+1))
    (branch : f = 1 ∨ ∃ i j : ℤ, i < -2 ∧ 1 < j ∧ z ≤ (2:ℝ)^(i+1) ∧
      (2:ℝ)^j ≤ d ∧ f = (2:ℝ)^max (i+2) (1-j)) :
    ‖result - (2*Z*D+1)‖ ≤ (512*ε*f)*(1+d) ∧ f ≤ 1 := by
  have dp := (norm_nonneg _).trans hd
  have zp := (norm_nonneg _).trans hz
  have charge := host_slope small pos hz hd realAxis imagAxis addOne
  rcases branch with h | ⟨i,j,ez,ed,zi,dj,rfl⟩
  · subst f
    exact ⟨slope_bill pos (by nlinarith [mul_le_mul_of_nonneg_right disk dp]) charge,le_rfl⟩
  · obtain ⟨prod,cap⟩ := host_scale ez ed zi dj
    exact ⟨slope_bill pos (by nlinarith [mul_nonneg zp dp]) charge,cap.trans (by norm_num)⟩

/-- Inclusion of a single signed product. The sign of the imaginary
cross product in the real axis is applied after the native multiply. -/
theorem HostProduct.neg (h : HostProduct ε x₀ u p) : HostProduct ε (-x₀) u (-p) := by
  obtain ⟨a,b,ha,hb,hp⟩ := h
  refine ⟨-a,-b,?_,?_,?_⟩
  · simpa only [neg_sub_neg, abs_sub_comm a, abs_neg] using ha
  · rw [mul_neg,neg_sub_neg,abs_neg,abs_sub_comm]
    exact hb
  · rw [neg_mul,neg_sub_neg,abs_neg,abs_sub_comm]
    exact hp

variable {w : MPIR.Precision} {lhs rhs tmp : MPIR.Limbs}

private theorem copy_bill (h : MPIR.Set w lhs rhs) :
    |rhs.value-lhs.value| ≤ (8*w.errorUnit)*|lhs.value| :=
  (MPIR.set_error h).trans (mul_le_mul_of_nonneg_right
    (by linarith only [w.errorUnit_pos]) (abs_nonneg _))

private theorem add_bill (h : MPIR.Add w lhs rhs tmp) :
    |tmp.value-(lhs.value+rhs.value)| ≤ (8*w.errorUnit)*(|lhs.value|+|rhs.value|) :=
  (add_error_sum h).trans (mul_le_mul_of_nonneg_right
    (by linarith only [w.errorUnit_pos]) (by positivity))

theorem of_product {x a b m y : MPIR.Limbs}
    (copy : MPIR.Set w x a) (double : MPIR.MulUiTwo w a b) (mul : MPIR.Mul w y b m) :
    HostProduct (8*w.errorUnit) x.value y.value m.value := by
  refine ⟨a.value,b.value,copy_bill copy,?_,?_⟩
  · rw [abs_mul,abs_of_pos (by norm_num : (0:ℝ) < 2)]
    exact (MPIR.mulUiTwo_bounds double).2.trans (mul_le_mul_of_nonneg_right
      (by linarith only [w.errorUnit_pos]) (by positivity))
  · rw [mul_comm b.value]
    exact (MPIR.mul_bounds mul).2.trans (mul_le_mul_of_nonneg_right
      (by linarith only [w.errorUnit_pos]) (abs_nonneg _))

/-- The host uses the same two rounded doubles for all four products.
The correction +1 must satisfy the aligned sum contract at this width.
The receipt describes the values before overwriting the live slope. -/
structure SlopeRow (w : MPIR.Precision) where
  x : MPIR.Limbs
  y : MPIR.Limbs
  u : MPIR.Limbs
  v : MPIR.Limbs
  ax : MPIR.Limbs
  ay : MPIR.Limbs
  bx : MPIR.Limbs
  by2 : MPIR.Limbs
  xu : MPIR.Limbs
  yv : MPIR.Limbs
  xv : MPIR.Limbs
  yu : MPIR.Limbs
  realSum : MPIR.Limbs
  imagSum : MPIR.Limbs
  realCopy : MPIR.Limbs
  one : MPIR.Limbs
  realOut : MPIR.Limbs
  imagOut : MPIR.Limbs
  copyX : MPIR.Set w x ax
  copyY : MPIR.Set w y ay
  twiceX : MPIR.MulUiTwo w ax bx
  twiceY : MPIR.MulUiTwo w ay by2
  mulXU : MPIR.Mul w u bx xu
  mulYV : MPIR.Mul w v by2 yv
  mulXV : MPIR.Mul w v bx xv
  mulYU : MPIR.Mul w u by2 yu
  realDiff : MPIR.Sub w xu yv realSum
  imagAdd : MPIR.Add w xv yu imagSum
  copyReal : MPIR.Set w realSum realCopy
  copyImag : MPIR.Set w imagSum imagOut
  unit : one.value = 1
  finish : MPIR.Add w realCopy one realOut

def SlopeRow.coordinate (r : SlopeRow w) : ℂ := ⟨r.x.value,r.y.value⟩
def SlopeRow.slope (r : SlopeRow w) : ℂ := ⟨r.u.value,r.v.value⟩
def SlopeRow.out (r : SlopeRow w) : ℂ := ⟨r.realOut.value,r.imagOut.value⟩

/-- From 64-bit MPIR limb operations to the outward local slope charge.
Input magnitudes are allowed to be upper bounds (including at upload). -/
theorem SlopeRow.charged (r : SlopeRow w) {f : ℝ}
    (hz : ‖r.coordinate‖ ≤ z) (hd : ‖r.slope‖ ≤ d) (disk : z ≤ 4)
    (branch : f = 1 ∨ ∃ i j : ℤ, i < -2 ∧ 1 < j ∧ z ≤ (2:ℝ)^(i+1) ∧
      (2:ℝ)^j ≤ d ∧ f = (2:ℝ)^max (i+2) (1-j)) :
    ‖r.out - (2*r.coordinate*r.slope+1)‖ ≤ ((2:ℝ)^((12:ℤ)-w.bits)*f)*(1+d) ∧ f ≤ 1 := by
  have unit : w.errorUnit ≤ (2:ℝ)^(-7:ℤ) := by
    rw [w.errorUnit_eq]
    have := w.min_limbs
    unfold MPIR.Precision.bits
    exact mono (by omega)
  have small : 8*w.errorUnit ≤ 1/16 := by
    norm_num at unit
    linarith
  have price : (2:ℝ)^((12:ℤ)-w.bits) = 512*(8*w.errorUnit) := by
    rw [sub_eq_add_neg,zpow_add₀ (by norm_num),w.errorUnit_eq]
    norm_num
    ring
  rw [price]
  refine host_charge (r := r.realCopy.value) small
    (mul_nonneg (by norm_num) w.errorUnit_pos.le) hz hd disk ?_ ?_ ?_ branch
  · refine ⟨r.xu.value,-r.yv.value,r.realSum.value,
      of_product r.copyX r.twiceX r.mulXU,(of_product r.copyY r.twiceY r.mulYV).neg,
      ?_,copy_bill r.copyReal⟩
    simpa only [MPIR.Limbs.value_neg] using add_bill (show MPIR.Add w r.xu r.yv.neg r.realSum
      from r.realDiff)
  · exact ⟨r.xv.value,r.yu.value,r.imagSum.value,of_product r.copyX r.twiceX r.mulXV,
      of_product r.copyY r.twiceY r.mulYU,add_bill r.imagAdd,copy_bill r.copyImag⟩
  · simpa only [r.unit,abs_one,SlopeRow.out] using add_bill r.finish

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalRounds
