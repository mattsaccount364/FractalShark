module

public import FractalSharkProofs.ReferenceOrbit.LAv3ATBias
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Separate six sources of coefficient error. Projection changes the
samples, Step and Composite accumulate local arithmetic errors, CreateAT
forms physical products and a reciprocal, and CopyLAReference rounds
those already stored mantissas. No iteration or escape predicate enters
these results. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.ATLedger
noncomputable section

-- x is A or B, d is 0 or 1. Rounding between the multiply and the
-- addition is distinguished from rounding after the addition.
theorem local_step (z w x y d product out : ℂ) :
    out - (2*z*x+d) = 2*(w-z)*x + 2*w*(y-x) +
      (product-2*w*y) + (out-(product+d)) := by ring

-- Both branches are separately perturbed at a join. The right offset
-- is 0 for A and B_right for B. There is no extra +1 on the bridge.
theorem local_join (z w l L r R d D bridge product out : ℂ) :
    out - (2*z*l*r + d) =
      2*(w-z)*l*r + 2*w*(L-l)*r + 2*w*L*(R-r) + (D-d) +
      (bridge-2*w*L)*R + (product-bridge*R) + (out-(product+D)) := by ring

-- One exact delayed sum for the parameter derivative B. Writing
-- B/A as a sum of inverse prefix products explains why a change
-- in scale may affect both factors of Q=A*B.
theorem ratio (a b z : ℂ) (hz : z ≠ 0) :
    (2*z*b+1)/(2*z*a) = b/a + 1/(2*z*a) := by
  rw [add_div,mul_div_mul_left _ _ (mul_ne_zero (by norm_num) hz)]

-- Sum over the nonzero prefixes. A nonzero final product implies
-- each prefix is nonzero, even when a single factor is very small.
def corrections (a : ℂ) : List ℂ → ℂ
  | [] => 0
  | z::zs => 1/(2*z*a) + corrections (2*z*a) zs

theorem normalized_B (r : GPU.Research.FrontierBridge.Row) (zs : List ℂ)
    (nz : (zs.foldl Jet.push r).a ≠ 0) :
    (zs.foldl Jet.push r).b / (zs.foldl Jet.push r).a = r.b/r.a + corrections r.a zs := by
  induction zs generalizing r with
  | nil => simp [corrections]
  | cons z zs ih =>
    rw [List.foldl_cons] at nz ⊢
    have hz : z ≠ 0 := by
      intro eq
      rw [ATBias.forward] at nz
      simp [Jet.push,eq] at nz
    rw [ih _ nz,corrections]
    simp only [Jet.push,ratio _ _ _ hz,add_assoc]

-- For Q = A*B a common scale error occurs twice. The cross product
-- a*B-A*b tests the remaining change in B/A without dividing by A.
theorem two_factors (a b A B q : ℂ) :
    q*a^2 - a*b*A^2 = a^2*(q-A*B) + a*A*(a*B-A*b) := by ring

-- P = A*C and Q = A*B. Decompose a stored complex product without
-- dividing by a tiny component. The mixed term is included once.
theorem factor (a b A B product stored : ℂ) :
    stored-a*b = (A-a)*b + A*(B-b) + (product-A*B) + (stored-product) := by ring

theorem undo (a b product h : ℂ) :
    product*h - b = (product-a*b)*h + b*(a*h-1) := by ring

theorem reciprocal (a A h : ℂ) (nz : a ≠ 0) :
    a*(h-a⁻¹) = (A*h-1)+(a-A)*h := by
  rw [mul_sub,mul_inv_cancel₀ nz]; ring

-- For P and Q use the maximum norm of the components, exactly as
-- in StudyPublication. On the 96-bit control the true x is in a
-- box of radius r around c. Account for uncertainty in both the
-- numerator and the denominator of every reported bit interval.
def mag (z : ℂ) : ℝ := max |z.re| |z.im|

theorem triangle (a b : ℂ) : mag (a+b) ≤ mag a + mag b := by
  unfold mag
  simp only [Complex.add_re,Complex.add_im]
  exact max_le ((abs_add_le ..).trans (add_le_add (le_max_left ..) (le_max_left ..)))
    ((abs_add_le ..).trans (add_le_add (le_max_right ..) (le_max_right ..)))

theorem reverse (a b : ℂ) : mag (a-b) = mag (b-a) := by
  simp only [mag,Complex.sub_re,Complex.sub_im,abs_sub_comm a.re b.re,abs_sub_comm a.im b.im]

theorem stable {x c : ℂ} {r : ℝ} (h : mag (x-c) ≤ r) :
    mag c-r ≤ mag x ∧ mag x ≤ mag c+r := by
  have lo := triangle x (c-x)
  have hi := triangle c (x-c)
  rw [add_sub_cancel,reverse c x] at lo
  rw [add_sub_cancel] at hi
  constructor <;> linarith

theorem bits {x c : ℂ} {r : ℝ} (y : ℂ) (k : ℕ) (h : mag (x-c) ≤ r)
    (low : 2^k*(mag (c-y)+r) ≤ mag c-r)
    (high : mag c+r < 2^(k+1)*(mag (c-y)-r)) :
    2^k*mag (x-y) ≤ mag x ∧ mag x < 2^(k+1)*mag (x-y) := by
  obtain ⟨lc,uc⟩ := stable h
  obtain ⟨ld,ud⟩ := stable (x := x-y) (c := c-y) (r := r) (by simpa using h)
  exact ⟨(mul_le_mul_of_nonneg_left ud (by positivity)).trans (low.trans lc),
    (uc.trans_lt high).trans_le (mul_le_mul_of_nonneg_left ld (by positivity))⟩

-- Convert the pointwise sample bound into a disk update used
-- to test all component projections against perturbed input orbits.
theorem disk_step {x z c y next : ℂ} {r d a : ℝ}
    (h : ‖z-x‖ ≤ r) (u : ‖z‖ ≤ a)
    (localError : ‖(z^2+c)-y‖ + ‖(x^2+c)-next‖ ≤ d) :
    ‖y-next‖ ≤ (2*a+r)*r+d := by
  have rn := (norm_nonneg _).trans h
  have ax : ‖x‖ ≤ a+r := by
    have e := norm_sub_norm_le x z
    rw [norm_sub_rev] at e
    linarith
  have prod : ‖z^2-x^2‖ ≤ (2*a+r)*r := by
    rw [sq_sub_sq,norm_mul]
    exact mul_le_mul ((norm_add_le ..).trans (by linarith)) h (norm_nonneg _) (by
      linarith [norm_nonneg z])
  have step := norm_add_le (z^2-x^2) ((y-(z^2+c))+((x^2+c)-next))
  rw [show z^2-x^2+(y-(z^2+c)+((x^2+c)-next)) = y-next by ring] at step
  apply step.trans
  apply add_le_add prod
  apply (norm_add_le ..).trans
  rwa [norm_sub_rev y]

end

-- Isolated work for a previously selected block. Widening only this
-- block uses two products per interior point when rebuilt serially.
-- A second pass requires that the source precision is still available.
theorem serial_price (t : Rebuild.Tree) (wide normal sample extra : ℕ) :
    Rebuild.work false t * normal ≥
      2*(Rebuild.serial t).length*wide + (Rebuild.serial t).length*sample + extra ↔
    (2*(Rebuild.serial t).length+2*Rebuild.joins t)*normal ≥
      (Rebuild.serial t).length*(2*wide+sample)+extra := by
  rw [(Rebuild.count t).1]
  ring_nf

-- If the ordinary table must remain, the reconstruction is an
-- additional pass. Amortization requires an explicit saving elsewhere.
theorem extra_pass (n candidates uses saved mul read setup : ℕ) (pos : 0 < saved) :
    candidates*(2*n*mul + (n+1)*read + setup) < uses*saved ↔
    candidates*(2*n*mul + (n+1)*read + setup)/saved < uses :=
  (Nat.div_lt_iff_lt_mul pos).symm

-- A sticky inspection is conditional. Do not charge it to every
-- coordinate or assume a constant hit frequency on other views.
theorem sticky_price (components inspected base scan full : ℕ) :
    components*base+inspected*scan < components*(base+full) ↔
    inspected*scan < components*full := by rw [mul_add,Nat.add_lt_add_iff_left]


/-! Bounds for a reconstruction from the published samples. Both the
sequential walk and the grouped tree use a bridge multiplication. The
input disks and local arithmetic residuals are independent obligations. -/
namespace Prefix
noncomputable section

/-- Product error using the *observed* centers. The mixed term occurs
exactly once, including when both disks have nonzero radii. -/
def productRadius (x y : ℂ) (a b : ℝ) := (‖x‖ + a)*b + ‖y‖*a

theorem product {x y X Y : ℂ} {a b : ℝ}
    (left : ‖x-X‖ ≤ a) (right : ‖y-Y‖ ≤ b) :
    ‖x*y-X*Y‖ ≤ productRadius x y a b := by
  have bound : ‖X‖ ≤ ‖x‖ + a := by
    have h := norm_sub_norm_le X x
    rw [norm_sub_rev] at h
    linarith
  rw [show x*y-X*Y = X*(y-Y)+y*(x-X) by ring]
  apply (norm_add_le _ _).trans
  rw [norm_mul, norm_mul]
  exact add_le_add (mul_le_mul bound right (norm_nonneg _) ((norm_nonneg _).trans bound))
    (mul_le_mul_of_nonneg_left left (norm_nonneg _))

/-- The bridge is also an entire serial step, with offset zero for A
and one for B. A local residual includes both rounding operations. -/
def bridgeRadius (z x : ℂ) (ez ex localCost : ℝ) :=
  localCost + productRadius (2*z) x (2*ez) ex

theorem bridge {z x Z X next d : ℂ} {ez ex rounding : ℝ}
    (sample : ‖z-Z‖ ≤ ez) (left : ‖x-X‖ ≤ ex)
    (op : ‖next-(2*z*x+d)‖ ≤ rounding) :
    ‖next-(2*Z*X+d)‖ ≤ bridgeRadius z x ez ex rounding := by
  have h : ‖2*z-2*Z‖ ≤ 2*ez := by
    rw [← mul_sub, norm_mul, Complex.norm_ofNat]
    exact mul_le_mul_of_nonneg_left sample (by norm_num)
  rw [show next-(2*Z*X+d) = next-(2*z*x+d) + (2*z*x-2*Z*X) by ring]
  exact (norm_add_le ..).trans (add_le_add op (product h left))

/-- Composite multiplies the rounded bridge by the right A, then adds
the right B for a parameter column. The bridge itself never adds one. -/
theorem composite {z Z x X r R d D mid out : ℂ} {ez ex er ed first last : ℝ}
    (sample : ‖z-Z‖ ≤ ez) (left : ‖x-X‖ ≤ ex)
    (right : ‖r-R‖ ≤ er) (offset : ‖d-D‖ ≤ ed)
    (op : ‖mid-(2*z*x+0)‖ ≤ first) (final : ‖out-(mid*r+d)‖ ≤ last) :
    ‖out-(2*Z*X*R+D)‖ ≤ last + productRadius mid r (bridgeRadius z x ez ex first) er + ed := by
  have h := bridge sample left op
  rw [add_zero] at h
  rw [show out-(2*Z*X*R+D) = out-(mid*r+d)+(mid*r-2*Z*X*R)+(d-D) by ring]
  exact (norm_add_le ..).trans
    (add_le_add ((norm_add_le ..).trans (add_le_add final (product h right))) offset)

def exact (sample : ℕ → ℂ) (d : ℂ) : ℕ → ℂ
  | 0 => 1
  | k+1 => 2*sample (k+1)*exact sample d k+d

def budget (sample observed : ℕ → ℂ) (radius rounding : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | k+1 => bridgeRadius (sample (k+1)) (observed k) (radius (k+1))
    (budget sample observed radius rounding k) (rounding k)

/-- n updates consume samples 1 through n. Sample n+1 is reserved for
RefC. The statement applies twice with d=0,1 to each selected prefix. -/
theorem all_steps (sample trueSample observed : ℕ → ℂ) (radius rounding : ℕ → ℝ)
    (d : ℂ) (n : ℕ) (start : observed 0 = 1)
    (points : ∀ k, k < n → ‖sample (k+1) - trueSample (k+1)‖ ≤ radius (k+1))
    (ops : ∀ k, k < n → ‖observed (k+1)-(2*sample (k+1)*observed k+d)‖ ≤ rounding k) :
    ‖observed n - exact trueSample d n‖ ≤ budget sample observed radius rounding n := by
  induction n with
  | zero => simp [start,exact,budget]
  | succ k ih =>
    rw [exact,budget]
    exact bridge (points k k.lt_succ_self)
      (ih (fun i lt => points i (by omega)) (fun i lt => ops i (by omega)))
      (ops k k.lt_succ_self)

/-- A quotient of integers is only a candidate for the reciprocal.
The residual test used by the independent disk replay encloses it. -/
theorem inverse {a r : ℂ} {e : ℝ} (residual : ‖a*r-1‖ ≤ e) (small : e ≤ 1/2) :
    a ≠ 0 ∧ ‖a⁻¹-r‖ ≤ 2*e*‖r‖ := by
  have h := norm_sub_norm_le (1:ℂ) (a*r)
  rw [norm_one, norm_sub_rev] at h
  have positive : 1/2 ≤ ‖a*r‖ := by linarith
  have nz : a ≠ 0 := by
    intro ha
    simp [ha] at positive
    linarith
  refine ⟨nz, ?_⟩
  have bound := mul_le_mul_of_nonneg_left positive (norm_nonneg (a⁻¹-r))
  rw [← norm_mul, show (a⁻¹-r)*(a*r) = (1-a*r)*r by
    rw [sub_mul,← mul_assoc,inv_mul_cancel₀ nz]; ring,
    norm_mul,norm_sub_rev (1:ℂ)] at bound
  linarith only [bound,mul_le_mul_of_nonneg_right residual (norm_nonneg r)]

/-- The final stage may tighten an escape or parameter threshold.
It may never broaden either acceptance region. -/
theorem conservative {x y oldX oldY trialX trialY : ℝ}
    (parameter : x ≤ min oldX trialX) (escape : y < min oldY trialY) :
    x ≤ oldX ∧ y < oldY ∧ x ≤ trialX ∧ y < trialY :=
  ⟨(le_min_iff.mp parameter).1,(lt_min_iff.mp escape).1,
   (le_min_iff.mp parameter).2,(lt_min_iff.mp escape).2⟩

/-- Error accounting for a two-word times one-word product. The first
rounding of h*y cancels against the fused residual. Any non-exact FMA,
rounding of l*y, their addition and normalization remain explicit. -/
theorem compensated (h l y p f v u top tail : ℝ) :
    (top+tail)-(h+l)*y =
      (f-(h*y-p)) + (v-l*y) + (u-(f+v)) + ((top+tail)-(p+u)) := by ring

end

/-- Both complex columns use four real products per interior sample.
The extra +1 in B is charged separately. There are no per-pixel terms. -/
def cost (length read mul add inject normalize finish : ℕ) :=
  (length-1)*(read + 8*mul + 4*add + inject + 2*normalize) + finish

theorem counted (n read mul add inject normalize finish : ℕ) :
    cost (n+1) read mul add inject normalize finish =
      n*read + 8*n*mul + 4*n*add + n*inject + 2*n*normalize + finish := by
  simp only [cost,Nat.add_sub_cancel]
  ring

/-- The experiment must do less work elsewhere to break even on time.
Numerical benefit may be assessed independently from this condition. -/
theorem amortized (work uses savings base : ℕ) (pos : 0 < savings) :
    base + work < base + uses*savings ↔ work/savings < uses := by
  rw [Nat.add_lt_add_iff_left,Nat.div_lt_iff_lt_mul pos]

end Prefix

end FractalSharkProofs.ReferenceOrbit.LAv3.ATLedger
