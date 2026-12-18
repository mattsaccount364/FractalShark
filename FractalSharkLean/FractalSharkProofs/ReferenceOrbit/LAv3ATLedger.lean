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

end FractalSharkProofs.ReferenceOrbit.LAv3.ATLedger
