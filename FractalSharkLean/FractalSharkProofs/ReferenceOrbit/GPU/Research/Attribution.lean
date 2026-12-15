module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dynamics
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Attribution
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap

/-! Two finite executions can differ even if each operation is correct.  Keep
    the local residuals signed until the final comparison. The parameter is
    the actual decoded argument, which can differ between the two paths. -/

def defect (c z next : ℂ) := next - (z^2+c)
def first (z d next : ℂ) := next - (2*z*d+1)
def second (z d h next : ℂ) := next - 2*(d^2+z*h)

theorem signed (g m a b c k : ℂ) :
    a-b = (g+m)*(g-m) + (c-k) + (defect c g a - defect k m b) := by
  unfold defect
  ring

theorem derivative (g m d l a b : ℂ) :
    a-b = 2*(g*(d-l)+(g-m)*l) + (first g d a - first m l b) := by
  unfold first
  ring

theorem curvature (g m d l h t a b : ℂ) :
    a-b = 2*((d+l)*(d-l)+g*(h-t)+(g-m)*t) + (second g d h a - second m l t b) := by
  unfold second
  ring

/-- Exact allocation of the discrepancy to parameter conversion, arithmetic
    in the GPU and arithmetic in MPIR. Stored signs are important here. -/
structure Contributions where
  input : ℂ
  device : ℂ
  host : ℂ

def parts (g m : ℕ → ℂ) (c k : ℂ) : ℕ → Contributions
  | 0 => ⟨g 0 - m 0,0,0⟩
  | i+1 =>
    let p := parts g m c k i
    let a := g i + m i
    ⟨a*p.input + (c-k), a*p.device + defect c (g i) (g (i+1)),
      a*p.host + defect k (m i) (m (i+1))⟩

theorem account (g m : ℕ → ℂ) (c k : ℂ) (n : ℕ) :
    let p := parts g m c k n
    g n - m n = p.input + p.device - p.host := by
  induction n with
  | zero => simp [parts]
  | succ i ih =>
    dsimp only at ih
    rw [signed (g i) (m i) _ _ c k, ih]
    simp only [parts]
    ring

/-- When the residual is near zero the same absolute discrepancy can
    violate any componentwise relative tolerance. -/
theorem relative_cliff {a b ε : ℝ} (hb : b ≠ 0) (small : ε*|b| < |a-b|) :
    ε < |(a-b)/b| := by
  rw [abs_div]
  exact (lt_div_iff₀ (abs_pos.mpr hb)).mpr small

/-- A concrete failure of the old 98-bit allowance with nearly identical
    endpoints. Small absolute error is sufficient only for an absolute goal. -/
theorem allowance (p : ℕ) (hp : 151 ≤ p) :
    (1:ℚ)/2^p / (1/2^151) > 1/2^(p-98) := by
  have eq : (2:ℚ)^p = 2^(p-151)*2^151 := by rw [← pow_add, Nat.sub_add_cancel hp]
  rw [eq, show (1:ℚ)/(2^(p-151)*2^151)/(1/2^151) = 1/2^(p-151) by field_simp]
  rw [gt_iff_lt,div_lt_div_iff₀ (by positivity) (by positivity),one_mul,one_mul]
  exact pow_lt_pow_right₀ (by norm_num) (by omega)

/- A high-precision dyadic witness independent of the two producers. Use
   a short grid ONLY for the upward-rounded magnitude in the Lipschitz
   factor. Position and radius use the full witness grid. -/
structure Ball where
  z : Parameter
  e : ℚ

def origin : Ball := ⟨⟨0,0⟩,0⟩
def rough : DirectPrecision.ReturnMap.Grid := ⟨32⟩
def advance (g : DirectPrecision.ReturnMap.Grid) (c : Parameter) (b : Ball) : Ball :=
  ⟨g.quantize (add (mul b.z b.z) c),g.up ((2*rough.normUp b.z+b.e)*b.e+g.slack)⟩

def Valid (x : ℂ) (b : Ball) := ‖x-b.z.value‖ ≤ (b.e : ℝ)

theorem advance_valid (g : DirectPrecision.ReturnMap.Grid) (c : Parameter) {x : ℂ} {b : Ball} (h : Valid x b) :
    Valid (x^2+c.value) (advance g c b) := by
  have rnd := g.quantize_error (add (mul b.z b.z) c)
  rw [value_add,value_mul] at rnd
  have mag := rough.normUp_bound b.z
  unfold Valid at *
  have sec : ‖x+b.z.value‖ ≤ 2*(rough.normUp b.z : ℝ) + (b.e : ℝ) := by
    have u := norm_add_le (x-b.z.value) b.z.value
    rw [sub_add_cancel] at u
    linarith [norm_add_le x b.z.value]
  unfold advance
  dsimp only
  have up := g.le_up ((2*rough.normUp b.z+b.e)*b.e+g.slack)
  refine le_trans ?_ (Rat.cast_le.mpr up)
  push_cast
  rw [show x^2+c.value-(g.quantize (add (mul b.z b.z) c)).value = (x+b.z.value)*(x-b.z.value) +
        (b.z.value*b.z.value+c.value-(g.quantize (add (mul b.z b.z) c)).value) by ring]
  apply (norm_add_le ..).trans
  rw [norm_mul]
  exact add_le_add (mul_le_mul sec h (norm_nonneg _) ((norm_nonneg _).trans sec)) rnd

theorem independent (g : DirectPrecision.ReturnMap.Grid) (c : Parameter) (n : ℕ) :
    Valid (orbit c.value n) ((advance g c)^[n] origin) := by
  induction n with
  | zero => simp [Valid, orbit, origin, Parameter.value, Complex.ext_iff]
  | succ n ih =>
    rw [Function.iterate_succ_apply',orbit]
    exact advance_valid g c ih

/-- Compare squared distances with a shared ball, without rounding their
    square roots. Cross terms cancel in the difference of squared norms. -/
def upper (x : Parameter) := |x.x|+|x.y|

theorem upper_bound (x : Parameter) : ‖x.value‖ ≤ (upper x : ℝ) := by
  simpa [upper,Parameter.value] using Complex.norm_le_abs_re_add_abs_im x.value

def closer (a b : Parameter) (w : Ball) : Bool :=
  decide (normSq (sub a w.z) + 2*w.e*upper (sub b a) < normSq (sub b w.z))

theorem closer_sound {a b : Parameter} {x : ℂ} {w : Ball} (v : Valid x w)
    (pass : closer a b w = true) : ‖a.value-x‖ < ‖b.value-x‖ := by
  have h := of_decide_eq_true pass
  have h' : (normSq (sub a w.z) : ℝ) + 2*(w.e:ℝ)*(upper (sub b a) : ℝ) <
      (normSq (sub b w.z) : ℝ) := by exact_mod_cast h
  rw [normSq_eq,normSq_eq,value_sub,value_sub] at h'
  have t := upper_bound (sub b a)
  rw [value_sub] at t
  have cross := (Complex.re_le_norm ((x-w.z.value)*star (b.value-a.value))).trans
    (by rw [norm_mul,norm_star]; exact mul_le_mul v t (norm_nonneg _) ((norm_nonneg _).trans v) :
      ‖(x-w.z.value)*star (b.value-a.value)‖ ≤ (w.e:ℝ)*(upper (sub b a) : ℝ))
  by_contra! hn
  have bad := pow_le_pow_left₀ (norm_nonneg _) hn 2
  simp only [← Complex.normSq_eq_norm_sq,Complex.normSq_apply,Complex.sub_re,Complex.sub_im,
    Complex.mul_re,Complex.star_def,Complex.conj_re,Complex.conj_im] at h' cross bad
  linarith

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Attribution

