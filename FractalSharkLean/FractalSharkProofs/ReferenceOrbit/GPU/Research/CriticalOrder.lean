module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelReturn
public import FractalSharkProofs.ReferenceOrbit.LAv3Attribution
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Compare mathematical AT orders at the same return count. The period
is a block length, not a claim that the pixel is periodic. No truncated
model gets to certify the original pixel by agreement with another one. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.CriticalOrder
noncomputable section

-- The critical orbit starts at zero. u is the SQUARE of the physical
-- entering state, v is the complex displacement of the parameter.
structure Coeff where
  c : ℂ
  a : ℂ
  b : ℂ
  uu : ℂ
  uv : ℂ
  vv : ℂ

def first (c : ℂ) : Coeff := ⟨c,1,1,0,0,0⟩
def push (c : ℂ) (p : Coeff) : Coeff :=
  ⟨p.c^2+c,2*p.c*p.a,2*p.c*p.b+1,
    2*p.c*p.uu+p.a^2,2*p.c*p.uv+2*p.a*p.b,2*p.c*p.vv+p.b^2⟩

def linear (p : Coeff) (u v : ℂ) := p.a*u+p.b*v
def quadratic (p : Coeff) (u v : ℂ) := p.uu*u^2+p.uv*u*v+p.vv*v^2
def full (p : Coeff) (u v : ℂ) := p.c+linear p u v+quadratic p u v

theorem seed (c z v : ℂ) : full (first c) (z^2) v = z^2+(c+v) := by
  simp only [full,linear,quadratic,first]
  ring

-- All ordered low-degree products in ReturnMap::Build, including both
-- orders of the mixed term. The remaining terms begin at degree three.
theorem omitted (c u v : ℂ) (p : Coeff) :
    (full p u v)^2+(c+v)-full (push c p) u v =
      (2*linear p u v+quadratic p u v)*quadratic p u v := by
  simp only [full,linear,quadratic,push]
  ring

theorem bound {x : ℂ} {r : ℝ} (c u v : ℂ) (p : Coeff) (hx : ‖x-full p u v‖ ≤ r) :
    ‖x^2+(c+v)-full (push c p) u v‖ ≤
      (2*‖full p u v‖+r)*r +
      ‖2*linear p u v+quadratic p u v‖*‖quadratic p u v‖ := by
  apply PixelReturn.propagate hx le_rfl
  rw [omitted,norm_mul]

inductive Order | affine | state | both

def model (p : Coeff) (v : ℂ) (order : Order) (z : ℂ) :=
  let u := z^2
  match order with
  | .affine => p.c+p.b*v+p.a*u
  | .state => p.c+p.b*v+(p.a+p.uu*u)*u
  | .both => p.c+(p.b+p.vv*v)*v+(p.a+p.uv*v+p.uu*u)*u

theorem orders (p : Coeff) (v z : ℂ) :
    model p v .both z = full p (z^2) v ∧
    model p v .both z - model p v .affine z = quadratic p (z^2) v ∧
    model p v .both z - model p v .state z = p.uv*z^2*v+p.vv*v^2 := by
  simp only [model,full,linear,quadratic]
  constructor
  · ring
  · constructor <;> ring

-- ATInfo scales the state by ZCoeff. Its constant is RefC+CCoeff*v.
-- Hold the return count fixed, independently of either stopping test.
def normalized (p : Coeff) (v z : ℂ) := z^2+(p.c*p.a+p.a*p.b*v)

theorem scaled (p : Coeff) (v z : ℂ) (n : ℕ) :
    (normalized p v)^[n] (p.a*z) = p.a*((model p v .affine)^[n] z) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply',Function.iterate_succ_apply',ih]
    simp only [normalized,model]
    ring

theorem physical (p : Coeff) (v : ℂ) (n : ℕ) (nz : p.a ≠ 0) :
    (normalized p v)^[n] 0 / p.a = (model p v .affine)^[n] 0 := by
  have eq := scaled p v 0 n
  rw [mul_zero] at eq
  rw [eq,mul_div_cancel_left₀ _ nz]

-- Once the measured transform passed a certified escape the later parts
-- of the renderer cannot recover by advancing any nonnegative distance.
-- At equal handoff counts, isolate coefficient storage from the effect
-- of arithmetic in the transformed dynamics. Both curves use the same
-- parameter displacement. No hypothesis about actual CUDA residuals.
structure Fields where
  ref : ℂ
  coeff : ℂ
  inverse : ℂ

def Fields.constant (f : Fields) (v : ℂ) := f.ref + f.coeff*v

def Fields.gap (f g : Fields) (v : ℂ) :=
  ‖f.ref-g.ref‖ + ‖f.coeff-g.coeff‖*‖v‖

theorem field_error (f g : Fields) (v : ℂ) :
    ‖f.constant v - g.constant v‖ ≤ f.gap g v := by
  rw [Fields.constant,Fields.constant, Fields.gap,
    show f.ref+f.coeff*v-(g.ref+g.coeff*v) = (f.ref-g.ref)+(f.coeff-g.coeff)*v by ring]
  simpa only [norm_mul] using norm_add_le (f.ref-g.ref) ((f.coeff-g.coeff)*v)

def Fields.walk (f : Fields) (v : ℂ) : ℕ → ℂ
  | 0 => 0
  | n+1 => (f.walk v n)^2 + f.constant v

-- 'y' may use a different encoding with an extra rounding residual
-- at each return. For a second exact walk the residual is zero.
def error (gap : ℝ) (y : ℕ → ℂ) (extra : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 =>
    let r := error gap y extra n
    (2*‖y n‖+r)*r + (gap+extra n)

theorem returns (f g : Fields) (v : ℂ) (y : ℕ → ℂ) (extra : ℕ → ℝ) (start : y 0 = 0)
    (step : ∀ i, ‖(y i)^2+g.constant v-y (i+1)‖ ≤ extra i) (n : ℕ) :
    ‖f.walk v n-y n‖ ≤ error (f.gap g v) y extra n := by
  induction n with
  | zero => simp [Fields.walk,error,start]
  | succ n ih =>
    rw [Fields.walk,error]
    apply PixelReturn.propagate ih le_rfl
    rw [show (y n)^2+f.constant v-y (n+1) =
      f.constant v-g.constant v+((y n)^2+g.constant v-y (n+1)) by ring]
    exact (norm_add_le ..).trans (add_le_add (field_error f g v) (step n))

theorem output (f g : Fields) (v : ℂ) (y : ℕ → ℂ) (extra : ℕ → ℝ) (start : y 0 = 0)
    (step : ∀ i, ‖(y i)^2+g.constant v-y (i+1)‖ ≤ extra i) (n : ℕ) :
    ‖f.walk v n*f.inverse-y n*g.inverse‖ ≤
      error (f.gap g v) y extra n*‖f.inverse‖ + ‖y n‖*‖f.inverse-g.inverse‖ := by
  rw [show f.walk v n*f.inverse-y n*g.inverse =
    (f.walk v n-y n)*f.inverse+y n*(f.inverse-g.inverse) by ring]
  apply (norm_add_le ..).trans
  rw [norm_mul,norm_mul]
  exact add_le_add (mul_le_mul_of_nonneg_right (returns f g v y extra start step n) (norm_nonneg _)) le_rfl

-- Certify the inverse of the high-precision forward coefficient by
-- a residual, so the integer division used for the guess is untrusted.
theorem inverse {a r : ℂ} {e : ℝ} (residual : ‖a*r-1‖ ≤ e) (small : e ≤ 1/2) :
    a ≠ 0 ∧ ‖a⁻¹-r‖ ≤ 2*e*‖r‖ := by
  have lo : 1/2 ≤ ‖a‖*‖r‖ := by
    have h := norm_sub_norm_le (1:ℂ) (a*r)
    rw [norm_one,norm_sub_rev,norm_mul] at h
    linarith
  have nz : a ≠ 0 := by
    intro eq
    rw [eq,norm_zero,zero_mul] at lo
    norm_num at lo
  have h : ‖a‖*‖a⁻¹-r‖ ≤ e := by
    rw [← norm_mul,mul_sub,mul_inv_cancel₀ nz,norm_sub_rev]
    exact residual
  have he := (norm_nonneg _).trans residual
  refine ⟨nz,le_of_mul_le_mul_left ?_ (norm_pos_iff.mpr nz)⟩
  apply h.trans
  calc
    e = 2*e*(1/2) := by ring
    _ ≤ 2*e*(‖a‖*‖r‖) := mul_le_mul_of_nonneg_left lo (by positivity)
    _ = ‖a‖*(2*e*‖r‖) := by ring

-- Each real coefficient is rounded once. Require the entire enclosing
-- interval to lie strictly within the same nearest cell. The spacing
-- hypothesis excludes a smaller adjacent spacing at a binade boundary.
theorem cell {x y q t r u : ℝ} (covered : |y-x| ≤ r) (interior : |x-q|+r < u/2)
    (spacing : u ≤ |q-t|) : |y-q| < |y-t| := by
  have near := abs_sub_le y x q
  have far := abs_sub_le q y t
  rw [abs_sub_comm q y] at far
  linarith

theorem past {c : ℂ} {cap count : ℕ} {lane : LAv3.Attribution.Lane}
    (truth : PixelReturn.Decided c cap count) (valid : lane.valid cap)
    (late : count < lane.afterAT) :
    ¬ PixelReturn.Decided c cap lane.done ∧
      ∀ extra : ℕ, ¬ PixelReturn.Decided c cap (lane.afterLA+extra) := by
  have p := LAv3.Attribution.cannot_recover valid
    (Or.inr ((LAv3.Attribution.past_transform lane count).mpr late))
  exact ⟨fun h => p.2.2.2 (PixelReturn.agree h truth),
    fun n h => p.2.1 n (PixelReturn.agree h truth)⟩

end
end FractalSharkProofs.ReferenceOrbit.GPU.Research.CriticalOrder
