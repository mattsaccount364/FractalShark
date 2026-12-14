module
public import FractalSharkProofs.ReferenceOrbit.FullIteration
public import FractalSharkProofs.ReferenceOrbit.GPU.ViewPrecisionWitness
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Compare two complete fixed-precision AT executions. The comparator
may itself be inexact. Carry its certified error into the next phase. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.TransformDrift
open LAv2AT FullIteration
noncomputable section
variable {m t : Model} (a : Arithmetic m) (b : Arithmetic t)

/-- Stored reference, coefficients and offset enter through m.parameter.
The two construction roundoffs are additional charges. -/
theorem parameter :
    norm1 (a.parameter.sum.value-b.parameter.sum.value) ≤
      a.parameter.bound + norm1 (m.parameter-t.parameter) + b.parameter.bound := by
  refine (norm1_sub_triangle _ t.parameter _).trans (add_le_add ?_ ?_)
  · exact (norm1_sub_triangle _ m.parameter _).trans (add_le_add a.parameter.bound_le le_rfl)
  · rw [norm1_sub_reverse]; exact b.parameter.bound_le

def next (x y : ℂ) (e : ℝ) :=
  a.stepError x + b.stepError y + (2*norm1 x+e)*e +
    norm1 (a.parameter.sum.value-b.parameter.sum.value)

theorem advance {x y : ℂ} {e : ℝ} (h : norm1 (x-y) ≤ e) :
    norm1 (a.step x-b.step y) ≤ next a b x y e := by
  have h₁ := norm1_sub_triangle (a.step x) (x^2+a.parameter.sum.value) (b.step y)
  have h₂ := norm1_sub_triangle (x^2+a.parameter.sum.value)
    (y^2+b.parameter.sum.value) (b.step y)
  rw [add_sub_add_comm,norm1_sub_reverse (y^2+b.parameter.sum.value) (b.step y)] at h₂
  have h₃ := norm1_add_le (x^2-y^2) (a.parameter.sum.value-b.parameter.sum.value)
  have sq := (sq_error x y).trans (mul_le_mul (add_le_add le_rfl h) h
    (norm1_nonneg _) (add_nonneg (mul_nonneg (by norm_num) (norm1_nonneg _))
      ((norm1_nonneg _).trans h)))
  unfold next
  linarith only [h₁,h₂,h₃,sq,a.step_le x,b.step_le y]

def decodeFee (x y : ℂ) (e : ℝ) :=
  a.decodeError x + (norm1 x * norm1 (a.inverse-b.inverse) + e * norm1 b.inverse) +
    b.decodeError y

theorem decode {x y : ℂ} {e : ℝ} (h : norm1 (x-y) ≤ e) :
    norm1 (a.decode x-b.decode y) ≤ decodeFee a b x y e := by
  refine (norm1_sub_triangle _ (y*b.inverse) _).trans (add_le_add
    (rounded_product_error (a.decode_le x) h le_rfl) ?_)
  rw [norm1_sub_reverse]; exact b.decode_le y

variable (r s : ℝ)

/-- Bound the signed difference between two guard inputs. Strict stop
and inclusive continuation have different equality cases. -/
def slack (x y : ℂ) (e : ℝ) :=
  Escape.uncertainty x e |a.measure x-Complex.normSq x| +
    |b.measure y-Complex.normSq y| + |r-s|

theorem guard_gap {x y : ℂ} {e : ℝ} (h : norm1 (x-y) ≤ e) :
    |(a.measure x-r)-(b.measure y-s)| ≤ slack a b r s x y e := by
  have h₁ := abs_le.mp (Escape.comparison_error x y h
    (show |a.measure x-Complex.normSq x| ≤ _ from le_rfl))
  have h₂ := abs_le.mp (le_refl |b.measure y-Complex.normSq y|)
  have h₃ := abs_le.mp (le_refl |r-s|)
  unfold slack
  rw [abs_le]
  constructor <;> linarith only [h₁,h₂,h₃]

def stable : ℕ → ℂ → ℂ → ℝ → Prop
  | 0,_,_,_ => True
  | n+1,x,y,e =>
    slack a b r s x y e < a.measure x-r ∨
      (a.measure x-r + slack a b r s x y e ≤ 0 ∧
       stable n (a.step x) (b.step y) (next a b x y e))

def bound : ℕ → ℂ → ℂ → ℝ → ℝ
  | 0,x,y,e => decodeFee a b x y e
  | n+1,x,y,e => if r < a.measure x then decodeFee a b x y e
    else bound n (a.step x) (b.step y) (next a b x y e)

theorem paired (n : ℕ) {x y : ℂ} {e : ℝ} (h : norm1 (x-y) ≤ e)
    (margin : stable a b r s n x y e) :
    let u := LAv2AT.run a.step a.measure r n x
    let v := LAv2AT.run b.step b.measure s n y
    u.1 = v.1 ∧ norm1 (a.decode u.2-b.decode v.2) ≤ bound a b r n x y e := by
  induction n generalizing x y e with
  | zero => exact ⟨rfl,decode a b h⟩
  | succ n ih =>
    have hs := abs_le.mp (guard_gap a b r s h)
    simp only [LAv2AT.run,bound]
    rw [stable] at margin
    rcases margin with stop|⟨go,rest⟩
    · have l : r < a.measure x := by linarith only [hs,stop]
      have t' : s < b.measure y := by linarith only [hs,stop]
      rw [ite_eq_left l,ite_eq_left t',ite_eq_left l]
      exact ⟨rfl,decode a b h⟩
    · have l : ¬r < a.measure x := by linarith only [hs,go]
      have t' : ¬s < b.measure y := by linarith only [hs,go]
      simp only [ite_eq_right l,ite_eq_right t']
      have step := ih (advance a b h) rest
      exact ⟨congrArg Nat.succ step.1,step.2⟩

/-- Transfer an already certified initializer through an independent
fixed precision. Agreement of AT counts alone would not justify this. -/
def transfer (cap : ℕ) (ga gb : ℝ) (length : m.length = t.length)
    (onA : eligible true m.length m.offset ga) (onB : eligible true t.length t.offset gb)
    (valid : ATEscape.InitialMargins a true cap ga r)
    (margin : stable a b r s (cap/m.length) 0 0 0) : Seed m.target cap := by
  let u := plainSeed a true cap ga r valid
  let v := initializePixel b.step b.measure b.decode true t.length cap t.offset 0 gb s
  have same : u.value.iterations = v.iterations ∧
      norm1 (u.value.delta-v.delta) ≤ bound a b r (cap/m.length) 0 0 0 := by
    have res := paired a b r s (cap/m.length) (x := 0) (y := 0)
      (by rw [sub_self,norm1_zero]) margin
    simp only [u,plainSeed,v,initializePixel,ite_eq_left onA,ite_eq_left onB]
    rw [← length]
    exact ⟨congrArg (· * m.length) res.1,res.2⟩
  refine ⟨v,bound a b r (cap/m.length) 0 0 0 + u.error,
    initialize_iterations_le _ _ _ _ _ _ _ _ _ _,?_,?_⟩
  · rw [← same.1]
    exact (norm1_sub_triangle _ u.value.delta _).trans
      (add_le_add ((norm1_sub_reverse _ _).le.trans same.2) u.state)
  · rw [← same.1]; exact u.safe

end
namespace Captured
open GPU.ViewPrecisionWitness RenderTrace

/-- Isolate the stored parameter by turning off subsequent rounding.
These are the center samples of the earlier LA v2 GPU capture. -/
def narrow := view28Float 384 160 0 0 13826301845326266368 4604202693970362368
def wide := view28Double 384 160 3620894100405878784 0 13826301827439778300 4604202710892972706
def shifted := view28Float 414 158 3840824257349156864 3823360576726237184
  13826301827609526272 4604202711150231552

def returns (param : Point) : ℕ → Point
  | 0 => Point.zero
  | k+1 => ((returns param k).square).add param

theorem returns_eq (param : Point) (k : ℕ) :
    (returns param k).value = orbit param.value k := by
  induction k with
  | zero => exact Point.zero_value
  | succ k ih => rw [returns,Point.add_value,Point.square_value,ih,orbit]

def distance (x : AtSample) (n : ℕ) :=
  ((returns x.parameter n).sub (returns wide.parameter n)).normSq

theorem distance_eq (x : AtSample) (n : ℕ) : (distance x n : ℝ) =
    Complex.normSq (orbit x.parameter.value n - orbit wide.parameter.value n) := by
  rw [distance,Point.normSq_value,Point.sub_value,returns_eq,returns_eq]

/- A smaller transformed-parameter mismatch persists through four
returns. The dimensions are transformed orbit units, not pixel counts. -/
set_option maxRecDepth 20000 in
set_option maxHeartbeats 2000000 in
theorem view28_returns :
    ConfirmsAtShift narrow wide shifted ∧
    ∀ n : Fin 4, 79^2 * distance shifted (n.val+1) < distance narrow (n.val+1) ∧
      distance narrow (n.val+1) < 80^2 * distance shifted (n.val+1) := by
  exact ⟨view28_at_shift.2.1, by decide +kernel⟩

end Captured

end FractalSharkProofs.ReferenceOrbit.TransformDrift
