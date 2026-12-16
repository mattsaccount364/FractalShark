module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.IntegerScan
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Qualification
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RowAudit
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Reusable speculative arithmetic. A failed test pays for recomputation.
Products are signed. The high and low parts need only satisfy the indicated
bounds, so this also covers balanced digits and unlike operand lengths. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Correction

def short (b x y u v : ℤ) := b*(b*x*y+x*v+y*u)

theorem omission (b x y u v : ℤ) :
    (b*x+u)*(b*y+v)-short b x y u v = u*v := by unfold short; ring

theorem repair {bits : ℕ} (pos : 0 < bits) (shift : ℕ) (b x y u v a c : ℤ)
    {r t : ℤ} (hu : |u| ≤ r) (hv : |v| ≤ t) :
    let z := a*((b*x+u)*(b*y+v))+c
    let h := a*short b x y u v+c
    (Qualification.attempt bits shift h (|a| * (r*t))).getD (Production.normalize bits z) =
      Production.normalize bits z := by
  dsimp only
  apply Qualification.highRepair _ _ pos
  rw [add_sub_add_right_eq_sub,← mul_sub,omission,abs_mul,abs_mul]
  exact mul_le_mul_of_nonneg_left
    (mul_le_mul hu hv (abs_nonneg _) ((abs_nonneg _).trans hu)) (abs_nonneg _)

-- An exact real-channel difference can use a tighter joint range than
-- adding two absolute bounds. The missing squares are both nonnegative.
theorem difference {u v r : ℤ} (hu : |u| ≤ r) (hv : |v| ≤ r) :
    |u*u-v*v| ≤ r*r := by
  have h (x : ℤ) (e : |x| ≤ r) : x*x ≤ r*r := by
    rw [← sq,← sq_abs,← sq]
    exact pow_le_pow_left₀ (abs_nonneg _) e _
  rw [abs_le]
  constructor <;> linarith [h u hu,h v hv,sq_nonneg u,sq_nonneg v]

-- A proposal trajectory may have been computed at a different precision.
-- Its defect is retained in the local forcing term.
theorem defect (a b c e : ℂ) :
    (a+e)^2+c-b = 2*a*e+(a^2+c-b)+e^2 := by ring

structure Map where
  slope : ℂ
  bias : ℂ

noncomputable def eval (f : Map) (x : ℂ) := f.slope*x+f.bias
noncomputable def join (f g : Map) : Map :=
  ⟨g.slope*f.slope,g.slope*f.bias+g.bias⟩

theorem compose (f g : Map) (x : ℂ) : eval (join f g) x = eval g (eval f x) := by
  simp only [eval,join]
  ring

theorem regroup (f g h : Map) : join (join f g) h = join f (join g h) := by
  simp only [join,Map.mk.injEq]
  constructor <;> ring

-- Scalar and tree execution have identical linear centers for any
-- partition. Error certificates must use the actual child domains.
theorem scanPrefix (fs : List Map) (f : Map) (x : ℂ) :
    eval (fs.foldl join f) x = fs.foldl (fun a g => eval g a) (eval f x) := by
  induction fs generalizing f with
  | nil => rfl
  | cons g gs ih => rw [List.foldl_cons,ih,compose,List.foldl_cons]

-- Keep the square of the linear part only. The higher terms are charged
-- to the enclosure even if the observed quadratic correction is tiny.
theorem quadratic (u d q r c : ℂ) :
    (u+d+q+r)*(d+q+r)+c - ((u*d+c)+(u*q+d^2)) =
      u*r+2*d*(q+r)+(q+r)^2 := by ring

theorem tail {q r : ℂ} {Q R : ℝ} (u d : ℂ) (hq : ‖q‖ ≤ Q) (hr : ‖r‖ ≤ R) :
    ‖u*r+2*d*(q+r)+(q+r)^2‖ ≤ ‖u‖*R+2*‖d‖*(Q+R)+(Q+R)^2 := by
  have he := (norm_add_le q r).trans (add_le_add hq hr)
  apply (norm_add_le ..).trans
  apply add_le_add
  · apply (norm_add_le ..).trans
    rw [norm_mul,norm_mul,norm_mul,Complex.norm_ofNat]
    exact add_le_add (mul_le_mul_of_nonneg_left hr (norm_nonneg _))
      (mul_le_mul_of_nonneg_left he (by positivity))
  · rw [norm_pow]
    exact pow_le_pow_left₀ (norm_nonneg _) he _

-- A single successful scan can check any number of alternative proposals
-- in its disk. Each still needs the full residual test against the same
-- requested accuracy. No convergence order enters the statement.
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap Disk
theorem reuse {g : DirectPrecision.ReturnMap.Grid} {u : Certified.Norm g} {c : Parameter}
    {ρ ε : ℚ} {p : ℕ} {b : Disk.Box} (pos : 0 < p)
    (scan : Certified.run g u c ρ p p 0 initial = some b)
    (self : acceptPair g c b ρ ε c c = true) :
    ∃ z ∈ ball c ρ, Period.LeastPeriod z p ∧
      ∀ y, acceptPair g c b ρ ε c y = true →
        dist y.value z ≤ (ε : ℝ) ∧ ‖b.d.value⁻¹ * orbit y.value p‖ ≤ (ε : ℝ) := by
  obtain ⟨a,run,_,pass⟩ := FinalAcceptance.reduce scan self
  obtain ⟨z,mem,least,unique,_,_⟩ := pair_sound pos run pass
  refine ⟨z,mem,least,?_⟩
  intro y test
  obtain ⟨v,hv,hd,ok⟩ := FinalAcceptance.reduce scan test
  obtain ⟨w,hw,period,_,both,_⟩ := pair_sound pos hv ok
  rw [unique w hw period.2.1,hd] at both
  exact ⟨(both y (by simp)).2.2,(both y (by simp)).2.1⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Correction
