module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelWitness
public import FractalSharkProofs.ReferenceOrbit.LAv3Escape
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-! One decision certificate for finite decoded direct, perturbation and
LA samples. The trace is indexed by physical iterations, including skipped
interiors. Missing margins are inconclusive, never a successful replay. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ReplayMargin
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap

structure Sample where
  point : Parameter
  escaped : Bool

-- A certificate may provide auxiliary interior points for a jump, but
-- each is subject to the same escape check as a physical scalar step.
def defect (c x y : Parameter) := sub (add (mul x x) c) y
-- The generic upper square root includes one grid unit even at zero.
-- Do not invent uncertainty on an exactly represented critical prefix.
def exactStep (c x y : Parameter) (e : ℚ) :=
  e = 0 ∧ (defect c x y).x = 0 ∧ (defect c x y).y = 0

instance (c x y : Parameter) (e : ℚ) : Decidable (exactStep c x y e) := by
  unfold exactStep
  infer_instance

def update (g : DirectPrecision.ReturnMap.Grid) (c x y : Parameter) (e : ℚ) :=
  if exactStep c x y e then 0 else g.up ((2*g.normUp x+e)*e+g.normUp (defect c x y))

theorem exactRadius (g : DirectPrecision.ReturnMap.Grid) (c x : Parameter) :
    update g c x (add (mul x x) c) 0 = 0 := by
  simp [update,exactStep,defect,sub]

theorem propagate (g : DirectPrecision.ReturnMap.Grid) (c x y : Parameter) (i : ℕ) (e : ℚ)
    (h : ‖orbit c.value i-x.value‖ ≤ (e:ℝ)) :
    ‖orbit c.value (i+1)-y.value‖ ≤ (update g c x y e : ℝ) := by
  unfold update
  split
  · rename_i exact
    obtain ⟨rfl,hx,hy⟩ := exact
    have hz : orbit c.value i = x.value := sub_eq_zero.mp (norm_le_zero_iff.mp (by simpa using h))
    have hd : (defect c x y).value = 0 := by
      apply Complex.ext <;> simp [Parameter.value,hx,hy]
    rw [defect,value_sub,value_add,value_mul] at hd
    simp [orbit,hz,pow_two,hd]
  let z := orbit c.value i
  have h₁ := g.normUp_bound x
  have h₂ : ‖z+x.value‖ ≤ 2*(g.normUp x : ℝ)+(e:ℝ) := by
    have a := norm_add_le (z-x.value) (x.value+x.value)
    rw [show z-x.value+(x.value+x.value) = z+x.value by ring] at a
    change ‖z-x.value‖ ≤ (e:ℝ) at h
    linarith only [h,h₁,a,norm_add_le x.value x.value]
  have prod := mul_le_mul h₂ h (norm_nonneg _) ((norm_nonneg _).trans h₂)
  apply le_trans _ (Rat.cast_le.mpr (g.le_up _))
  rw [orbit,show orbit c.value i ^ 2 + c.value - y.value =
      (z+x.value)*(z-x.value)+(defect c x y).value by
        simp only [defect,value_sub,value_add,value_mul,z]; ring]
  push_cast
  apply (norm_add_le ..).trans
  rw [norm_mul]
  exact add_le_add prod (g.normUp_bound _)

inductive Rule | cpu | gpu | perturb
  deriving DecidableEq

def radius (r : Rule) : ℚ := if r = .perturb then 16 else 2
def strict (r : Rule) := decide (r = .gpu)

-- GPU direct tests <4 on the previous point. CPU direct continues at
-- equality. LA and perturbation reject only above squared magnitude 256.
def margin (r : Rule) (s : Sample) (e : ℚ) : Bool :=
  let t := radius r
  let v := normSq s.point
  if s.escaped then
    if strict r then decide ((t+e)^2 ≤ v) else decide ((t+e)^2 < v)
  else
    decide (e ≤ t) && (if strict r then decide (v < (t-e)^2) else decide (v ≤ (t-e)^2))

noncomputable def escapes (r : Rule) (z : ℂ) : Prop :=
  if strict r then (radius r : ℝ)^2 ≤ Complex.normSq z else (radius r : ℝ)^2 < Complex.normSq z

theorem decision (r : Rule) (s : Sample) (z : ℂ) (e : ℚ)
    (close : ‖z-s.point.value‖ ≤ (e:ℝ)) (pass : margin r s e = true) :
    s.escaped = true ↔ escapes r z := by
  have a := (norm_sub_norm_le z s.point.value).trans close
  have b := norm_sub_norm_le s.point.value z
  rw [norm_sub_rev] at b
  have b' := b.trans close
  have h := (norm_nonneg _).trans close
  have t : 0 < (radius r : ℝ) := by cases r <;> norm_num [radius]
  have hx := norm_nonneg s.point.value
  have hz := norm_nonneg z
  have v := normSq_eq s.point
  unfold margin at pass
  unfold escapes
  rw [Complex.normSq_eq_norm_sq]
  cases hs : s.escaped <;> cases hr : strict r <;>
    simp only [hs,hr,Bool.false_eq_true,ite_false,ite_true,Bool.and_eq_true,decide_eq_true_eq,
      false_iff,true_iff,not_lt,not_le] at pass ⊢
  · obtain ⟨he,hv⟩ := pass
    have p : (e:ℝ) ≤ radius r := by exact_mod_cast he
    have u : (normSq s.point : ℝ) ≤ ((radius r:ℝ)-e)^2 := by exact_mod_cast hv
    have i : ‖s.point.value‖ ≤ (radius r:ℝ)-e := by nlinarith
    exact pow_le_pow_left₀ hz (by linarith) 2
  · obtain ⟨he,hv⟩ := pass
    have p : (e:ℝ) ≤ radius r := by exact_mod_cast he
    have u : (normSq s.point : ℝ) < ((radius r:ℝ)-e)^2 := by exact_mod_cast hv
    have i : ‖s.point.value‖ < (radius r:ℝ)-e := by nlinarith
    exact pow_lt_pow_left₀ (by linarith) hz (by decide)
  · have u : ((radius r:ℝ)+e)^2 < (normSq s.point : ℝ) := by exact_mod_cast pass
    have i : (radius r:ℝ)+e < ‖s.point.value‖ := by nlinarith
    exact pow_lt_pow_left₀ (by linarith) t.le (by decide)
  · have u : ((radius r:ℝ)+e)^2 ≤ (normSq s.point : ℝ) := by exact_mod_cast pass
    have i : (radius r:ℝ)+e ≤ ‖s.point.value‖ := by nlinarith
    exact pow_le_pow_left₀ t.le (by linarith) 2

def replay (g : DirectPrecision.ReturnMap.Grid) (r : Rule) (c : Parameter) :
    List Sample → ℕ → ℕ → Parameter → ℚ → Option (ℕ × Bool)
  | [], 0, i, _, _ => some (i,false)
  | [], _+1, _, _, _ => none
  | _::_, 0, _, _, _ => none
  | s::ss, fuel+1, i, x, e =>
    let d := update g c x s.point e
    if !margin r s d then none
    else if s.escaped then if ss.isEmpty then some (i,true) else none
    else replay g r c ss fuel (i+1) s.point d

noncomputable def ideal (r : Rule) (c : ℂ) : ℕ → ℕ → ℕ × Bool := by
  classical
  exact fun n => Nat.rec (fun i => (i,false)) (fun _ k i =>
    if escapes r (orbit c (i+1)) then (i,true) else k (i+1)) n

theorem sound {g : DirectPrecision.ReturnMap.Grid} {r : Rule} {c x : Parameter}
    {ss : List Sample} {fuel i : ℕ} {e : ℚ} {ans : ℕ × Bool}
    (h : ‖orbit c.value i-x.value‖ ≤ (e:ℝ)) (ok : replay g r c ss fuel i x e = some ans) :
    ans = ideal r c.value fuel i := by
  classical
  induction ss generalizing fuel i x e with
  | nil => cases fuel <;> simp [replay,ideal] at ok ⊢; exact ok.symm
  | cons s ss ih =>
    cases fuel with
    | zero => contradiction
    | succ fuel =>
      rw [replay] at ok
      have err := propagate g c x s.point i e h
      by_cases m : margin r s (update g c x s.point e) = true
      · have eq := decision r s _ _ err m
        change ans = if escapes r (orbit c.value (i+1)) then (i,true) else ideal r c.value fuel (i+1)
        rw [← eq]
        by_cases esc : s.escaped = true
        · cases ss <;> simp [esc,m] at ok ⊢
          exact ok.symm
        · simp [esc,m] at ok ⊢
          exact ih err ok
      · simp [m] at ok

theorem scalar (c : ℂ) (n i : ℕ) :
    ideal .perturb c n i = ((ScalarRebase.direct c n i).1,(ScalarRebase.direct c n i).2.isSome) := by
  classical
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    change (if escapes .perturb (orbit c (i+1)) then (i,true) else ideal .perturb c n (i+1)) = _
    rw [ScalarRebase.direct,ih]
    norm_num [escapes,radius,strict]
    split <;> rfl

theorem pixel {g : DirectPrecision.ReturnMap.Grid} {c : Parameter}
    {ss : List Sample} {cap : ℕ} {ans : ℕ × Bool}
    (ok : replay g .perturb c ss cap 0 ⟨0,0⟩ 0 = some ans) :
    ans = LAv3.outcome c.value cap := by
  rw [sound (by simp [orbit,Parameter.value]; rfl) ok,scalar]
  rfl

-- Direct GPU counts z₀ before the first attempted iterate. Clamp the
-- additional count at the iteration limit. This projection applies only
-- to unit-stride kernels, not an unrolled bailout group.
def returned (r : Rule) (limit n : ℕ) := min limit (n+(strict r).toNat)

theorem stored {g : DirectPrecision.ReturnMap.Grid} {r : Rule} {c : Parameter}
    {ss : List Sample} {cap bits : ℕ} {ans : ℕ × Bool}
    (width : cap < 2^bits) (ok : replay g r c ss cap 0 ⟨0,0⟩ 0 = some ans) :
    returned r cap ans.1 % 2^bits = returned r cap (ideal r c.value cap 0).1 := by
  have eq := sound (by simp [orbit,Parameter.value]; rfl) ok
  rw [eq]
  exact Nat.mod_eq_of_lt ((min_le_left _ _).trans_lt width)

-- A high-word test at equality can be right for one decision rule
-- and wrong for the other. A nonzero error overlapping equality is
-- insufficient even when the claimed boolean happens to be right.
theorem boundaries :
    margin .cpu ⟨⟨2,0⟩,false⟩ 0 = true ∧
    margin .gpu ⟨⟨2,0⟩,true⟩ 0 = true ∧
    margin .perturb ⟨⟨16,0⟩,false⟩ 0 = true ∧
    margin .perturb ⟨⟨16,0⟩,false⟩ (1/2^53) = false ∧
    margin .gpu ⟨⟨2,0⟩,true⟩ (1/2^48) = false := by
  norm_num [margin,radius,strict,normSq]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ReplayMargin
