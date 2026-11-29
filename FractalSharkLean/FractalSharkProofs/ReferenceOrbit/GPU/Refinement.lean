module

public import FractalSharkProofs.ReferenceOrbit.GPU.Orbit
public import FractalSharkProofs.ReferenceOrbit.GPU.Period
public import FractalSharkProofs.ReferenceOrbit.FeatureEndpoint
public import Mathlib.Analysis.Complex.Norm
public import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The FourWay endpoint model and numerical obligations of the Newton
and Halley corrections that consume it. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.Refinement

open FeatureEndpoint (Budget Jet)

/-- Operation order of CUDA `UpdateD2`. The supplied orbit and derivative
components have already passed through the HDR conversion. -/
def secondComponents (add sub mul : ℝ → ℝ → ℝ) (reduce : ℝ → ℝ) (j : Jet) : ℂ :=
  let squaredRe := reduce (sub (mul j.d.re j.d.re) (mul j.d.im j.d.im))
  let squaredIm := reduce (mul 2 (mul j.d.re j.d.im))
  let productRe := reduce (sub (mul j.z.re j.q.re) (mul j.z.im j.q.im))
  let productIm := reduce (add (mul j.z.re j.q.im) (mul j.z.im j.q.re))
  ⟨mul 2 (reduce (add squaredRe productRe)), mul 2 (reduce (add squaredIm productIm))⟩

theorem second_components_exact (j : Jet) :
    secondComponents (· + ·) (· - ·) (· * ·) id j =
      FeatureEndpoint.secondUpdate j.z j.d j.q := by
  apply Complex.ext <;>
    simp [secondComponents, FeatureEndpoint.secondUpdate, pow_two, Complex.mul_re, Complex.mul_im]
  ring

/-- The HDR second-derivative path reads the old orbit and first derivative.
The function argument supplies its represented HDR result. -/
structure Step where
  orbitGrid : OutputGrid
  derivativeGrid : OutputGrid
  hdrSecond : Jet → ℂ
  hdrError : Jet → ℝ
  hdr_bound : ∀ j, norm1 (hdrSecond j - FeatureEndpoint.secondUpdate j.z j.d j.q) ≤ hdrError j

noncomputable def Step.apply (s : Step) (c : ℂ) (j : Jet) : Jet :=
  ⟨s.orbitGrid.store (fusedOrbit c j.z), s.derivativeGrid.store (fusedDerivative j.z j.d),
    s.hdrSecond j⟩

def Step.budget (s : Step) (j : Jet) : Budget :=
  ⟨s.orbitGrid.re + s.orbitGrid.im, s.derivativeGrid.re + s.derivativeGrid.im, s.hdrError j⟩

theorem Step.local_bound (s : Step) (c : ℂ) (j : Jet) :
    (s.budget j).Encloses (s.apply c j) (j.step c) := by
  refine ⟨?_, ?_, s.hdr_bound j⟩
  · simpa [Step.apply, Step.budget, Jet.step, fusedOrbit_eq] using s.orbitGrid.store_error (fusedOrbit c j.z)
  · simpa [Step.apply, Step.budget, Jet.step, FeatureEndpoint.firstUpdate, fusedDerivative_eq] using
      s.derivativeGrid.store_error (fusedDerivative j.z j.d)

noncomputable def endpoint (working : ℂ) (steps : ℕ → Step) : ℕ → Jet
  | 0 => Jet.zero
  | n + 1 => (steps n).apply working (endpoint working steps n)

theorem endpoint_bounds (working target : ℂ) (steps : ℕ → Step) (n : ℕ) :
    Budget.Encloses
      (FeatureEndpoint.prefixBound (endpoint working steps)
        (fun i => (steps i).budget (endpoint working steps i)) working target n)
      (endpoint working steps n) (FeatureEndpoint.exactJet target n) := by
  apply FeatureEndpoint.prefix_bound_le (endpoint working steps)
    (fun i => (steps i).budget (endpoint working steps i)) working target n rfl _ n (Nat.le_refl n)
  intro i _
  exact (steps i).local_bound working (endpoint working steps i)

theorem endpoint_agrees {gpu mpir exactState : Jet} {gpuBudget mpirBudget : Budget}
    (hg : gpuBudget.Encloses gpu exactState) (hm : mpirBudget.Encloses mpir exactState) :
    (Budget.mk (gpuBudget.stateError + mpirBudget.stateError)
      (gpuBudget.firstError + mpirBudget.firstError)
      (gpuBudget.secondError + mpirBudget.secondError)).Encloses gpu mpir :=
  ⟨difference_le hg.1 hm.1, difference_le hg.2.1 hm.2.1, difference_le hg.2.2 hm.2.2⟩

/-- The outer caller may consume exactly the target index. This also
rejects a returned out-of-range checkpoint index. -/
def canCorrect (target completed : ℕ) : Bool := completed == target

theorem canCorrect_iff {target completed : ℕ} : canCorrect target completed = true ↔ completed = target :=
  beq_iff_eq

theorem oversized_checkpoint_rejected {target completed : ℕ} (h : target < completed) :
    canCorrect target completed = false := by
  simp [canCorrect, Nat.ne_of_gt h]

inductive Correction where
  | newton
  | halley
  deriving DecidableEq

/-- The main phase attempts Halley when its reduced-exponent gate is true.
A failed Halley denominator check falls back to the checked Newton result. -/
def chooseCorrection {α : Type} (wantHalley : Bool) (halley newton : Option α) :
    Option (Correction × α) :=
  if wantHalley then
    match halley with
    | some step => some (.halley, step)
    | none => newton.map (Correction.newton, ·)
  else newton.map (Correction.newton, ·)

theorem halley_fallback {α : Type} (newton : Option α) :
    chooseCorrection true none newton = chooseCorrection false none newton := rfl

theorem final_correction {α : Type} (halley newton : Option α) :
    chooseCorrection false halley newton = newton.map (Correction.newton, ·) := rfl

theorem halley_margin {z d q : ℂ} {eta : ℝ}
    (h : ‖z * q‖ ≤ eta * ‖d‖ ^ 2) :
    (2 - eta) * ‖d‖ ^ 2 ≤ ‖2 * d ^ 2 - z * q‖ := by
  have ht := norm_sub_norm_le (2 * d ^ 2 : ℂ) (z * q)
  norm_num [norm_mul, norm_pow] at ht
  rw [norm_mul] at h
  nlinarith only [h, ht]

/-- Component enclosures can be composed with a positive denominator
margin to bound the quotient used by either outer step. -/
theorem quotient_error {a b actualA actualB : ℂ} {ea eb margin : ℝ}
    (hb : b ≠ 0) (hm : 0 < margin) (hdenom : margin ≤ ‖actualB‖)
    (ha : ‖actualA - a‖ ≤ ea) (he : ‖actualB - b‖ ≤ eb) :
    ‖actualA / actualB - a / b‖ ≤ (ea + ‖a / b‖ * eb) / margin := by
  have hactualB : actualB ≠ 0 := by
    intro hz
    simp [hz] at hdenom
    linarith
  have hid : actualA / actualB - a / b =
      ((actualA - a) - (a / b) * (actualB - b)) / actualB := by
    field_simp
    ring
  rw [hid, norm_div]
  have hnum : ‖actualA - a - (a / b) * (actualB - b)‖ ≤ ea + ‖a / b‖ * eb := by
    refine (norm_sub_le _ _).trans (add_le_add ha ?_)
    rw [norm_mul]
    exact mul_le_mul_of_nonneg_left he (norm_nonneg _)
  have hpos : 0 < ‖actualB‖ := hm.trans_le hdenom
  exact (div_le_div_of_nonneg_right hnum hpos.le).trans
    (div_le_div_of_nonneg_left ((norm_nonneg _).trans hnum) hm hdenom)

/-- A uniform correction error leaves a floor of `stepError / (1-rate)`.
The geometric term accounts for the error present at the initial candidate. -/
theorem refinement_floor (err : ℕ → ℝ) {rate stepError initial : ℝ}
    (hrate : 0 ≤ rate) (hcontract : rate < 1) (hzero : err 0 ≤ initial)
    (hstep : ∀ n, err (n + 1) ≤ rate * err n + stepError) :
    ∀ n, err n ≤ rate ^ n * (initial - stepError / (1 - rate)) + stepError / (1 - rate) := by
  let floor := stepError / (1 - rate)
  have hfloor : (1 - rate) * floor = stepError := by
    dsimp only [floor]
    field_simp [ne_of_gt (sub_pos.mpr hcontract)]
  intro n
  change err n ≤ rate ^ n * (initial - floor) + floor
  induction n with
  | zero => simpa using hzero
  | succ n ih =>
    have h := (hstep n).trans (add_le_add_left (mul_le_mul_of_nonneg_left ih hrate) stepError)
    rw [pow_succ]
    nlinarith only [h, hfloor]

noncomputable def correctionMap (p : ℕ) (inverse : ℂ) (c : ℂ) : ℂ :=
  c - inverse * orbit c p

theorem fixed_iff_root {p : ℕ} {inverse c : ℂ} (hi : inverse ≠ 0) :
    Function.IsFixedPt (correctionMap p inverse) c ↔ orbit c p = 0 := by
  change c - inverse * orbit c p = c ↔ orbit c p = 0
  rw [sub_eq_self, mul_eq_zero]
  simp [hi]

/-- The analytic part of an offline root certificate. The disk-specific
interval check supplies the self-map and contraction hypotheses. -/
theorem root_in_disk {p : ℕ} {inverse center : ℂ} {radius : ℝ} {rate : NNReal}
    (hi : inverse ≠ 0) (hr : 0 ≤ radius)
    (hm : Set.MapsTo (correctionMap p inverse) (Metric.closedBall center radius)
      (Metric.closedBall center radius))
    (hc : ContractingWith rate (hm.restrict _ _ _)) :
    ∃! x : ℂ, x ∈ Metric.closedBall center radius ∧ orbit x p = 0 := by
  let disk := Metric.closedBall center radius
  have hcenter : center ∈ disk := Metric.mem_closedBall_self hr
  obtain ⟨root, hmem, hfixed, _, _⟩ := ContractingWith.exists_fixedPoint'
    Metric.isClosed_closedBall.isComplete hm hc hcenter (edist_ne_top _ _)
  refine ⟨root, ⟨hmem, (fixed_iff_root hi).mp hfixed⟩, ?_⟩
  intro candidate h
  have hf₁ : Function.IsFixedPt (hm.restrict _ _ _) (⟨candidate, h.1⟩ : disk) :=
    Subtype.ext ((fixed_iff_root hi).mpr h.2)
  have hf₂ : Function.IsFixedPt (hm.restrict _ _ _) (⟨root, hmem⟩ : disk) :=
    Subtype.ext hfixed
  exact congrArg Subtype.val (hc.fixedPoint_unique' hf₁ hf₂)

/-- Certify the period of the unique root by excluding proper divisors
throughout the same disk used by the contraction certificate. -/
theorem least_period_in_disk {p : ℕ} {inverse center : ℂ} {radius : ℝ} {rate : NNReal}
    (hp : 0 < p) (hi : inverse ≠ 0) (hr : 0 ≤ radius)
    (hm : Set.MapsTo (correctionMap p inverse) (Metric.closedBall center radius)
      (Metric.closedBall center radius))
    (hc : ContractingWith rate (hm.restrict _ _ _))
    (hexclude : ∀ x ∈ Metric.closedBall center radius,
      ∀ d, 0 < d → d < p → d ∣ p → orbit x d ≠ 0) :
    ∃! x : ℂ, x ∈ Metric.closedBall center radius ∧ Period.LeastPeriod x p := by
  obtain ⟨root, ⟨hmem, hreturn⟩, hunique⟩ := root_in_disk hi hr hm hc
  exact ⟨root, ⟨hmem, Period.of_proper_divisors hp hreturn (hexclude root hmem)⟩,
    fun x hx => hunique x ⟨hx.1, hx.2.2.1⟩⟩

/-- An explicit certificate for the period-two center near the GPU fixture.
With a fixed inverse of −1, the correction map squares displacement from
the center. Its Lipschitz constant on the radius-1/4 disk is at most 1/2. -/
theorem period_two_disk :
    ∃! x : ℂ, x ∈ Metric.closedBall (-1) (1 / 4) ∧ Period.LeastPeriod x 2 := by
  have hmap (x : ℂ) : correctionMap 2 (-1) x - (-1) = (x - (-1)) ^ 2 := by
    simp only [correctionMap, orbit, zero_pow (by decide : (2 : ℕ) ≠ 0), zero_add]
    ring
  let disk := Metric.closedBall (-1 : ℂ) (1 / 4)
  have hnorm {x : ℂ} (hx : x ∈ disk) : ‖x - (-1)‖ ≤ 1 / 4 := by
    simpa only [disk, Metric.mem_closedBall, dist_eq_norm] using hx
  have hm : Set.MapsTo (correctionMap 2 (-1)) disk disk := by
    intro x hx
    change dist (correctionMap 2 (-1) x) (-1) ≤ 1 / 4
    rw [dist_eq_norm, hmap, norm_pow]
    nlinarith only [hnorm hx, norm_nonneg (x - (-1)),
      mul_nonneg (sub_nonneg.mpr (hnorm hx)) (norm_nonneg (x - (-1)))]
  have hc : ContractingWith (1 / 2) (hm.restrict _ _ _) := by
    refine ⟨by norm_num, LipschitzWith.of_dist_le_mul ?_⟩
    intro x y
    change dist (correctionMap 2 (-1) x.val) (correctionMap 2 (-1) y.val) ≤
      ↑(1 / 2 : NNReal) * dist x.val y.val
    push_cast
    rw [dist_eq_norm, dist_eq_norm]
    have hfactor : correctionMap 2 (-1) x.val - correctionMap 2 (-1) y.val =
        (x.val - y.val) * ((x.val - (-1)) + (y.val - (-1))) := by
      linear_combination hmap x.val - hmap y.val
    rw [hfactor, norm_mul, mul_comm (1 / 2)]
    apply mul_le_mul_of_nonneg_left _ (norm_nonneg _)
    linarith only [norm_add_le (x.val - (-1)) (y.val - (-1)), hnorm x.property, hnorm y.property]
  refine least_period_in_disk (by decide) (by norm_num) (by norm_num) hm hc ?_
  intro x hx d hd hdlt _ hz
  have he : d = 1 := by omega
  subst d
  have hzero : x = 0 := by simpa [orbit] using hz
  subst x
  have h := hnorm hx
  norm_num at h

end FractalSharkProofs.ReferenceOrbit.GPU.Refinement
