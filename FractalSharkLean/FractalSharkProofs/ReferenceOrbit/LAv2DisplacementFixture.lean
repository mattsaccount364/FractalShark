module

public import FractalSharkProofs.ReferenceOrbit.LAv2Displacement
public import FractalSharkProofs.ReferenceOrbit.CpuArithmetic
public import FractalSharkProofs.ReferenceOrbit.RenderTrace
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Dyadic fixtures for coefficient loss and for the final escape measurement.
    The transformed-parameter fixture uses the AT equation with exact evaluation
    of the stored coefficients. The measurement fixture rounds a bounded
    candidate independently of its upstream trajectory. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv2DisplacementFixture

open PrecisionEstimate RenderTrace LAv2Displacement
open CpuArithmetic (Mantissa pow2)

def epsilon : ℚ := 30 * grid 34
def pitch : ℚ := grid 175
def scaleZ : Point := ⟨1, 1⟩
def scaleC : Point := ⟨2 ^ 140, -(2 ^ 140)⟩
def endpointWide : Point := ⟨(1 + epsilon) / 2, (1 - epsilon) / 2⟩
def endpointNarrow : Point := ⟨1 / 2, 1 / 2⟩
def narrowParameter : Point := ⟨0, 1⟩
def wideParameter : Point := ⟨epsilon, 1⟩

private theorem rounds_to_grid (x unit : ℝ) (k : ℤ) (hu : 0 < unit)
    (hlo : ((k : ℝ) - 1 / 2) * unit < x) (hhi : x < ((k : ℝ) + 1 / 2) * unit) :
    SampleConversion.nearestEven x unit = (k : ℝ) * unit := by
  have hlo' := (lt_div_iff₀ hu).mpr hlo
  have hhi' := (div_lt_iff₀ hu).mpr hhi
  unfold SampleConversion.nearestEven
  dsimp only
  by_cases h : (k : ℝ) ≤ x / unit
  · have hk : ⌊x / unit⌋ = k := Int.floor_eq_iff.mpr ⟨h, by linarith only [hhi']⟩
    rw [hk, ite_eq_left (Or.inl hhi')]
  · have hk : ⌊x / unit⌋ = k - 1 := Int.floor_eq_iff.mpr (by
      push_cast
      exact ⟨by linarith only [hlo'], by linarith only [lt_of_not_ge h]⟩)
    rw [hk]
    push_cast
    have hmid : (k : ℝ) - 1 + 1 / 2 < x / unit := by linarith only [hlo']
    rw [ite_eq_right (fun he => he.elim (not_lt_of_gt hmid) (fun hh => ne_of_gt hmid hh.1))]
    ring

private theorem round_at_grid {format : Mantissa} {x unit : ℝ} (k : ℤ)
    (hz : x ≠ 0) (hunit : format.unit x = unit) (hu : 0 < unit)
    (hlo : ((k : ℝ) - 1 / 2) * unit < x) (hhi : x < ((k : ℝ) + 1 / 2) * unit)
    (hrange : |(k : ℝ) * unit| ≤ format.largest) :
    format.round x = some ((k : ℝ) * unit) := by
  simp only [Mantissa.round, ite_eq_right hz, hunit,
    rounds_to_grid x unit k hu hlo hhi, ite_eq_left hrange]

private theorem exponent_right : SampleConversion.exponent endpointWide.value.re = 0 := by
  apply SampleConversion.exponent_of_bin <;>
    norm_num [endpointWide, Parameter.value, epsilon, grid, abs_of_nonneg]

private theorem exponent_left : SampleConversion.exponent endpointWide.value.im = -1 := by
  apply SampleConversion.exponent_of_bin <;>
    norm_num [endpointWide, Parameter.value, epsilon, grid, abs_of_nonneg]

private theorem one_le_double_largest : 1 ≤ Mantissa.binary64.largest := by
  norm_num [Mantissa.largest, Mantissa.bits, Mantissa.maxExponent, pow2]
  have h1 : (1 : ℝ) ≤ 2 ^ 1023 := one_le_pow₀ (by norm_num)
  have h2 : (2 : ℝ) ^ 971 ≤ 2 ^ 1023 := pow_le_pow_right₀ (by norm_num) (by decide)
  rw [show (2 : ℝ) ^ 1024 = 2 ^ 1023 * 2 from pow_succ _ _]
  have h3 := sub_le_sub_left h2 ((2 : ℝ) ^ 1023 * 2)
  rw [mul_two, add_sub_cancel_right] at h3
  simpa only [mul_two] using h1.trans h3

/-- Both component conversions are on their native normal grids. -/
theorem endpoint_rounding :
    Mantissa.binary32.round endpointWide.value.re = some endpointNarrow.value.re ∧
    Mantissa.binary32.round endpointWide.value.im = some endpointNarrow.value.im ∧
    Mantissa.binary64.round endpointWide.value.re = some endpointWide.value.re ∧
    Mantissa.binary64.round endpointWide.value.im = some endpointWide.value.im := by
  constructor
  · convert round_at_grid (format := .binary32) (x := endpointWide.value.re)
      (unit := 1 / 2 ^ 24) 8388608 (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      (by norm_num [Mantissa.unit, Mantissa.bits, Mantissa.subnormalShift, exponent_right, pow2])
      (by norm_num) (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      (by norm_num [Mantissa.largest, Mantissa.bits, Mantissa.maxExponent, pow2]) using 1
    norm_num [endpointNarrow, Parameter.value]
  constructor
  · convert round_at_grid (format := .binary32) (x := endpointWide.value.im)
      (unit := 1 / 2 ^ 25) 16777216 (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      (by norm_num [Mantissa.unit, Mantissa.bits, Mantissa.subnormalShift, exponent_left, pow2])
      (by norm_num) (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      (by norm_num [Mantissa.largest, Mantissa.bits, Mantissa.maxExponent, pow2]) using 1
    norm_num [endpointNarrow, Parameter.value]
  constructor
  · convert round_at_grid (format := .binary64) (x := endpointWide.value.re)
      (unit := 1 / 2 ^ 53) (2 ^ 52 + 30 * 2 ^ 18)
      (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      (by norm_num [Mantissa.unit, Mantissa.bits, Mantissa.subnormalShift, exponent_right, pow2])
      (by norm_num) (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      ((by norm_num : |((2 ^ 52 + 30 * 2 ^ 18 : ℤ) : ℝ) * (1 / 2 ^ 53)| ≤ 1).trans
        one_le_double_largest) using 1
    norm_num [endpointWide, Parameter.value, epsilon, grid]
  · convert round_at_grid (format := .binary64) (x := endpointWide.value.im)
      (unit := 1 / 2 ^ 54) (2 ^ 53 - 30 * 2 ^ 19)
      (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      (by norm_num [Mantissa.unit, Mantissa.bits, Mantissa.subnormalShift, exponent_left, pow2])
      (by norm_num) (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      (by norm_num [endpointWide, Parameter.value, epsilon, grid])
      ((by norm_num : |((2 ^ 53 - 30 * 2 ^ 19 : ℤ) : ℝ) * (1 / 2 ^ 54)| ≤ 1).trans
        one_le_double_largest) using 1
    norm_num [endpointWide, Parameter.value, epsilon, grid]

def affine (endpoint : Point) : Affine :=
  ⟨(scaleZ.mul endpoint).value, (scaleZ.mul scaleC).value⟩

theorem predicted_shift :
    screenShift pitch pitch (displacement (affine endpointNarrow) (affine endpointWide) 0) = (30, 0) := by
  have h : (scaleZ.mul scaleC).value = ((2 : ℝ) ^ 141 : ℂ) := by
    apply Complex.ext <;> norm_num [Point.mul, scaleZ, scaleC, Parameter.value]
  have ha : (scaleZ.mul endpointWide).value - (scaleZ.mul endpointNarrow).value =
      (epsilon : ℝ) := by
    apply Complex.ext <;>
      norm_num [Point.mul, scaleZ, endpointWide, endpointNarrow, Parameter.value, epsilon, grid]
  simp only [displacement, affine, sub_self, zero_mul, add_zero, ha, h]
  norm_num [screenShift, pitch, epsilon, grid]

private def fixtureTrace (c : Point) : ℕ → Point → Bool → List Observation
  | 0, _, _ => []
  | fuel + 1, previous, escape =>
    let exact := previous.square.add c
    let candidate : Point := ⟨down 112 exact.x, down 112 exact.y⟩
    let terminal := escape && fuel == 0
    ⟨candidate, if terminal then some candidate.normSq else none, terminal⟩ ::
      fixtureTrace c fuel candidate escape

private def result (c : Point) (limit : ℕ) (escape : Bool) : ℕ × Bool :=
  match check c limit (fixtureTrace c limit Point.zero escape) with
  | .ok out => (out.count, out.escaped)
  | .error _ => (0, false)

private theorem result_correct (c : Point) (limit : ℕ) (escape : Bool) (expected : ℕ × Bool)
    (hpos : expected.1 ≠ 0) (h : result c limit escape = expected) :
    ((ScalarRebase.direct c.value limit 0).1,
      (ScalarRebase.direct c.value limit 0).2.isSome) = expected := by
  unfold result at h
  split at h
  · rename_i out hout
    exact (check_correct _ _ _ out hout).symm.trans h
  · exact False.elim (hpos (congrArg Prod.fst h.symm))

set_option maxRecDepth 30000 in
set_option maxHeartbeats 1000000 in
theorem zero_offset_counts :
    ((ScalarRebase.direct (affine endpointNarrow).intercept 27 0).1,
      (ScalarRebase.direct (affine endpointNarrow).intercept 27 0).2.isSome) = (27, false) ∧
    ((ScalarRebase.direct (affine endpointWide).intercept 25 0).1,
      (ScalarRebase.direct (affine endpointWide).intercept 25 0).2.isSome) = (24, true) := by
  have hn : (affine endpointNarrow).intercept = narrowParameter.value := by
    apply Complex.ext <;> norm_num [affine, Point.mul, scaleZ, endpointNarrow,
      narrowParameter, Parameter.value]
  have hw : (affine endpointWide).intercept = wideParameter.value := by
    apply Complex.ext <;> norm_num [affine, Point.mul, scaleZ, endpointWide, wideParameter,
      Parameter.value, epsilon, grid]
  rw [hn, hw]
  exact ⟨result_correct _ _ false _ (by decide) (by decide +kernel),
    result_correct _ _ true _ (by decide) (by decide +kernel)⟩

def imaginaryParameter : Point := ⟨0, 1 + 32214119 * grid 50⟩

set_option maxRecDepth 30000 in
set_option maxHeartbeats 1000000 in
theorem imaginary_exact_count :
    ((ScalarRebase.direct imaginaryParameter.value 23 0).1,
      (ScalarRebase.direct imaginaryParameter.value 23 0).2.isSome) = (22, true) :=
  result_correct _ _ true _ (by decide) (by decide +kernel)

def boundaryParameter : Point := ⟨1 - grid 26, 0⟩

set_option maxRecDepth 30000 in
set_option maxHeartbeats 1000000 in
theorem boundary_exact_count :
    ((ScalarRebase.direct boundaryParameter.value 2 0).1,
      (ScalarRebase.direct boundaryParameter.value 2 0).2.isSome) = (2, false) :=
  result_correct _ _ false _ (by decide) (by decide +kernel)

/-- Rational evaluator for the same nearest-even operation on a known grid. -/
def roundGrid (x unit : ℚ) : ℚ :=
  let k : ℤ := ⌊x / unit⌋
  let mid : ℚ := k + 1 / 2
  if x / unit < mid ∨ (x / unit = mid ∧ k % 2 = 0)
  then (k : ℚ) * unit else ((k : ℚ) + 1) * unit

theorem roundGrid_value (x unit : ℚ) :
    ((roundGrid x unit : ℚ) : ℝ) = SampleConversion.nearestEven (x : ℝ) (unit : ℝ) := by
  unfold roundGrid SampleConversion.nearestEven
  dsimp only
  simp only [← Rat.cast_div, Rat.floor_cast]
  have hmid : (((⌊x / unit⌋ : ℤ) + (1 / 2 : ℚ) : ℚ) : ℝ) =
      (⌊x / unit⌋ : ℤ) + 1 / 2 := by push_cast; rfl
  simp only [← hmid, Rat.cast_lt, Rat.cast_inj]
  split <;> push_cast <;> rfl

def boundaryCandidate32 : Point := ⟨16777216 * grid 23, 0 * grid 23⟩
def boundaryCandidate64 : Point := ⟨9007199053414401 * grid 52, 0 * grid 52⟩

/-- The grids are the spacings in the binades containing the nonzero square
    and the sum. Zero is exact on either grid. The list covers separate products and both
    choices for contracting one of the products with the sum. -/
def measuredNorms (z : Point) (xGrid yGrid sumGrid : ℚ) : List ℚ :=
  let xx := z.x ^ 2
  let yy := z.y ^ 2
  let xRounded := roundGrid xx xGrid
  let yRounded := roundGrid yy yGrid
  [roundGrid (xRounded + yRounded) sumGrid,
    roundGrid (xx + yRounded) sumGrid,
    roundGrid (xRounded + yy) sumGrid]

def boundaryMeasures32 : List ℚ :=
  measuredNorms boundaryCandidate32 (grid 21) (grid 21) (grid 21)

def boundaryMeasures64 : List ℚ :=
  measuredNorms boundaryCandidate64 (grid 51) (grid 51) (grid 51)

theorem boundary_measurements :
    boundaryMeasures32 = [4, 4, 4] ∧ ∀ m ∈ boundaryMeasures64, m < 4 := by
  constructor
  · decide +kernel
  · simp only [boundaryMeasures64, measuredNorms, List.mem_cons, List.not_mem_nil, or_false]
    intro m h
    rcases h with h | h | h <;> rw [h] <;> decide +kernel

/-- With one accepted update and one attempt left, all three measurements
    select the same count within each format. -/
theorem boundary_counts :
    let committed (m : ℚ) : ℕ := if m < 4 then 2 else 1
    boundaryMeasures32.map committed = [1, 1, 1] ∧
      boundaryMeasures64.map committed = [2, 2, 2] := by
  decide +kernel

set_option maxRecDepth 30000 in
set_option maxHeartbeats 1000000 in
/-- Both candidates represent the same exact orbit endpoint, rounded directly
    on the component grids. This isolates the comparison from earlier steps. -/
theorem boundary_candidate_rounding :
    let z := orbit boundaryParameter.value 2
    SampleConversion.nearestEven z.re (grid 23) = boundaryCandidate32.value.re ∧
    SampleConversion.nearestEven z.im (grid 23) = boundaryCandidate32.value.im ∧
    SampleConversion.nearestEven z.re (grid 52) = boundaryCandidate64.value.re ∧
    SampleConversion.nearestEven z.im (grid 52) = boundaryCandidate64.value.im := by
  dsimp only
  let trace := fixtureTrace boundaryParameter 2 Point.zero false
  let last := lastCandidate trace Point.zero
  let bound := grid 64
  have hchecked : ∃ out, check boundaryParameter 2 trace = .ok out ∧
      (out.count, out.escaped) = (2, false) ∧ out.stateError ≤ bound := by
    have hc : (match check boundaryParameter 2 trace with
        | .ok out => decide ((out.count, out.escaped) = (2, false) ∧ out.stateError ≤ bound)
        | .error _ => false) = true := by decide +kernel
    cases he : check boundaryParameter 2 trace with
    | ok out => exact ⟨out, rfl, of_decide_eq_true (by simpa only [he] using hc)⟩
    | error failure => simp only [he, Bool.false_eq_true] at hc
  obtain ⟨out, hout, hresult, herror⟩ := hchecked
  have hc := checkFrom_state_le boundaryParameter 2 0 Point.zero 0 trace out
    (by simp [orbit]) hout
  have hcount := congrArg Prod.fst hresult
  have hescape := congrArg Prod.snd hresult
  simp only at hcount hescape
  have hbound : norm1 (last.value - orbit boundaryParameter.value 2) ≤ (bound : ℝ) := by
    have hcast : (out.stateError : ℝ) ≤ (bound : ℝ) := by exact_mod_cast herror
    exact (by simpa only [hcount, hescape, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] using hc : _ ≤ _).trans hcast
  have hre : |last.value.re - (orbit boundaryParameter.value 2).re| ≤ (bound : ℝ) :=
    (le_add_of_nonneg_right (abs_nonneg _)).trans hbound
  have him : |last.value.im - (orbit boundaryParameter.value 2).im| ≤ (bound : ℝ) :=
    (le_add_of_nonneg_left (abs_nonneg _)).trans hbound
  have enclosure (x : ℚ) (exact : ℝ) (bits : ℕ) (k : ℤ)
      (hnear : |(x : ℝ) - exact| ≤ (bound : ℝ))
      (hlo : ((k : ℚ) - 1 / 2) * grid bits < x - bound)
      (hhi : x + bound < ((k : ℚ) + 1 / 2) * grid bits) :
      SampleConversion.nearestEven exact (grid bits) = ((k * grid bits : ℚ) : ℝ) := by
    have hlo' : ((k : ℝ) - 1 / 2) * (grid bits : ℝ) < (x : ℝ) - (bound : ℝ) := by
      simpa only [Rat.cast_sub, Rat.cast_mul, Rat.cast_intCast, Rat.cast_div,
        Rat.cast_one, Rat.cast_ofNat] using (Rat.cast_lt (K := ℝ)).mpr hlo
    have hhi' : (x : ℝ) + (bound : ℝ) < ((k : ℝ) + 1 / 2) * (grid bits : ℝ) := by
      simpa only [Rat.cast_add, Rat.cast_mul, Rat.cast_intCast, Rat.cast_div,
        Rat.cast_one, Rat.cast_ofNat] using (Rat.cast_lt (K := ℝ)).mpr hhi
    push_cast
    apply rounds_to_grid _ _ _ (by exact_mod_cast grid_pos bits)
    · linarith only [hlo', (abs_le.mp hnear).2]
    · linarith only [hhi', (abs_le.mp hnear).1]
  exact ⟨enclosure last.x _ 23 16777216 hre (by decide +kernel) (by decide +kernel),
    enclosure last.y _ 23 0 him (by decide +kernel) (by decide +kernel),
    enclosure last.x _ 52 9007199053414401 hre (by decide +kernel) (by decide +kernel),
    enclosure last.y _ 52 0 him (by decide +kernel) (by decide +kernel)⟩

end FractalSharkProofs.ReferenceOrbit.LAv2DisplacementFixture
