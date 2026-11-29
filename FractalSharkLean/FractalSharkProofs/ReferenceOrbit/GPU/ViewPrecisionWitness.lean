module

public import FractalSharkProofs.ReferenceOrbit.GPU.ScalarCycle
public import FractalSharkProofs.ReferenceOrbit.GPU.NativeLAv2
public import FractalSharkProofs.ReferenceOrbit.LAv2DisplacementFixture
import Mathlib.Tactic.Ring

/-! Compact native observations for the two precision-sensitive views.
    Lean checks the observations as data. The GPU run supplies their
    correspondence to the named pixels and compiled arithmetic. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.ViewPrecisionWitness

open PrecisionEstimate RenderTrace LAv2Displacement

/-- The captured HDR components were scaled to finite binary64 values before
    copying their bits. Decode those finite words as exact dyadics. -/
def finiteBinary64 (word : ℕ) : ℚ :=
  let exponent : ℕ := word / 2 ^ 52 % 2048
  let fraction : ℕ := word % 2 ^ 52
  let mantissa : ℚ := if exponent = 0 then fraction else 2 ^ 52 + fraction
  let scale : ℤ := if exponent = 0 then -1074 else (exponent : ℤ) - 1075
  let magnitude := mantissa * (2 : ℚ) ^ scale
  if word < 2 ^ 63 then magnitude else -magnitude

def dyadicPair (x y : ℕ) : Point := ⟨finiteBinary64 x, finiteBinary64 y⟩

structure AtSample where
  x : ℤ
  y : ℤ
  referenceSize : ℕ
  active : Bool
  length : ℕ
  offset : Point
  pitch : Point
  intercept : Point
  slope : Point
  parameter : Point

def AtSample.map (sample : AtSample) : Affine :=
  ⟨sample.intercept.value, sample.slope.value⟩

def quotient (z w : Point) : Point :=
  ⟨(z.x * w.x + z.y * w.y) / w.normSq, (z.y * w.x - z.x * w.y) / w.normSq⟩

private theorem quotient_value (z w : Point) : (quotient z w).value = z.value / w.value := by
  apply Complex.ext <;>
    simp only [quotient, Parameter.value, Point.normSq, Rat.cast_add, Rat.cast_inv,
      Rat.cast_sub, Rat.cast_mul, div_eq_mul_inv, Complex.mul_re, Complex.mul_im,
      Complex.inv_re, Complex.inv_im, Complex.normSq_apply] <;> ring

def interceptDifference (narrow wide : AtSample) : Point := wide.intercept.sub narrow.intercept

def slopeContribution (narrow wide : AtSample) : Point :=
  (wide.slope.sub narrow.slope).mul wide.offset

def screenPrediction (narrow wide : AtSample) : ℚ × ℚ :=
  let delta := quotient ((interceptDifference narrow wide).add (slopeContribution narrow wide))
    narrow.slope
  (delta.x / wide.pitch.x, -delta.y / wide.pitch.y)

theorem screenPrediction_eq (narrow wide : AtSample) :
    let prediction := screenPrediction narrow wide
    screenShift wide.pitch.x wide.pitch.y (displacement narrow.map wide.map wide.offset.value) =
      ((prediction.1 : ℝ), (prediction.2 : ℝ)) := by
  let numerator := (interceptDifference narrow wide).add (slopeContribution narrow wide)
  have h : (quotient numerator narrow.slope).value =
      displacement narrow.map wide.map wide.offset.value := by
    rw [quotient_value]
    simp only [numerator, interceptDifference, slopeContribution, Point.add_value,
      Point.mul_value, Point.sub_value, AtSample.map, displacement]
  rw [← h]
  simp only [screenPrediction, screenShift, numerator, Parameter.value, Rat.cast_div, Rat.cast_neg]

/-- The native AT map gives the observed signed translation, and evaluating
    float at that translated sample moves its native parameter closer to
    the double parameter. The intercept term is larger than the slope term. -/
def ConfirmsAtShift (narrow wide shifted : AtSample) : Prop :=
  narrow.active = true ∧ wide.active = true ∧ shifted.active = true ∧
  narrow.x = wide.x ∧ narrow.y = wide.y ∧ shifted.x = wide.x + 30 ∧ shifted.y = wide.y - 2 ∧
  narrow.referenceSize = wide.referenceSize ∧ wide.referenceSize = shifted.referenceSize ∧
  0 < narrow.length ∧ narrow.length = wide.length ∧ wide.length = shifted.length ∧
  0 < narrow.slope.normSq ∧ 0 < wide.pitch.x ∧ 0 < wide.pitch.y ∧
  let prediction := screenPrediction narrow wide
  29 ≤ prediction.1 ∧ prediction.1 ≤ 31 ∧ -3 ≤ prediction.2 ∧ prediction.2 ≤ -1 ∧
  (slopeContribution narrow wide).normSq < (interceptDifference narrow wide).normSq ∧
  (shifted.parameter.sub wide.parameter).normSq < (narrow.parameter.sub wide.parameter).normSq

-- The View 28 Release capture used ST with periodicity at 768 × 320 and
-- AA1. All nine probes installed the same return length. The saved masks
-- shift 30 pixels right and 2 up. At the three center-row positions the
-- exact stored maps predict about 29.99957 right and 1.80505 up. The
-- measured GPU parameters also become closer after that integer shift.
def view28Float (x y : ℤ) (ox oy qx qy : ℕ) : AtSample :=
  ⟨x, y, 898521, true, 16045, dyadicPair ox oy,
    dyadicPair 3818856985151930368 3818856985151930368,
    dyadicPair 13826301845326266368 4604202693970362368,
    dyadicPair 5288106368551616512 5287235368511340544, dyadicPair qx qy⟩

def view28Double (x y : ℤ) (ox oy qx qy : ℕ) : AtSample :=
  ⟨x, y, 898521, true, 16045, dyadicPair ox oy,
    dyadicPair 3818856985100920821 3818856985100920821,
    dyadicPair 13826301827439778300 4604202710892972706,
    dyadicPair 5288106403354409398 5287235341127475489, dyadicPair qx qy⟩

set_option maxRecDepth 30000 in
set_option maxHeartbeats 1000000 in
theorem view28_at_shift :
    ConfirmsAtShift
      (view28Float 383 160 13042229082673119232 0 13826301845863137280 4604202693433491456)
      (view28Double 383 160 13042229021955696128 0 13826301828067675235 4604202710366660688)
      (view28Float 413 158 3840548889815941120 3823360576726237184 13826301828146397184 4604202710613360640) ∧
    ConfirmsAtShift
      (view28Float 384 160 0 0 13826301845326266368 4604202693970362368)
      (view28Double 384 160 3620894100405878784 0 13826301827439778300 4604202710892972706)
      (view28Float 414 158 3840824257349156864 3823360576726237184 13826301827609526272 4604202711150231552) ∧
    ConfirmsAtShift
      (view28Float 385 160 3818857045818343424 0 13826301844789395456 4604202694507233280)
      (view28Double 385 160 3818856985100921344 0 13826301826811881365 4604202711419284724)
      (view28Float 415 158 3841099616292438016 3823360576726237184 13826301827072655360 4604202711687102464) := by
  refine ⟨?_, ?_, ?_⟩ <;> unfold ConfirmsAtShift <;> decide +kernel

structure ScalarSample where
  x : ℕ
  y : ℕ
  atAvailable : Bool
  atTaken : Bool
  handoff : ℕ
  completed : ℕ
  referenceSize : ℕ
  beforeGuard : ℕ
  candidateCursor : ℕ
  accepted : Bool
  offsetWords : ℕ × ℕ
  normWord : ℕ

def ScalarSample.norm (s : ScalarSample) : ℚ := finiteBinary64 s.normWord

def isFiniteBinary64 (word : ℕ) : Prop := word < 2 ^ 64 ∧ word / 2 ^ 52 % 2048 < 2047

/-- The terminal guard sees the candidate after reading the next reference
    sample. Only an accepted candidate increments the completed count. -/
def ScalarSample.Valid (s : ScalarSample) (cap : ℕ) : Prop :=
  s.x < 200 ∧ s.y < 200 ∧ s.atAvailable = false ∧ s.atTaken = false ∧
  s.handoff ≤ s.beforeGuard ∧ s.beforeGuard < cap ∧
  0 < s.candidateCursor ∧ s.candidateCursor < s.referenceSize ∧
  isFiniteBinary64 s.offsetWords.1 ∧ isFiniteBinary64 s.offsetWords.2 ∧
  isFiniteBinary64 s.normWord ∧ 0 ≤ s.norm ∧
  s.accepted = decide (s.norm ≤ 256) ∧
  s.completed = s.beforeGuard + (if s.accepted then 1 else 0)

def view26Cap : ℕ := 500000000

-- View 26 at 200 × 200, AA1, ST with periodicity, on the plain CUDA LA v2
-- paths. The probe uses the original raster transform for pixel (97,78).
-- The binary32 operands were widened exactly on readback. The binary64
-- words encode the offsets and the measured terminal squared norm.
def view26Float : ScalarSample :=
  ⟨97, 78, false, false, 4505476, 500000000, 4506952, 499999999, 4261114, true,
    (13544081028217307136, 4333698078419714048), 4560629890512060416⟩

def view26Double : ScalarSample :=
  ⟨97, 78, false, false, 4505476, 27043345, 4506952, 27043345, 4, false,
    (13544081029194889637, 4333698078778960432), 4658801196418720191⟩

/-- The native capture supplies the execution up to each terminal guard.
    Lean checks that the captured binary32 candidate was accepted and filled
    the remaining budget, and that the binary64 candidate escaped before
    the cap. The capture leaves the preceding recurrence and the first
    divergent instruction unspecified. -/
theorem view26_cap_escape :
    view26Float.Valid view26Cap ∧ view26Double.Valid view26Cap ∧
    view26Float.x = view26Double.x ∧ view26Float.y = view26Double.y ∧
    view26Float.referenceSize = view26Double.referenceSize ∧
    view26Float.handoff = view26Double.handoff ∧
    view26Float.norm ≤ 256 ∧ view26Float.completed = view26Cap ∧
    256 < view26Double.norm ∧ view26Double.completed < view26Cap := by
  unfold ScalarSample.Valid isFiniteBinary64
  decide +kernel

theorem view26_channel_counts (palette : ℕ → ℕ) :
    NativeLAv2.channel view26Cap view26Float.completed palette = 0 ∧
    NativeLAv2.channel view26Cap view26Double.completed palette = palette view26Double.completed :=
  ⟨NativeLAv2.capped_channel_black _ _ _ (by decide +kernel),
    NativeLAv2.escaped_channel_eq _ _ _ (by decide +kernel)⟩

end FractalSharkProofs.ReferenceOrbit.GPU.ViewPrecisionWitness
