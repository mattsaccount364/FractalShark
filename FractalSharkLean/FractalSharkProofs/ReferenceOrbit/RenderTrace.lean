module

public import FractalSharkProofs.ReferenceOrbit.Escape
public import FractalSharkProofs.ReferenceOrbit.PrecisionEstimate.Enclosure
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Executable bounds on a finite sequence of rational render observations.
    A skipped iterate can be represented by a surrogate chosen by the caller.
    The checker charges its actual quadratic residual, including the jump back
    to the observed endpoint, before deciding the original bailout branch. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.RenderTrace

open PrecisionEstimate

abbrev Point := Parameter

def Point.zero : Point := ⟨0, 0⟩

def Point.add (a b : Point) : Point := ⟨a.x + b.x, a.y + b.y⟩
def Point.sub (a b : Point) : Point := ⟨a.x - b.x, a.y - b.y⟩
def Point.mul (a b : Point) : Point := ⟨a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x⟩
def Point.square (v : Point) : Point := v.mul v
def Point.twice (v : Point) : Point := ⟨2 * v.x, 2 * v.y⟩
def Point.normSq (v : Point) : ℚ := v.x * v.x + v.y * v.y

@[simp] theorem Point.zero_value : Point.zero.value = 0 := by
  apply Complex.ext <;> simp [Point.zero, Parameter.value]

@[simp] theorem Point.add_value (a b : Point) : (a.add b).value = a.value + b.value := by
  apply Complex.ext <;> simp [Point.add, Parameter.value]

@[simp] theorem Point.sub_value (a b : Point) : (a.sub b).value = a.value - b.value := by
  apply Complex.ext <;> simp [Point.sub, Parameter.value]

@[simp] theorem Point.mul_value (a b : Point) : (a.mul b).value = a.value * b.value := by
  apply Complex.ext <;> simp [Point.mul, Parameter.value, Complex.mul_re, Complex.mul_im]

@[simp] theorem Point.square_value (a : Point) : a.square.value = a.value ^ 2 := by
  rw [Point.square, Point.mul_value, pow_two]

@[simp] theorem Point.normSq_value (a : Point) : (a.normSq : ℝ) = Complex.normSq a.value := by
  simp [Point.normSq, Parameter.value, Complex.normSq_apply]

structure Observation where
  candidate : Point
  /-- A virtual iterate is never an observed native escape test. -/
  measured : Option ℚ
  escaped : Bool

structure Outcome where
  count : ℕ
  escaped : Bool
  stateError : ℚ
  deriving Repr

inductive Failure where
  | invalid (iteration : ℕ)
  | inconclusive (iteration : ℕ)
  deriving Repr

def boundBits : ℕ := 256

def nextBound (c previous next : Point) (incoming : ℚ) : ℚ :=
  up boundBits ((2 * previous.magnitude + incoming) * incoming +
    (next.sub (previous.square.add c)).magnitude)

theorem nextBound_le (c previous next : Point) (incoming : ℚ) (n : ℕ)
    (hin : norm1 (previous.value - orbit c.value n) ≤ incoming) :
    norm1 (next.value - orbit c.value (n + 1)) ≤ nextBound c previous next incoming := by
  have hloc : norm1 (next.value - (previous.value ^ 2 + c.value)) ≤
      ((next.sub (previous.square.add c)).magnitude : ℝ) := by
    simp only [Parameter.magnitude_eq, Point.sub_value, Point.add_value, Point.square_value, le_refl]
  rw [orbit]
  have h := propagate_error c.value c.value next.value previous.value (orbit c.value n)
    _ _ hin hloc
  simp only [sub_self, norm1_zero, add_zero] at h
  apply h.trans
  have hu : (((2 * previous.magnitude + incoming) * incoming +
      (next.sub (previous.square.add c)).magnitude : ℚ) : ℝ) ≤ nextBound c previous next incoming := by
    exact_mod_cast le_up boundBits ((2 * previous.magnitude + incoming) * incoming +
      (next.sub (previous.square.add c)).magnitude)
  simpa only [Rat.cast_add, Rat.cast_mul, Rat.cast_ofNat, Parameter.magnitude_eq] using hu

def comparisonCenter (v : Observation) : ℚ := v.measured.getD v.candidate.normSq

def uncertainty (v : Observation) (bound : ℚ) : ℚ :=
  (2 * v.candidate.magnitude + bound) * bound + |comparisonCenter v - v.candidate.normSq|

theorem comparison_error (v : Observation) {target : ℂ} {bound : ℚ}
    (h : norm1 (v.candidate.value - target) ≤ bound) :
    |(comparisonCenter v : ℝ) - Complex.normSq target| ≤ uncertainty v bound := by
  have hm : |(comparisonCenter v : ℝ) - Complex.normSq v.candidate.value| ≤
      ((|comparisonCenter v - v.candidate.normSq| : ℚ) : ℝ) := by
    simp only [Rat.cast_abs, Rat.cast_sub, Point.normSq_value, le_refl]
  apply (Escape.comparison_error _ _ h hm).trans
  simp only [Escape.uncertainty, uncertainty, Rat.cast_add, Rat.cast_sub, Rat.cast_mul, Rat.cast_abs,
    Rat.cast_ofNat, Parameter.magnitude_eq]
  have hn : ‖v.candidate.value‖ ≤ norm1 v.candidate.value :=
    Complex.norm_le_abs_re_add_abs_im v.candidate.value
  have hb := (norm1_nonneg _).trans h
  have hc := mul_le_mul_of_nonneg_right (show 2 * ‖v.candidate.value‖ + (bound : ℝ) ≤
      2 * norm1 v.candidate.value + (bound : ℝ) by linarith only [hn]) hb
  exact add_le_add hc (le_refl _)

def agreesWithMeasurement (v : Observation) : Bool :=
  match v.measured with
  | none => !v.escaped
  | some observed => v.escaped == decide (256 < observed)

/-- Fuel counts original iterations, including virtual iterations within
    AT, LA, and BLA returns. The attempted escaping iterate is not committed. -/
def checkFrom (c : Point) : ℕ → ℕ → Point → ℚ → List Observation → Except Failure Outcome
  | 0, n, _, incoming, [] => .ok ⟨n, false, incoming⟩
  | fuel + 1, n, previous, incoming, v :: rest =>
    let e := nextBound c previous v.candidate incoming
    let m := comparisonCenter v
    let u := uncertainty v e
    if !agreesWithMeasurement v then .error (.invalid n)
    else if v.escaped then
      if !rest.isEmpty then .error (.invalid n)
      else if 256 < m - u then .ok ⟨n, true, e⟩ else .error (.inconclusive n)
    else if m + u ≤ 256 then checkFrom c fuel (n + 1) v.candidate e rest
    else .error (.inconclusive n)
  | _, n, _, _, _ => .error (.invalid n)

theorem checkFrom_correct (c : Point) (fuel n : ℕ) (previous : Point) (incoming : ℚ)
    (trace : List Observation) (out : Outcome)
    (hin : norm1 (previous.value - orbit c.value n) ≤ incoming)
    (checked : checkFrom c fuel n previous incoming trace = .ok out) :
    (out.count, out.escaped) = ((ScalarRebase.direct c.value fuel n).1,
      (ScalarRebase.direct c.value fuel n).2.isSome) := by
  induction fuel generalizing n previous incoming trace with
  | zero =>
    cases trace with
    | nil =>
      have h : (⟨n, false, incoming⟩ : Outcome) = out := Except.ok.inj checked
      subst out
      rfl
    | cons v vs => cases checked
  | succ fuel ih =>
    cases trace with
    | nil => cases checked
    | cons v rest =>
      let e := nextBound c previous v.candidate incoming
      let m := comparisonCenter v
      let u := uncertainty v e
      have he := nextBound_le c previous v.candidate incoming n hin
      have hu := comparison_error v he
      change (if !agreesWithMeasurement v then .error (.invalid n)
        else if v.escaped then
          if !rest.isEmpty then .error (.invalid n)
          else if 256 < m - u then .ok ⟨n, true, e⟩ else .error (.inconclusive n)
        else if m + u ≤ 256 then checkFrom c fuel (n + 1) v.candidate e rest
        else .error (.inconclusive n)) = .ok out at checked
      split at checked
      · cases checked
      · by_cases hb : v.escaped = true
        · rw [ite_eq_left hb] at checked
          split at checked
          · cases checked
          · split at checked
            · rename_i hlower
              have h : (⟨n, true, e⟩ : Outcome) = out := Except.ok.inj checked
              subst out
              have hex := (Escape.escape_of_lower hu (by exact_mod_cast hlower)).2
              simp only [ScalarRebase.direct, ite_eq_left hex, Option.isSome_some]
            · cases checked
        · rw [ite_eq_right hb] at checked
          split at checked
          · rename_i hupper
            have hcontinue := (Escape.continue_of_upper hu (by exact_mod_cast hupper)).2
            simp only [ScalarRebase.direct, ite_eq_right (not_lt_of_ge hcontinue)]
            exact ih (n + 1) v.candidate e rest he checked
          · cases checked

def check (c : Point) (limit : ℕ) (trace : List Observation) : Except Failure Outcome :=
  checkFrom c limit 0 Point.zero 0 trace

def lastCandidate : List Observation → Point → Point
  | [], current => current
  | v :: rest, _ => lastCandidate rest v.candidate

theorem checkFrom_state_le (c : Point) (fuel n : ℕ) (previous : Point) (incoming : ℚ)
    (trace : List Observation) (out : Outcome)
    (hin : norm1 (previous.value - orbit c.value n) ≤ incoming)
    (checked : checkFrom c fuel n previous incoming trace = .ok out) :
    norm1 ((lastCandidate trace previous).value -
      orbit c.value (out.count + if out.escaped then 1 else 0)) ≤ out.stateError := by
  induction fuel generalizing n previous incoming trace with
  | zero =>
    cases trace with
    | nil =>
      have h : (⟨n, false, incoming⟩ : Outcome) = out := Except.ok.inj checked
      subst out
      simpa [lastCandidate] using hin
    | cons v vs => cases checked
  | succ fuel ih =>
    cases trace with
    | nil => cases checked
    | cons v rest =>
      have he := nextBound_le c previous v.candidate incoming n hin
      simp only [checkFrom] at checked
      split at checked
      · cases checked
      · split at checked
        · split at checked
          · cases checked
          · rename_i hrest
            have hr : rest = [] := by cases rest <;> simp_all
            split at checked
            · have h : (⟨n, true, nextBound c previous v.candidate incoming⟩ : Outcome) = out :=
                Except.ok.inj checked
              subst out
              simpa [hr, lastCandidate] using he
            · cases checked
        · split at checked
          · exact ih (n + 1) v.candidate _ rest he checked
          · cases checked

theorem check_correct (c : Point) (limit : ℕ) (trace : List Observation) (out : Outcome)
    (h : check c limit trace = .ok out) :
    (out.count, out.escaped) = ((ScalarRebase.direct c.value limit 0).1,
      (ScalarRebase.direct c.value limit 0).2.isSome) :=
  checkFrom_correct c limit 0 Point.zero 0 trace out (by simp [orbit]) h

end FractalSharkProofs.ReferenceOrbit.RenderTrace
