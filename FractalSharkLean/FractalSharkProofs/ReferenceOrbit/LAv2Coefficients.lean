module

public import FractalSharkProofs.ReferenceOrbit.ArithmeticEnclosure
public import FractalSharkProofs.ReferenceOrbit.LAv2Handoff

/-! Rounding in the CPU LA v2 coefficient builder, for an already identified orbit span. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv2Coefficients

open LAv2Handoff

/-- Independent allowances for the two coefficients of an entry. -/
structure Budget where
  zError : ℝ
  cError : ℝ

def Budget.Encloses (e : Budget) (stored exact : Coefficients) : Prop :=
  norm1 (stored.zCoeff - exact.zCoeff) ≤ e.zError ∧
    norm1 (stored.cCoeff - exact.cCoeff) ≤ e.cError

/-- `Step` reduces the Z product and the C sum. The C product is the
    represented intermediate that enters the addition of one. -/
structure Step (left : Coefficients) (sample : ℂ) where
  twice : RoundedProduct 2 sample
  zProduct : RoundedProduct twice.value left.zCoeff
  cProduct : RoundedProduct twice.value left.cCoeff
  cSum : RoundedSum cProduct.value 1

def Step.value {left : Coefficients} {sample : ℂ} (s : Step left sample) : Coefficients :=
  ⟨s.zProduct.value, s.cSum.value⟩

noncomputable def Step.bound {left : Coefficients} {sample : ℂ} (s : Step left sample)
    (exact : Coefficients) (e : Budget) : Budget :=
  ⟨s.zProduct.bound exact.zCoeff s.twice.localError e.zError,
    s.cSum.bound (s.cProduct.bound exact.cCoeff s.twice.localError e.cError) 0⟩

theorem Step.bound_le {left exact : Coefficients} {sample : ℂ} (s : Step left sample)
    {e : Budget} (h : e.Encloses left exact) :
    (s.bound exact e).Encloses s.value
      ⟨2 * sample * exact.zCoeff, 2 * sample * exact.cCoeff + 1⟩ :=
  ⟨s.zProduct.bound_le s.twice.error_le h.1,
    s.cSum.bound_le (s.cProduct.bound_le s.twice.error_le h.2) (zero_error 1)⟩

/-- `Composite` reduces both junction products before multiplying either by
    the right-hand Z coefficient. Only the C path adds a right-hand term. -/
structure Composite (left : Coefficients) (junction : ℂ) (right : Coefficients) where
  twice : RoundedProduct 2 junction
  midZ : RoundedProduct twice.value left.zCoeff
  midC : RoundedProduct twice.value left.cCoeff
  finalZ : RoundedProduct midZ.value right.zCoeff
  finalC : RoundedProduct midC.value right.zCoeff
  cSum : RoundedSum finalC.value right.cCoeff

def Composite.value {left right : Coefficients} {junction : ℂ} (s : Composite left junction right) :
    Coefficients := ⟨s.finalZ.value, s.cSum.value⟩

noncomputable def Composite.bound {left right : Coefficients} {junction : ℂ}
    (s : Composite left junction right) (exactLeft exactRight : Coefficients) (el er : Budget) :
    Budget :=
  let ez := s.midZ.bound exactLeft.zCoeff s.twice.localError el.zError
  let ec := s.midC.bound exactLeft.cCoeff s.twice.localError el.cError
  ⟨s.finalZ.bound exactRight.zCoeff ez er.zError,
    s.cSum.bound (s.finalC.bound exactRight.zCoeff ec er.zError) er.cError⟩

theorem Composite.bound_le {left right exactLeft exactRight : Coefficients} {junction : ℂ}
    (s : Composite left junction right) {el er : Budget}
    (hl : el.Encloses left exactLeft) (hr : er.Encloses right exactRight) :
    (s.bound exactLeft exactRight el er).Encloses s.value (exactLeft.composite junction exactRight) :=
  ⟨s.finalZ.bound_le (s.midZ.bound_le s.twice.error_le hl.1) hr.1,
    s.cSum.bound_le (s.finalC.bound_le (s.midC.bound_le s.twice.error_le hl.2) hr.1) hr.2⟩

/-- A row's construction history. The indices describe the supplied span;
    they count iterations after the first, nonlinear Prepare. -/
inductive Build : (ℕ → ℂ) → ℕ → Coefficients → Type
  | seed (sample : ℕ → ℂ) : Build sample 0 ⟨1, 1⟩
  | extend {sample : ℕ → ℂ} {tail : ℕ} {left : Coefficients}
      (previous : Build sample tail left) (op : Step left (sample (tail + 1))) :
      Build sample (tail + 1) op.value
  | join {sample : ℕ → ℂ} {l r : ℕ} {left right : Coefficients}
      (a : Build sample l left) (b : Build (fun k => sample (l + 1 + k)) r right)
      (op : Composite left (sample (l + 1)) right) : Build sample (l + 1 + r) op.value

noncomputable def Build.bound {sample : ℕ → ℂ} {tail : ℕ} {stored : Coefficients} :
    Build sample tail stored → Budget
  | .seed _ => ⟨0, 0⟩
  | .extend (tail := k) previous op => op.bound (coefficients sample k) previous.bound
  | .join (l := l) (r := r) a b op =>
      op.bound (coefficients sample l) (coefficients (fun k => sample (l + 1 + k)) r) a.bound b.bound

theorem Build.bound_le {sample : ℕ → ℂ} {tail : ℕ} {stored : Coefficients}
    (build : Build sample tail stored) : build.bound.Encloses stored (coefficients sample tail) := by
  induction build with
  | seed => exact ⟨zero_error 1, zero_error 1⟩
  | extend previous op ih => exact op.bound_le ih
  | join a b op ihA ihB =>
    rw [coefficients_composite]
    exact op.bound_le ihA ihB

/-- Supply the two coefficient witnesses used by a runtime block directly
    from the row's build, with the same samples used for evaluation. -/
theorem block_coefficients_le {p : ScalarRebase.Prefix} {s : ScalarRebase.State p} {row : Row}
    (build : Build (spanSample p s.cursor) row.tail row.stored) :
    norm1 (row.stored.zCoeff - (coefficients (spanSample p s.cursor) row.tail).zCoeff) ≤
        build.bound.zError ∧
      norm1 (row.stored.cCoeff - (coefficients (spanSample p s.cursor) row.tail).cCoeff) ≤
        build.bound.cError :=
  build.bound_le

end FractalSharkProofs.ReferenceOrbit.LAv2Coefficients
