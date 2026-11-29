module

public import FractalSharkProofs.ReferenceOrbit.SingleThreaded.Schedule
public import FractalSharkProofs.ReferenceOrbit.MT3.Precision
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The exact fused expressions, one truncation per output component,
and comparison with the observed MPIR prefixes. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU

def fusedOrbit (c z : ℂ) : ℂ :=
  ⟨(z.re + z.im) * (z.re - z.im) + c.re, 2 * z.re * z.im + c.im⟩

theorem fusedOrbit_eq (c z : ℂ) : fusedOrbit c z = z ^ 2 + c := by
  apply Complex.ext <;>
    simp only [fusedOrbit, pow_two, Complex.add_re, Complex.add_im, Complex.mul_re,
      Complex.mul_im] <;> ring

theorem orbit_conjugate (c : ℂ) (n : ℕ) : orbit (star c) n = star (orbit c n) := by
  induction n with
  | zero => simp [orbit]
  | succ n ih =>
    change orbit (star c) n ^ 2 + star c = star (orbit c n ^ 2 + c)
    rw [ih, star_add, star_pow]

/-- Exact cancellation precedes storage even when the small residue lies
far below the scale of both input components. -/
theorem fused_cancellation (tiny : ℝ) :
    (fusedOrbit ⟨-2 * tiny, 0⟩ ⟨1, 1 - tiny⟩).re = -(tiny ^ 2) := by
  simp only [fusedOrbit]
  ring

def fusedDerivative (z d : ℂ) : ℂ :=
  let p₁ := z.re * d.re
  let p₂ := z.im * d.im
  let p₃ := (z.re + z.im) * (d.re + d.im)
  ⟨2 * (p₁ - p₂) + 1, 2 * (p₃ - p₁ - p₂)⟩

theorem fusedDerivative_eq (z d : ℂ) : fusedDerivative z d = 2 * (z * d) + 1 := by
  apply Complex.ext <;>
    simp [fusedDerivative, Complex.mul_re, Complex.mul_im]
  ring

/-- Grid units are determined by each exact output's leading bit. Keeping
them explicit also describes an exactly representable result at any scale. -/
structure OutputGrid where
  re : ℝ
  im : ℝ
  re_pos : 0 < re
  im_pos : 0 < im

noncomputable def OutputGrid.store (g : OutputGrid) (z : ℂ) : ℂ :=
  ⟨MPIR.truncate z.re g.re, MPIR.truncate z.im g.im⟩

theorem OutputGrid.store_error (g : OutputGrid) (z : ℂ) :
    norm1 (g.store z - z) ≤ g.re + g.im := by
  exact add_le_add (MPIR.truncate_bounds z.re g.re_pos).2
    (MPIR.truncate_bounds z.im g.im_pos).2

noncomputable def renderedOrbit (working : ℂ) (grids : ℕ → OutputGrid) : ℕ → ℂ
  | 0 => 0
  | 1 => working
  | n + 2 => (grids (n + 1)).store (fusedOrbit working (renderedOrbit working grids (n + 1)))

noncomputable def referenceBudget (target working : ℂ) (grids : ℕ → OutputGrid) (n : ℕ) : ℝ :=
  prefixBound target working (renderedOrbit working grids) (fun i => (grids i).re + (grids i).im) n

theorem rendered_prefix (target working : ℂ) (grids : ℕ → OutputGrid) (n : ℕ) :
    norm1 (renderedOrbit working grids n - orbit target n) ≤ referenceBudget target working grids n := by
  apply prefixBound_correct target working _ _ n rfl rfl _ n (Nat.le_refl n)
  intro i hi _
  cases i with
  | zero => omega
  | succ i =>
    rw [renderedOrbit, ← fusedOrbit_eq]
    exact (grids (i + 1)).store_error _

theorem difference_le {x y common : ℂ} {ex ey : ℝ}
    (hx : norm1 (x - common) ≤ ex) (hy : norm1 (y - common) ≤ ey) :
    norm1 (x - y) ≤ ex + ey := by
  have he : x - y = (x - common) + -(y - common) := by ring
  rw [he]
  refine (norm1_add_le _ _).trans (add_le_add hx ?_)
  have hneg : norm1 (-(y - common)) = norm1 (y - common) := by simp only
    [norm1, Complex.neg_re, Complex.neg_im, abs_neg]
  rwa [hneg]

theorem agrees_with_st {p : MPIR.Precision} (mode : PeriodicityMode) (checks : ShadowChecks)
    (limit : ℕ) (target working : ℂ) (grids : ℕ → OutputGrid)
    (cpuParameter : State p) (cpu : ℕ → State p)
    (hzero : (cpu 0).value = 0)
    (hx : MPIR.Set p cpuParameter.x.val (cpu 1).x.val)
    (hy : MPIR.Set p cpuParameter.y.val (cpu 1).y.val)
    (hsteps : ∀ i, 1 ≤ i → i < (run .singleThreaded mode checks limit).coherentThrough .singleThreaded →
      SingleThreaded.Step cpuParameter (cpu i) (cpu (i + 1)))
    {n : ℕ} (hn : n ∈ (run .singleThreaded mode checks limit).samples .singleThreaded) :
    norm1 (renderedOrbit working grids n - (cpu n).value) ≤ referenceBudget target working grids n +
      SingleThreaded.errorBound p target cpuParameter.value (fun i => (cpu i).value) n :=
  difference_le (rendered_prefix target working grids n)
    (SingleThreaded.error_at_observed mode checks limit target cpuParameter cpu hzero hx hy hsteps hn)

theorem agrees_with_mt3 {p : MPIR.Precision} (mode : PeriodicityMode) (checks : ShadowChecks)
    (limit : ℕ) (target working : ℂ) (grids : ℕ → OutputGrid)
    (cpuParameter : State p) (cpu : ℕ → State p)
    (hzero : (cpu 0).value = 0)
    (hx : MPIR.Set p cpuParameter.x.val (cpu 1).x.val)
    (hy : MPIR.Set p cpuParameter.y.val (cpu 1).y.val)
    (hsteps : ∀ i, 1 ≤ i → i < (run .mt3 mode checks limit).coherentThrough .mt3 →
      MT3.Step i cpuParameter (cpu i) (cpu (i + 1)))
    {n : ℕ} (hn : n ∈ (run .mt3 mode checks limit).samples .mt3) :
    norm1 (renderedOrbit working grids n - (cpu n).value) ≤ referenceBudget target working grids n +
      MT3.errorBound p target cpuParameter.value (fun i => (cpu i).value) n :=
  difference_le (rendered_prefix target working grids n)
    (MT3.error_at_observed mode checks limit target cpuParameter cpu hzero hx hy hsteps hn)

/-- A storage error and a publication error are independent contributions to
the difference measured by a consumer. -/
theorem delivered_error {delivered internal exact : ℂ} {conversion computation : ℝ}
    (hconvert : norm1 (delivered - internal) ≤ conversion)
    (hcompute : norm1 (internal - exact) ≤ computation) :
    norm1 (delivered - exact) ≤ conversion + computation := by
  have he : delivered - exact = (delivered - internal) + (internal - exact) := by ring
  rw [he]
  exact (norm1_add_le _ _).trans (add_le_add hconvert hcompute)

theorem delivered_residual {here next rawHere rawNext working anchor : ℂ}
    {hereError nextError stepError parameterError : ℝ}
    (hh : norm1 (here - rawHere) ≤ hereError)
    (hn : norm1 (next - rawNext) ≤ nextError)
    (hs : norm1 (rawNext - (rawHere ^ 2 + working)) ≤ stepError)
    (hp : norm1 (working - anchor) ≤ parameterError) :
    norm1 (next - (here ^ 2 + anchor)) ≤ nextError + stepError +
      (2 * norm1 here + hereError) * hereError + parameterError := by
  have hlinear : 2 * norm1 here + norm1 (here - rawHere) ≤ 2 * norm1 here + hereError := by
    linarith only [hh]
  have hnonneg : 0 ≤ 2 * norm1 here + hereError := by
    linarith only [norm1_nonneg here, norm1_nonneg (here - rawHere), hh]
  have hsq := (sq_error here rawHere).trans (mul_le_mul hlinear hh (norm1_nonneg _) hnonneg)
  have he : next - (here ^ 2 + anchor) =
      (next - rawNext) + (rawNext - (rawHere ^ 2 + working)) +
        -(here ^ 2 - rawHere ^ 2) + (working - anchor) := by ring
  rw [he]
  have h := norm1_add_le ((next - rawNext) + (rawNext - (rawHere ^ 2 + working)) +
      -(here ^ 2 - rawHere ^ 2)) (working - anchor)
  have h' := norm1_add_le ((next - rawNext) + (rawNext - (rawHere ^ 2 + working)))
    (-(here ^ 2 - rawHere ^ 2))
  have hneg : norm1 (-(here ^ 2 - rawHere ^ 2)) = norm1 (here ^ 2 - rawHere ^ 2) := by
    simp only [norm1, Complex.neg_re, Complex.neg_im, abs_neg]
  rw [hneg] at h'
  have h'' := norm1_add_le (next - rawNext) (rawNext - (rawHere ^ 2 + working))
  linarith only [h, h', h'', hsq, hh, hn, hs, hp]

end FractalSharkProofs.ReferenceOrbit.GPU
