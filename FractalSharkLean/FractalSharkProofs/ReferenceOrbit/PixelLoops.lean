module
public import FractalSharkProofs.ReferenceOrbit.IterationBuffer
public import FractalSharkProofs.ReferenceOrbit.ScaledPerturbation
public import FractalSharkProofs.ReferenceOrbit.BLAv1

/-! Scalar and block steps consume physical fuel independently of the reference
cursor. Evidence is local to the steps taken, including rejected jumps. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit
open ScalarRebase FullIteration GPU
noncomputable section
variable {p : Prefix} {anchor c dc : ℂ}

namespace BLAv1

-- Read precisely the window starting at the incoming cursor. The value of
-- the total extension outside the window is immaterial by JumpFits.
def window (s : ScalarRebase.State p) (j : ℕ) : ℂ :=
  if h : s.cursor.val + j ≤ p.last then p.sample ⟨_,Nat.lt_succ_of_le h⟩ else 0

def allowance (ref : Residual p anchor) (s : ScalarRebase.State p) (j : ℕ) :=
  if h : s.cursor.val + j < p.last then ref.bound ⟨_,h⟩ else 0

theorem window_valid (ref : Residual p anchor) (s : ScalarRebase.State p) {l : ℕ}
    (fit : s.cursor.val + l ≤ p.last) (j : ℕ) (hj : j < l) :
    norm1 (LAv2Handoff.referenceResidual (window s) anchor j) ≤ allowance ref s j := by
  have h : s.cursor.val + j < p.last := by omega
  unfold LAv2Handoff.referenceResidual window allowance
  rw [dite_eq_left (show s.cursor.val + (j+1) ≤ p.last by omega),dite_eq_left h.le,dite_eq_left h]
  exact ref.valid ⟨_,h⟩

-- The lookup callback returns only a fitting, accepted jump. A failed fit
-- or failed endpoint is none and the scalar transition uses the old state.
structure Jump (s : ScalarRebase.State p) (fuel : ℕ) where
  length : ℕ
  fits : JumpFits s.cursor.val s.iteration length p.last (s.iteration + fuel)
  next : ScalarRebase.State p
  cost : next.iteration = s.iteration + length
  measured : ℝ
  accepted : measured < 4
  cursor : next.cursor.val = 0 ∨ next.cursor.val = s.cursor.val + length

def jumpError (ref : Residual p anchor) (dc c : ℂ) (s : ScalarRebase.State p)
    (e : ℝ) (l : ℕ) := bound (window s) anchor s.delta dc c (allowance ref s) e l

-- A trace is indexed by its computed result. A reset is represented by
-- next.cursor = 0. Evaluation charges also cover rounding on the reset.
inductive Run (ref : Residual p anchor) (a : Arithmetic) (dc c : ℂ)
    (lookup : ∀ s : ScalarRebase.State p, ∀ n, Option (Jump s n)) :
    ℕ → ScalarRebase.State p → ℝ → ℕ × Bool → Prop
  | done (s e) : Run ref a dc c lookup 0 s e (s.iteration,false)
  | escape {n s e} (miss : lookup s (n+1) = none) (mu : ℝ)
      (measure : |a.normSq (evaluated a dc s) - Complex.normSq (evaluated a dc s)| ≤ mu)
      (stop : 4 ≤ a.normSq (evaluated a dc s) - Escape.uncertainty (evaluated a dc s)
        ((scalarBudget ref a dc).beforeReconstruct c s e + (scalarBudget ref a dc).reconstruct s) mu) :
      Run ref a dc c lookup (n+1) s e (s.iteration,true)
  | scalar {n s e out} (miss : lookup s (n+1) = none) (mu : ℝ)
      (measure : |a.normSq (evaluated a dc s) - Complex.normSq (evaluated a dc s)| ≤ mu)
      (go : a.normSq (evaluated a dc s) + Escape.uncertainty (evaluated a dc s)
        ((scalarBudget ref a dc).beforeReconstruct c s e + (scalarBudget ref a dc).reconstruct s) mu < 4)
      (rest : Run ref a dc c lookup n (commit a dc s) ((scalarBudget ref a dc).carried c s e) out) :
      Run ref a dc c lookup (n+1) s e out
  | jump {n s e out} (j : Jump s n) (hit : lookup s n = some j) (ev : ℝ)
      (localCost : norm1 (j.next.value - value (window s) s.delta dc j.length) ≤ ev)
      (inside : ∀ k, 0 < k → k ≤ j.length →
        ‖value (window s) s.delta dc k‖ + jumpError ref dc c s e k < 2)
      (rest : Run ref a dc c lookup (n-j.length) j.next
        (ev + jumpError ref dc c s e j.length) out) :
      Run ref a dc c lookup n s e out

theorem Run.correct {ref : Residual p anchor} {a : Arithmetic} {lookup n s e out}
    (run : Run ref a dc c lookup n s e out)
    (initial : norm1 (s.value - orbit c s.iteration) ≤ e) :
    out = ScaledPerturbation.observations (direct c n s.iteration) := by
  induction run with
  | done => rfl
  | escape miss mu measure stop =>
    have h := Escape.escape_of_lower
      (Escape.attempted_uncertainty_le (scalarBudget ref a dc) _ initial measure) stop
    rw [direct,ite_eq_left h.2]
    rfl
  | scalar miss mu measure go rest ih =>
    have h := Escape.continue_of_upper
      (Escape.attempted_uncertainty_le (scalarBudget ref a dc) _ initial measure) go
    rw [direct,ite_eq_right (not_le_of_gt h.2),ih ((scalarBudget ref a dc).commit_le _ initial),
        commit_iteration]
  | @jump n s e out j hit ev localCost inside rest ih =>
    have hr := window_valid ref s j.fits.2.1
    have hi : norm1 (window s 0 + s.delta - orbit c s.iteration) ≤ e := by
      unfold window
      rw [dite_eq_left (show s.cursor.val + 0 ≤ p.last from s.cursor.isLt.le)]
      exact initial
    have hs := no_escape _ _ _ _ _ _ _ _ hr hi inside
    have he := observed_endpoint_le _ _ _ _ _ _ _ _ _ hr hi localCost
    have skip := Escape.direct_after_safe_prefix c j.length (n-j.length) s.iteration hs
    have hn := j.fits.2.2
    rw [Nat.add_sub_of_le (show j.length ≤ n by omega)] at skip
    rw [skip,ih (by rw [j.cost]; exact he),j.cost]

end BLAv1

namespace ScaledPerturbation

-- z is the reconstructed candidate before either reset. The direction
-- allowance covers narrow arithmetic or a wide restart. The carry cost
-- covers both changing scale and switching the reference cursor to zero.
structure Attempt (s : Scaled p) (dc : ℂ) where
  w : ℂ
  z : ℂ
  direction : ℝ
  reconstruction : ℝ
  hw : norm1 (w - update (p.sample s.cursor.castSucc) s.w dc s.scale) ≤ direction
  hz : norm1 (z - (p.sample s.cursor.succ + s.scale.val * w)) ≤ reconstruction

def stateBudget (ref : Residual p anchor) (c : ℂ) (s : Scaled p) (t : Attempt s dc) (e : ℝ) :=
  (2 * norm1 (decode s).value + e) * e + norm1 (anchor + dc - c) +
    (ref.bound s.cursor + (t.reconstruction + norm1 (s.scale.val : ℂ) * t.direction))

def Local (ref : Residual p anchor) (dc c : ℂ) (measure : Scaled p → ℝ)
    (next : Scaled p → Scaled p) : ℕ → Scaled p → ℝ → Prop
  | 0, _, _ => True
  | n+1,s,e => ∃ (t : Attempt s dc) (mu : ℝ),
    |measure s - Complex.normSq t.z| ≤ mu ∧
    let error := stateBudget ref c s t e
    let u := Escape.uncertainty t.z error mu
    4 ≤ measure s - u ∨ (measure s + u < 4 ∧
      (next s).iteration = s.iteration + 1 ∧
      Local ref dc c measure next n (next s) (norm1 ((decode (next s)).value - t.z) + error))

theorem local_margins {ref : Residual p anchor} {measure next n s e}
    (h : Local ref dc c measure next n s e)
    (initial : norm1 ((decode s).value - orbit c s.iteration) ≤ e) :
    Margins c measure next n s := by
  induction n generalizing s e with
  | zero => trivial
  | succ n ih =>
    rw [Local] at h
    obtain ⟨t,mu,hm,branch⟩ := h
    have hz : norm1 (t.z - orbit c (s.iteration+1)) ≤ stateBudget ref c s t e :=
      candidate_error anchor dc c t.z s initial (ref.valid _)
        (attempt_error dc s t.w t.z t.hw t.hz)
    rw [Margins]
    refine ⟨t.z,_,mu,hz,hm,?_⟩
    rcases branch with stop | ⟨go,hi,rest⟩
    · exact Or.inl stop
    · refine Or.inr ⟨go,hi,ih rest ?_⟩
      rw [hi]
      exact (norm1_sub_triangle _ _ _).trans (add_le_add le_rfl hz)

end ScaledPerturbation
end
end FractalSharkProofs.ReferenceOrbit
