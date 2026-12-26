module
public import FractalSharkProofs.ReferenceOrbit.IterationBuffer
public import FractalSharkProofs.ReferenceOrbit.EndpointDisk
public import FractalSharkProofs.ReferenceOrbit.AdaptiveExecution
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! Attribute scalar work to the last rejected decision and to the
changed endpoint separately. An earlier drop need not imply a slower warp. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.FullIteration
open LAv2Handoff ScalarRebase LAv3 GPU
noncomputable section

inductive Cause where
  | stage | fuel | offset | prepare | accepted
  deriving DecidableEq

def diagnose (stage : ℝ) (row : Row) (left : ℕ) (dc prepared : ℂ) :=
  if stage ≤ chebyshev dc then Cause.stage
  else if left < row.length then .fuel
  else if row.offsetThreshold ≤ chebyshev dc then .offset
  else if row.preparedThreshold ≤ chebyshev prepared then .prepare
  else .accepted

variable {p : Prefix} {anchor dc target : ℂ} {cap : ℕ}

theorem enabled (stage : ℝ) (row : Row) (left : ℕ) (dc prepared : ℂ) :
    diagnose stage row left dc prepared = .accepted ↔
      row.length ≤ left ∧ chebyshev dc < stage ∧ chebyshev dc < row.offsetThreshold ∧
        chebyshev prepared < row.preparedThreshold := by
  simp only [diagnose]
  split_ifs <;> simp_all [not_lt,not_le]

/-- Applies to every attempted action in a generated traversal. No
missing or zero-length entry can masquerade as an offset rejection.
A row passing the input gates may still descend on an endpoint failure. -/
theorem cause {r : Pipeline.Recipe p} {s t : Location r.table}
    (h : LAv2Handoff.Transition r.table anchor dc cap s t)
    (live : s.level ≤ r.height) (positive : 0 < s.level) :
    let row := r.entry s.level s.slot
    let why := diagnose (r.gate s.level) row (cap-s.state.iteration) dc (r.prepare s.state)
    0 < row.length ∧
    ((why = .accepted ∧ t.level = s.level ∧
      t.state.iteration = s.state.iteration+row.length) ∨
     ((why ≠ .accepted ∨ ∃ trial : Block s.state row anchor dc,
         trial.prepared = r.prepare s.state ∧ 4 ≤ Complex.normSq trial.reconstructed) ∧
       s.level = t.level+1 ∧ t.state = s.state)) := by
  intro row why
  have slot := (Pipeline.source r s).1
  have lookup : r.table.row s.level s.slot = some row := by
    simp [Pipeline.Recipe.table,slot,positive,live,row]
  refine ⟨Nat.succ_pos _,?_⟩
  unfold why
  rw [show ∀ a, a ≠ Cause.accepted ↔ ¬a = Cause.accepted from fun _ => Iff.rfl,
    enabled]
  cases h with
  | skipStage down _ bad same =>
    exact .inr ⟨.inl (fun ok => (not_lt.mpr bad) ok.2.1),down,same⟩
  | fallback v down hv _ _ bad _ same =>
    have eq : v = row := Option.some.inj (hv.symm.trans lookup)
    subst v
    refine .inr ⟨?_,down,same⟩
    rcases bad with h | h | h | h
    · left
      rintro ⟨fuel,_,off,prep⟩
      have len : 0 < row.length := Nat.succ_pos _
      omega
    · exact .inl fun ok => (not_lt.mpr h) ok.2.2.1
    · exact .inl fun ok => (not_lt.mpr h) ok.2.2.2
    · exact .inr h
  | accepted v b _ same hv fits stage off prep _ _ _ _ out =>
    have eq : v = row := Option.some.inj (hv.symm.trans lookup)
    subst v
    have hp := b.prepared_lt
    rw [prep] at hp
    refine .inl ⟨⟨by omega,stage,off,hp⟩,same,?_⟩
    rw [out,Block.commit]; split <;> rfl

/-- Prospective widening is useful only at a matching reachable state.
Increasing one gate cannot recover a different binding restriction. -/
theorem local_opportunity (old new : Row) (stage : ℝ) (left : ℕ) (dc prepared : ℂ)
    (same : old.length = new.length) (was : diagnose stage old left dc prepared ≠ .accepted)
    (now : diagnose stage new left dc prepared = .accepted) :
    old.length ≤ left ∧ chebyshev dc < stage ∧
      (old.offsetThreshold ≤ chebyshev dc ∨ old.preparedThreshold ≤ chebyshev prepared) := by
  obtain ⟨length,live,_,_⟩ := (enabled _ _ _ _ _).mp now
  refine ⟨same.trans_le length,live,?_⟩
  by_contra! good
  exact was ((enabled _ _ _ _ _).mpr ⟨same.trans_le length,live,good⟩)

open Construction

/-- For a warp of certified executions, replacing the baseline endpoints
by the candidate endpoints cannot account for any saved scalar work. -/
theorem matched_endpoints {r : Residual p anchor} {live : 0 < p.last}
    (n : ℕ) (pixels : ℕ → ℂ) (u v : ℕ → ℕ × Bool) (handoff : ℕ → ℕ)
    (old : ∀ i < n, Certified r live (pixels i) cap (u i))
    (new : ∀ i < n, Certified r live (pixels i) cap (v i)) :
    passes n cap (fun i => (u i).1) handoff = passes n cap (fun i => (v i).1) handoff := by
  apply Finset.sup_congr rfl
  intro i hi
  have h := Finset.mem_range.mp hi
  simp only [certified_renderers_agree (old i h) (new i h)]

/-- A fixed number of passes is worth less when handoff is already
near the cap. Include the cost of probes, even on failed attempts. -/
theorem price (before after rate checks fee overhead : ℕ) :
    rate*after + checks*fee + overhead < rate*before ↔
      checks*fee + overhead < rate*(before-after) := by
  rw [Nat.mul_sub]
  omega

/-- Use the completed scalar state or the uncommitted escaping candidate.
The latter belongs to count+1. -/
def endpoint : ScalarRebase.Result p → ℕ × ℂ
  | .limit s => (s.iteration,s.value)
  | .escape s z => (s.iteration+1,z)

def pixelBudget (target : ℂ) (n : ℕ) (v : Viewport) (fraction : ℝ) :=
  let r := fraction*min v.pitchX v.pitchY
  r*‖exactDerivative target n‖ - EndpointDisk.lip target r n*r

theorem matching_sample {a : Arithmetic} (b : ErrorBudget (p := p) a anchor dc)
    (x : Checkpoint p target cap) (v : Viewport) {fraction : ℝ} (hf : 0 ≤ fraction) :
    let result := ScalarRebase.run a dc (cap-x.state.iteration) x.state
    let i := (endpoint result).1
    let r := fraction*min v.pitchX v.pitchY
    EndpointDisk.lip target r i < ‖exactDerivative target i‖ →
    b.runBound target (cap-x.state.iteration) x.state x.error ≤ pixelBudget target i v fraction →
    ∃ q : ℂ, orbit (target+q) i = (endpoint result).2 ∧
      |(LAv2Displacement.screenShift v.pitchX v.pitchY q).1| ≤ fraction ∧
      |(LAv2Displacement.screenShift v.pitchX v.pitchY q).2| ≤ fraction := by
  intro result i r small fits
  have hr := mul_nonneg hf (le_min v.pitchX_pos.le v.pitchY_pos.le)
  have error : ‖(endpoint result).2-orbit target i‖ ≤ result.error target := by
    unfold i
    cases result <;> exact Complex.norm_le_abs_re_add_abs_im _
  obtain ⟨q,hq,hx,hy⟩ := EndpointDisk.pixels _ _ _ hr v.pitchX_pos v.pitchY_pos small
    (error.trans (b.run_le _ _ _ x.close)) (le_sub_iff_add_le.mp fits)
  exact ⟨q,hq,hx.trans ((div_le_iff₀ v.pitchX_pos).mpr
    (mul_le_mul_of_nonneg_left (min_le_left _ _) hf)),
    hy.trans ((div_le_iff₀ v.pitchY_pos).mpr
    (mul_le_mul_of_nonneg_left (min_le_right _ _) hf))⟩

end
end FractalSharkProofs.ReferenceOrbit.FullIteration
