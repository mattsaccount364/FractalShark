module
public import FractalSharkProofs.ReferenceOrbit.GPU.CompleteFrame
public import FractalSharkProofs.ReferenceOrbit.GPU.Period
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! A certified endpoint covers the entire critical orbit prefix. This does
not assert monotonicity of a rounded trajectory or of an arbitrary Julia orbit. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Window
open ScalarRebase FullIteration LAv2Handoff
noncomputable section

theorem outside (c : ℂ) {i : ℕ} (above : 16 < ‖orbit c i‖) :
    16 < ‖orbit c (i+1)‖ := by
  have pos : 0 < i := by
    by_contra! h
    norm_num [Nat.eq_zero_of_le_zero h,orbit] at above
  have large (hc : 2 < ‖c‖) : ∀ n : ℕ, ‖c‖ ≤ ‖orbit c (n+1)‖ := by
    intro n
    induction n with
    | zero => simp [orbit]
    | succ n ih =>
      apply le_trans _ (GPU.Period.norm_step_lower c (orbit c (n+1)))
      nlinarith
  apply lt_of_lt_of_le _ (GPU.Period.norm_step_lower c (orbit c i))
  by_cases h : 2 < ‖c‖
  · have t := large h (i-1)
    rw [Nat.sub_add_cancel pos] at t
    nlinarith
  · nlinarith

theorem safePrefix {c : ℂ} {n : ℕ} (safe : ‖orbit c n‖ ≤ 16) :
    ∀ i ≤ n, Complex.normSq (orbit c i) ≤ 256 := by
  intro i hi
  have h : ‖orbit c i‖ ≤ 16 := by
    by_contra! h
    have all : ∀ j, i ≤ j → 16 < ‖orbit c j‖ := by
      intro j hj
      induction j, hj using Nat.le_induction with
      | base => exact h
      | succ _ _ ih => exact outside c ih
    exact (all n hi).not_ge safe
  rw [Complex.normSq_eq_norm_sq,show (256:ℝ) = 16^2 by norm_num]
  exact pow_le_pow_left₀ (norm_nonneg _) h 2

theorem inside {c w : ℂ} {n : ℕ} {E : ℝ}
    (near : ‖w-orbit c n‖ ≤ E) (slack : ‖w‖+E ≤ 16) : ‖orbit c n‖ ≤ 16 := by
  rw [norm_sub_rev] at near
  linarith only [near,slack,norm_sub_norm_le (orbit c n) w]

theorem escaped {c w : ℂ} {n : ℕ} {E : ℝ}
    (near : ‖w-orbit c n‖ ≤ E) (slack : 16+E < ‖w‖) : 16 < ‖orbit c n‖ := by
  linarith only [near,slack,norm_sub_norm_le w (orbit c n)]

/-- Exact direct execution commits exactly the safe prefix. -/
theorem committed (c : ℂ) (fuel i : ℕ) :
    i ≤ (direct c fuel i).1 ∧
    ∀ j, i < j → j ≤ (direct c fuel i).1 → Complex.normSq (orbit c j) ≤ 256 := by
  induction fuel generalizing i with
  | zero => simp [direct]; omega
  | succ n ih =>
    rw [direct]
    split
    · exact ⟨le_rfl,fun _ hj hk => (hj.not_ge hk).elim⟩
    next h =>
      obtain ⟨lo,ok⟩ := ih (i+1)
      refine ⟨le_trans (Nat.le_succ i) lo, fun j hj hk => ?_⟩
      rcases eq_or_lt_of_le (show i+1 ≤ j from hj) with rfl|gt
      · exact le_of_not_gt h
      · exact ok _ gt hk

theorem lower {c : ℂ} {a cap : ℕ} (fit : a ≤ cap) (h : ‖orbit c a‖ ≤ 16) :
    a ≤ (outcome c cap).1 := by
  have t := Escape.direct_after_safe_prefix c a (cap-a) 0 (by
    intro j _ hj; rw [Nat.zero_add]; exact safePrefix h j hj)
  rw [Nat.add_sub_of_le fit,Nat.zero_add] at t
  simp only [outcome,t]
  exact (committed c _ _).1

theorem bracket {c : ℂ} {a b cap : ℕ} (fit : b ≤ cap) (ab : a < b)
    (lo : ‖orbit c a‖ ≤ 16) (hi : 16 < ‖orbit c b‖) :
    a ≤ (outcome c cap).1 ∧ (outcome c cap).1 < b ∧ (outcome c cap).2 = true := by
  have stop : (direct c cap 0).1 < b := by
    by_contra! h
    have t := (committed c cap 0).2 b (by omega) h
    rw [Complex.normSq_eq_norm_sq] at t
    nlinarith
  exact ⟨lower (ab.le.trans fit) lo,stop,(direct_fits c cap 0).2.mpr (by omega)⟩

/-- Integer percentages use the same denominator as the capture checker.
When the interval contains zero the immediate escape case is explicit. -/
def close (r t pct : ℕ) :=
  100 * (max r t - min r t) ≤ pct * max 1 t

theorem extremes {r a b pct : ℕ} (ab : a ≤ b) :
    (∀ t, a ≤ t → t ≤ b → close r t pct) ↔ close r a pct ∧ close r b pct := by
  refine ⟨fun h => ⟨h a le_rfl ab,h b ab le_rfl⟩,?_⟩
  rintro ⟨lo,hi⟩ t l u
  unfold close at *
  rcases le_total t r with h|h
  · rw [max_eq_left h,min_eq_right h]
    rw [max_eq_left (l.trans h),min_eq_right (l.trans h)] at lo
    exact le_trans (Nat.mul_le_mul_left _ (Nat.sub_le_sub_left l r))
      (lo.trans (Nat.mul_le_mul_left _ (max_le_max le_rfl l)))
  rw [max_eq_right h,min_eq_left h]
  rw [max_eq_right (h.trans u),min_eq_left (h.trans u)] at hi
  by_cases z : t = 0
  · have : r = 0 := by omega
    simp [z,this]
  rw [max_eq_right (by omega : 1 ≤ t)]
  rw [max_eq_right (by omega : 1 ≤ b)] at hi
  by_cases big : 100 ≤ pct
  · exact Nat.mul_le_mul big (Nat.sub_le ..)
  have extra := Nat.mul_le_mul_right (b-t) (le_of_not_ge big)
  rw [Nat.mul_sub, Nat.mul_sub] at extra
  have m := Nat.mul_le_mul_left pct u
  omega

/-- No per-return escape assumption on a decoded transform. -/
def seed {c : ℂ} {cap : ℕ} (v : LAv2AT.Result) (E : ℝ) (fits : v.iterations ≤ cap)
    (near : norm1 (v.delta-orbit c v.iterations) ≤ E) (ok : ‖v.delta‖+E ≤ 16) :
    Seed c cap :=
  ⟨v,E,fits,near,fun i _ hi => safePrefix
    (inside ((Complex.norm_le_abs_re_add_abs_im _).trans near) ok) i hi⟩

variable {p : Prefix} {anchor dc target : ℂ} {cap : ℕ}
  (ref : GPU.Residual p anchor) (r : Pipeline.Recipe p) (live : 0 < p.last)
  (op : Pipeline.Ops) (s : Seed target cap)

def margin (dc : ℂ) :=
  let h := handoff ref dc r live op s
  ‖h.1.state.value‖ + h.2.val.bound target ref.bound s.error ≤ 16

/-- The actual trace supplies the endpoint error. Only the final physical
magnitude must clear 16. Internal error-domain checks still apply. -/
def checkpoint (dc : ℂ) (safe : margin ref r live op s dc) : Checkpoint p target cap := by
  let h := handoff ref dc r live op s
  have hit := h.2.val.bound_le ref.bound ref.valid (start live s).close
  exact ⟨h.1.state,_,(Pipeline.fuel h.2.val s.fuel).1,hit,
    fun i _ hi => safePrefix (inside ((Complex.norm_le_abs_re_add_abs_im _).trans hit) safe) i hi⟩

theorem render (a : Arithmetic) (safe : margin ref r live op s dc)
    (tail : checked (scalarBudget ref a dc) (checkpoint ref r live op s dc safe))
    (screen : ScalarScreen.Inputs p a dc) :
    let t := (handoff ref dc r live op s).1.state
    observe (FastTail.loop (ScalarScreen.policy screen) (cap-t.iteration) t) = outcome target cap := by
  rw [show (handoff ref dc r live op s).1.state = (checkpoint ref r live op s dc safe).state from rfl]
  dsimp only
  rw [ScalarScreen.same_tail]
  exact (finish _ _ tail).1

end
end FractalSharkProofs.ReferenceOrbit.LAv3.Window
