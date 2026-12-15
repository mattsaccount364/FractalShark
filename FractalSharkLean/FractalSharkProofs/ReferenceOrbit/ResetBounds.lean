module
public import FractalSharkProofs.ReferenceOrbit.ResetFrame
public import FractalSharkProofs.ReferenceOrbit.TransformDrift
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Filtering is a numerical decision independent of machine-cycle replay.
All candidates already carry a prefix proof. Length is the proposed return
span, not the accumulated physical count used to pay for the seed. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.ResetCycle
open FullIteration ScalarRebase LAv2Handoff
noncomputable section
variable {target : ℂ} {cap : ℕ}

structure Candidate (target : ℂ) (cap : ℕ) where
  span : ℕ
  eligible : Bool
  seed : Seed target cap

def allowed (ε : ℝ) (x : Candidate target cap) :=
  x.eligible && decide (x.seed.error ≤ ε)

def longest (ε : ℝ) : List (Candidate target cap) → Candidate target cap
  | [] => ⟨0,false,fresh target cap⟩
  | x::xs =>
    let y := longest ε xs
    if allowed ε x && y.span ≤ x.span then x else y

theorem select (ε : ℝ) (xs : List (Candidate target cap)) :
    let y := longest ε xs
    (y = ⟨0,false,fresh target cap⟩ ∨ (y ∈ xs ∧ allowed ε y)) ∧
    ∀ x ∈ xs, allowed ε x → x.span ≤ y.span := by
  induction xs with
  | nil => simp [longest]
  | cons x xs ih =>
    simp only [longest]
    split
    next take =>
      simp only [Bool.and_eq_true,decide_eq_true_eq] at take
      exact ⟨.inr ⟨by simp,take.1⟩,by
        intro a ha ok
        rcases List.mem_cons.mp ha with rfl|mem
        · exact le_rfl
        exact (ih.2 _ mem ok).trans take.2⟩
    next miss =>
      refine ⟨ih.1.imp_right (fun h => ⟨List.mem_cons_of_mem _ h.1,h.2⟩),?_⟩
      intro a ha ok
      rcases List.mem_cons.mp ha with rfl|mem
      · exact le_of_not_ge fun ge => miss (by simp [ok,ge])
      exact ih.2 _ mem ok

/-- A repeated composite row may omit internal escape checks if the
physical endpoint clears the margin. The ledger includes the incoming,
reference, nonlinear omission, and arithmetic columns separately. -/
theorem repeated {p : Prefix} (r : Transfer.Replay) (s : ScalarRebase.State p)
    (g : ℕ → ℝ) (n k rest : ℕ) (index : s.iteration = n*k+rest)
    (ok : r.Valid g s.iteration) (out : s.value = r.sample s.iteration+r.delta s.iteration)
    (safe : ‖s.value‖ + r.endpoint g s.iteration ≤ 16) :
    ∀ i ≤ n*k+rest, Complex.normSq (orbit r.target i) ≤ 256 := by
  rw [← index]
  exact Window.safePrefix (Window.inside (r.delivered s g ok out) safe)

/-- A wider prepared threshold may consume up to the remaining allowance
after the other three columns have been paid. -/
theorem stable {q E fixed omission : ℝ} (e : ℕ → ℝ) (hq : 0 ≤ q) (contract : q < 1)
    (start : e 0 ≤ E) (step : ∀ n, e (n+1) ≤ q*e n+fixed+omission)
    (budget : (fixed+omission)/(1-q) ≤ E) :
    ∀ n, e n ≤ E := by
  have allowance := (div_le_iff₀ (sub_pos.mpr contract)).mp budget
  intro n
  induction n with
  | zero => exact start
  | succ n ih =>
    have h := mul_le_mul_of_nonneg_left ih hq
    linarith only [h,allowance,step n]

/-- A concrete real period-three trapping region at c = -1.755.
If |z| ≤ .01, the first two deviations from the critical return
are bounded by .0001 and .0004. This is an attracting component
witness, not a claim that c itself is the superattracting center. -/
def exampleC : ℂ := -351/200

private theorem advance {z a c : ℂ} {e m : ℝ} (h : ‖z-a‖ ≤ e) (b : ‖a‖ ≤ m) :
    ‖z^2+c-(a^2+c)‖ ≤ e*(e+2*m) := by
  rw [show z^2+c-(a^2+c) = (z-a)*((z-a)+(a+a)) by ring,norm_mul]
  exact mul_le_mul h ((norm_add_le ..).trans (add_le_add h
    ((norm_add_le ..).trans (by linarith)))) (norm_nonneg _) ((norm_nonneg _).trans h)

theorem trap_three (z : ℂ) (h : ‖z‖ ≤ 1/100) :
    let c := exampleC
    ‖((z^2+c)^2+c)^2+c‖ ≤ 1/100 := by
  let a := exampleC^2+exampleC
  have m : ‖exampleC‖ ≤ 9/5 := by norm_num [exampleC,norm_div]
  have v : ‖a‖ ≤ 7/5 := by
    rw [show a = (53001:ℂ)/40000 by unfold a exampleC; norm_num]
    norm_num [norm_div]
  have h1 : ‖z^2+exampleC-exampleC‖ ≤ 1/10000 := by
    rw [add_sub_cancel_right,norm_pow]
    nlinarith [norm_nonneg z]
  have h2 : ‖(z^2+exampleC)^2+exampleC-a‖ ≤ 1/2500 :=
    (advance h1 m).trans (by norm_num)
  have final : ‖a^2+exampleC‖ ≤ 1/1000 := by
    rw [show a^2+exampleC = ((53001:ℂ)/40000)^2+(-351/200) by unfold a exampleC; norm_num]
    norm_num [norm_div]
  have u := norm_sub_norm_le (((z^2+exampleC)^2+exampleC)^2+exampleC) (a^2+exampleC)
  dsimp only
  linarith only [u,final,advance (c := exampleC) h2 v]

private theorem small_step {z w : ℂ} (m : ℝ) (a : ‖z‖ ≤ m) (b : ‖w‖ ≤ m) :
    ‖z^2+exampleC-(w^2+exampleC)‖ ≤ (2*m)*‖z-w‖ := by
  rw [show z^2+exampleC-(w^2+exampleC) = (z+w)*(z-w) by ring,norm_mul]
  exact mul_le_mul_of_nonneg_right ((norm_add_le ..).trans (by linarith)) (norm_nonneg _)

theorem attracting (z w : ℂ) (hz : ‖z‖ ≤ 1/100) (hw : ‖w‖ ≤ 1/100) :
    let f := fun x : ℂ => x^2+exampleC
    ‖f (f (f z))-f (f (f w))‖ ≤ (8/25)*‖z-w‖ := by
  have mid (x : ℂ) (hx : ‖x‖ ≤ 1/100) :
      ‖x^2+exampleC‖ ≤ 2 ∧ ‖(x^2+exampleC)^2+exampleC‖ ≤ 2 := by
    have hh : ‖x^2+exampleC-exampleC‖ ≤ 1/10000 := by
      rw [add_sub_cancel_right,norm_pow]
      nlinarith [norm_nonneg x]
    have m : ‖exampleC‖ ≤ 9/5 := by norm_num [exampleC,norm_div]
    have u : ‖exampleC^2+exampleC‖ ≤ 7/5 := by
      rw [show exampleC^2+exampleC = (53001:ℂ)/40000 by unfold exampleC; norm_num]
      norm_num [norm_div]
    exact ⟨by linarith only [hh,m,norm_sub_norm_le (x^2+exampleC) exampleC],
      by linarith only [advance (c := exampleC) hh m,u,
        norm_sub_norm_le ((x^2+exampleC)^2+exampleC) (exampleC^2+exampleC)]⟩
  dsimp only
  linarith only [small_step _ hz hw,small_step _ (mid z hz).1 (mid w hw).1,
    small_step _ (mid z hz).2 (mid w hw).2]

theorem trapped (n : ℕ) : outcome exampleC n = (n,false) := by
  refine Balance.disk (center := 0) (L := 3) (r := 1/100)
    (by decide) (by norm_num) (by norm_num) ?_ n
  intro i h
  simp only [sub_zero] at h ⊢
  exact trap_three _ h

-- An identity machine can repeat at an escaping physical parameter.
theorem false_interior :
    Balance.machine (fun b : Bool => some (1,b)) (fun _ b => b) 2 true = true ∧
    16 < ‖orbit (17:ℂ) 1‖ := by
  constructor
  · rw [Balance.machine]; simp; rw [Balance.machine]; simp; rw [Balance.machine]; simp
  · norm_num [orbit]

theorem expanding (E : ℝ) (pos : 0 < E) : E < 2*E := by linarith

end
end FractalSharkProofs.ReferenceOrbit.LAv3.ResetCycle
