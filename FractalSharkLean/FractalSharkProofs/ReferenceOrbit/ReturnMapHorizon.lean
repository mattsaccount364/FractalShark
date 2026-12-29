module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapChain
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Why a good projected endpoint is insufficient for continuation.

The forward enclosures used by the engine, and a backward error budget for
a *known* suffix, meet at a checkpoint. Backward evaluation is an analysis
tool. The current online driver still checks the actual incoming radius at
each sample. A witness below may contain ordinary products, interpolated
returns and complete earlier subtrees in any order. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapHorizon
noncomputable section

/-- One affine upper bound inside a trusted input disk. A radius can be
limited by the state domain, both coordinate margins, or a map entry test.
The gain may vanish at a critical point. -/
structure Stage where
  cap : ℝ
  gain : ℝ
  loss : ℝ
  gain_nonneg : 0 ≤ gain
  loss_nonneg : 0 ≤ loss

def Stage.push (s : Stage) (r : ℝ) : ℝ := s.gain * r + s.loss

theorem Stage.nonneg (s : Stage) {r : ℝ} (h : 0 ≤ r) : 0 ≤ s.push r :=
  add_nonneg (mul_nonneg s.gain_nonneg h) s.loss_nonneg

theorem Stage.monotone (s : Stage) : Monotone s.push := by
  intro x y le
  exact add_le_add_left (mul_le_mul_of_nonneg_left le s.gain_nonneg) _

/-- For nonnegative radii, zero encodes an impossible request. When
the gain vanishes only the independent error can affect the next row. -/
def Stage.pull (s : Stage) (limit : ℝ) : ℝ :=
  if s.gain = 0 then (if s.loss < limit then s.cap else 0)
  else min s.cap ((limit-s.loss) / s.gain)

theorem Stage.admit (s : Stage) {r limit : ℝ} (hr : 0 ≤ r) :
    r < s.pull limit ↔ r < s.cap ∧ s.push r < limit := by
  unfold Stage.pull Stage.push
  by_cases zero : s.gain = 0
  · simp only [zero, ↓reduceIte, zero_mul, zero_add]
    split
    · simp_all
    · simp_all [not_lt.mpr hr]
  · rw [ite_eq_right zero,lt_min_iff,lt_div_iff₀ (lt_of_le_of_ne s.gain_nonneg (Ne.symm zero)),
        lt_sub_iff_add_lt,mul_comm r]

def forward : List Stage → ℝ → ℝ
  | [], r => r
  | s::ss, r => forward ss (s.push r)

def backward : List Stage → ℝ → ℝ
  | [], limit => limit
  | s::ss, limit => s.pull (backward ss limit)

/-- Every intermediate maximum must pass its own strict test. -/
def Admits : List Stage → ℝ → ℝ → Prop
  | [], r, limit => r < limit
  | s::ss, r, limit => r < s.cap ∧ Admits ss (s.push r) limit

theorem budget_iff (path : List Stage) {r limit : ℝ} (hr : 0 ≤ r) :
    r < backward path limit ↔ Admits path r limit := by
  induction path generalizing r with
  | nil => rfl
  | cons s ss ih => rw [backward, s.admit hr, ih (s.nonneg hr), Admits]

theorem forward_append (p q : List Stage) (r : ℝ) :
    forward (p ++ q) r = forward q (forward p r) := by
  induction p generalizing r with
  | nil => rfl
  | cons a p ih => exact ih (a.push r)

theorem backward_append (p q : List Stage) (limit : ℝ) :
    backward (p ++ q) limit = backward p (backward q limit) := by
  induction p with
  | nil => rfl
  | cons a p ih => simp only [List.cons_append, backward, ih]

theorem forward_nonneg (p : List Stage) {r : ℝ} (hr : 0 ≤ r) : 0 ≤ forward p r := by
  induction p generalizing r with
  | nil => exact hr
  | cons a p ih => exact ih (a.nonneg hr)

theorem forward_mono (p : List Stage) : Monotone (forward p) := by
  induction p with
  | nil => exact monotone_id
  | cons a p ih => exact ih.comp a.monotone

theorem admitted_end {p : List Stage} {r limit : ℝ} (pass : Admits p r limit) :
    forward p r < limit := by
  induction p generalizing r with
  | nil => exact pass
  | cons a p ih => exact ih pass.2

/-- A touch of a future boundary is insufficient. The test is *exact*
for these affine budgets. Overestimating a stage can still reject a good
numerical answer. -/
theorem possible_iff (p : List Stage) (limit : ℝ) :
    (∃ r, 0 ≤ r ∧ Admits p r limit) ↔ 0 < backward p limit := by
  constructor
  · rintro ⟨r,hr,pass⟩
    exact hr.trans_lt ((budget_iff p hr).mpr pass)
  · exact fun h => ⟨0,le_rfl,(budget_iff p le_rfl).mp h⟩

/-- Effective gain of the whole passage. All the local offsets, including
copy errors on handoff, appear in the output at radius zero. -/
def amplification (p : List Stage) : ℝ := (p.map Stage.gain).prod

theorem affine (p : List Stage) (r : ℝ) :
    forward p r = amplification p * r + forward p 0 := by
  induction p generalizing r with
  | nil => simp [forward,amplification]
  | cons a p ih =>
    rw [forward,forward,ih (a.push r),ih (a.push 0)]
    simp only [amplification, List.map_cons,List.prod_cons,Stage.push]
    ring

/-- A proposed endpoint pays the future budget, the irreducible loss and
all prior transport. Only the remaining room can be spent on new error. -/
theorem endpoint_iff {p : List Stage} {g prior added limit : ℝ}
    (nonneg : 0 ≤ added + prior) :
    added + prior < g ∧ Admits p (added + prior) limit ↔
      added < min g (backward p limit) - prior := by
  rw [← budget_iff p nonneg,lt_sub_iff_add_lt,lt_min_iff]

/-- For an available dyadic allowance the required extra grid width
depends on both precisions. This is a strict certificate even when
the total budget is smaller than the current renderer spacing. -/
theorem future_bits {p : List Stage} {b q : ℕ} {k : ℤ} {prior limit : ℝ}
    (nonneg : 0 ≤ prior) (room : prior + (2:ℝ)^(-k) ≤ backward p limit)
    (refBits : k+13 ≤ (b:ℤ)) (workBits : k+13 ≤ (q:ℤ)) :
    Admits p (prior + ReturnMapAccuracy.noise b q) limit := by
  have charge := (ReturnMapAccuracy.noise_lt_iff b q k).mpr ⟨refBits,workBits⟩
  have ok : 0 ≤ ReturnMapAccuracy.noise b q := by unfold ReturnMapAccuracy.noise; positivity
  exact (budget_iff p (add_nonneg nonneg ok)).mp
    ((add_lt_add_right charge prior).trans_le room)

/-- One or many verified stages. A proof can be grouped into a tree of
subblocks without forgetting the obligations at the original leaves.
The proposition on each edge can be a component or an observer test. -/
inductive Passage : List Stage → ℂ → ℂ → Prop → Prop where
  | empty (x : ℂ) : Passage [] x x True
  | one {s : Stage} {x y : ℂ} {ok : Prop}
      (step : ‖x‖ < s.cap → ‖y‖ ≤ s.push ‖x‖ ∧ ok) : Passage [s] x y ok
  | concat {p q : List Stage} {x y z : ℂ} {a b : Prop}
      (left : Passage p x y a) (right : Passage q y z b) :
      Passage (p ++ q) x z (a ∧ b)

theorem Passage.complete {p : List Stage} {x y : ℂ} {guards : Prop} {r limit : ℝ}
    (run : Passage p x y guards) (seed : ‖x‖ ≤ r) (room : r < backward p limit) :
    ‖y‖ ≤ forward p r ∧ ‖y‖ < limit ∧ guards := by
  induction run generalizing r limit with
  | empty => exact ⟨seed,seed.trans_lt room,trivial⟩
  | @one s x y ok step =>
    obtain ⟨safe,fin⟩ := (s.admit ((norm_nonneg x).trans seed)).mp room
    obtain ⟨err,guard⟩ := step (seed.trans_lt safe)
    have pass := err.trans (s.monotone seed)
    exact ⟨pass,pass.trans_lt fin,guard⟩
  | @concat p q x y z a b left right ih jh =>
    rw [backward_append] at room
    obtain ⟨old,pass,prior⟩ := ih seed room
    obtain ⟨bound,fin,current⟩ := jh (le_refl ‖y‖) pass
    rw [forward_append]
    exact ⟨bound.trans (forward_mono q old),fin,prior,current⟩

/-- A pointwise radius for a finite step bounds the nonlinear term by
cap * radius. Only the difference between local residuals is needed. -/
theorem ordinary {s : Stage} {x y a b : ℂ}
    (growth : 2*‖a‖+s.cap ≤ s.gain)
    (step : ‖y-(b*b-a*a)‖ ≤ s.loss) (state : x = b-a) :
    ‖x‖ < s.cap → ‖y‖ ≤ s.push ‖x‖ := by
  intro safe
  have factor : ‖b+a‖ ≤ s.gain := by
    rw [show b+a = a+a+x by rw [state]; ring]
    have h := norm_add_le (a+a) x
    linarith only [h,norm_add_le a a,growth,safe]
  have e := norm_sub_norm_le y (b*b-a*a)
  have sq : ‖b*b-a*a‖ ≤ s.gain * ‖x‖ := by
    rw [show b*b-a*a = (b+a)*x by rw [state];ring, norm_mul]
    exact mul_le_mul_of_nonneg_right factor (norm_nonneg _)
  unfold Stage.push
  linarith only [e,step,sq]

/-- Close each ordinary state with its own sample margin. No accuracy
premise on the output state or later states is required. -/
theorem ordinary_passage {s : Stage} {a b a' b' : ℂ} {ok : Prop}
    (growth : 2*‖a‖+s.cap ≤ s.gain)
    (residual : ‖(b'-a')-(b*b-a*a)‖ ≤ s.loss)
    (word : ‖b-a‖ < s.cap → ok) :
    Passage [s] (b-a) (b'-a') ok := by
  refine .one fun safe => ⟨?_,word safe⟩
  exact ordinary (x := b-a) (y := b'-a') (b := b) growth residual rfl safe

/-- A map endpoint with square rounding and interpolation cost acts
as one edge. Its covered-row guards still have to be supplied. -/
theorem map_passage {s : Stage} {x y : ℂ} {ok : Prop} {A U C : ℝ}
    (positive : 0 ≤ A) (growth : A*(2*U+s.cap) ≤ s.gain) (loss : C ≤ s.loss)
    (transport : ‖x‖ < s.cap → ‖y‖ ≤ C + A*(2*U+‖x‖)*‖x‖ ∧ ok) :
    Passage [s] x y ok := by
  refine .one fun safe => ?_
  obtain ⟨step,guard⟩ := transport safe
  have gain := (mul_le_mul_of_nonneg_left
    (add_le_add_right safe.le (2*U)) positive).trans growth
  refine ⟨?_,guard⟩
  unfold Stage.push
  rw [add_comm]
  exact step.trans (add_le_add loss (mul_le_mul_of_nonneg_right gain (norm_nonneg _)))

/-- Compress a previously checked passage into one sufficient stage.
The input cap is the *backward* budget for the original guards, so
using a new enclosing error never relies on a prior word match. -/
def summarize (p : List Stage) (limit : ℝ) : Stage where
  cap := backward p limit
  gain := amplification p
  loss := forward p 0
  gain_nonneg := by
    induction p with
    | nil => simp [amplification]
    | cons s p ih =>
      change 0 ≤ s.gain * amplification p
      exact mul_nonneg s.gain_nonneg ih
  loss_nonneg := forward_nonneg _ le_rfl

theorem summarized {p : List Stage} {x y : ℂ} {ok : Prop}
    (run : Passage p x y ok) (limit : ℝ) :
    Passage [summarize p limit] x y (ok ∧ ‖y‖ < limit) := by
  refine .one fun pass => ?_
  obtain ⟨h,fin,guard⟩ := run.complete (le_refl ‖x‖) pass
  rw [affine] at h
  exact ⟨h,guard,fin⟩

/-- With a terminal guard, the summary loses no admissible input
radii for that suffix. This equivalence includes zero-gain stages. -/
theorem summary_iff (p : List Stage) {r limit : ℝ} (nonneg : 0 ≤ r) :
    Admits [summarize p limit] r limit ↔ Admits p r limit := by
  change r < backward p limit ∧ amplification p*r + forward p 0 < limit ↔ _
  rw [← affine, budget_iff p nonneg]
  exact ⟨And.left,fun h => ⟨h,admitted_end h⟩⟩

/-- An a posteriori *two-sided* condition number. The sum of the two
states is the exact multiplier of their difference. Common parameter
terms cancel. Independent rounding may help or hurt. -/
def stretch (x y : ℕ → ℂ) (n : ℕ) : ℝ :=
  ∏ j ∈ Finset.range n, ‖y j + x j‖

def floorLoss (x y : ℕ → ℂ) (localError : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | i+1 => ‖y i+x i‖ * floorLoss x y localError i + localError i

theorem two_sided {x y : ℕ → ℂ} {localError : ℕ → ℝ} {n : ℕ}
    (steps : ∀ j < n, ‖(y (j+1)-x (j+1))-(y j^2-x j^2)‖ ≤ localError j) :
    |‖y n-x n‖ - stretch x y n * ‖y 0-x 0‖| ≤ floorLoss x y localError n := by
  induction n with
  | zero => simp [stretch,floorLoss]
  | succ i ih =>
    have old := ih (fun j hj => steps j (by omega))
    have one := (abs_norm_sub_norm_le (y (i+1)-x (i+1)) (y i^2-x i^2)).trans (steps i (by omega))
    rw [show y i^2-x i^2 = (y i+x i)*(y i-x i) by ring, norm_mul] at one
    have prop := mul_le_mul_of_nonneg_left old (norm_nonneg (y i+x i))
    rw [← abs_of_nonneg (norm_nonneg (y i+x i))] at prop
    rw [← abs_mul,abs_of_nonneg (norm_nonneg (y i+x i))] at prop
    rw [show stretch x y (i+1) = stretch x y i * ‖y i+x i‖ by
      simp [stretch, Finset.prod_range_succ], floorLoss]
    refine (abs_sub_le _ (‖y i+x i‖*‖y i-x i‖) _).trans ?_
    rw [add_comm (‖y i+x i‖*_)]
    exact add_le_add one (by convert prop using 2; ring)

/-- A small *final* state can destroy relative accuracy even if the
absolute endpoint perturbation stays small on the whole suffix. -/
theorem relative_obstruction {x y : ℕ → ℂ} {e : ℕ → ℝ} {n : ℕ} {factor : ℝ}
    (steps : ∀ j < n, ‖(y (j+1)-x (j+1))-(y j^2-x j^2)‖ ≤ e j)
    (amplified : factor*‖x n‖ + floorLoss x y e n < stretch x y n * ‖y 0-x 0‖) :
    factor*‖x n‖ < ‖y n-x n‖ := by
  have lo := (abs_le.mp (two_sided steps)).1
  linarith only [lo,amplified]

/-- Relative error in exact arithmetic depends on the absolute
product along the passage and the ratio of state norms. -/
theorem relative_identity {x y : ℕ → ℂ} {c : ℂ} {n : ℕ}
    (run : ∀ j < n, y (j+1) = y j^2+c ∧ x (j+1) = x j^2+c)
    (seed : x 0 ≠ 0) (finish : x n ≠ 0) :
    ‖y n-x n‖ / ‖x n‖ =
      (‖y 0-x 0‖ / ‖x 0‖) * (stretch x y n * ‖x 0‖ / ‖x n‖) := by
  have step : ∀ j < n, ‖(y (j+1)-x (j+1))-(y j^2-x j^2)‖ ≤ (0:ℝ) := by
    intro j hj
    obtain ⟨a,b⟩ := run j hj
    simp [a,b]
  have zero : ∀ i, floorLoss x y (fun _ => 0) i = 0 := by
    intro i
    induction i with
    | zero => rfl
    | succ i ih => simp [floorLoss,ih]
  have e := two_sided (localError := fun _ => 0) step
  rw [zero, abs_nonpos_iff, sub_eq_zero] at e
  rw [e]
  field_simp [norm_ne_zero_iff.mpr seed,norm_ne_zero_iff.mpr finish]

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapHorizon
