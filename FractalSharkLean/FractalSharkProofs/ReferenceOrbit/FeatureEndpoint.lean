module

public import FractalSharkProofs.ReferenceOrbit.ArithmeticEnclosure
public import FractalSharkProofs.ReferenceOrbit.Schedule
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The CPU-ST Feature Finder endpoint evaluator and its checkpoint boundary. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.FeatureEndpoint

structure Jet where
  z : ℂ
  d : ℂ
  q : ℂ

def Jet.zero : Jet := ⟨0, 0, 0⟩

def firstUpdate (z d forcing : ℂ) : ℂ := 2 * (z * d) + forcing

def secondUpdate (z d q : ℂ) : ℂ := 2 * (d ^ 2 + z * q)

/-- The source evaluates `q`, then `d`, then `z` so every right-hand side
    uses values at the old index. -/
def Jet.step (c : ℂ) (s : Jet) : Jet :=
  ⟨s.z ^ 2 + c, firstUpdate s.z s.d 1, secondUpdate s.z s.d s.q⟩

def exactSecond (c : ℂ) : ℕ → ℂ
  | 0 => 0
  | n + 1 => secondUpdate (orbit c n) (exactDerivative c n) (exactSecond c n)

def exactJet (c : ℂ) (n : ℕ) : Jet := ⟨orbit c n, exactDerivative c n, exactSecond c n⟩

theorem exactJet_succ (c : ℂ) (n : ℕ) : exactJet c (n + 1) = (exactJet c n).step c := by
  simp only [exactJet, Jet.step, orbit, exactDerivative, exactSecond, firstUpdate, mul_assoc]

theorem exact_derivatives (c : ℂ) (n : ℕ) :
    HasDerivAt (fun t => orbit t n) (exactDerivative c n) c ∧
      HasDerivAt (fun t => exactDerivative t n) (exactSecond c n) c := by
  induction n with
  | zero =>
    exact ⟨hasDerivAt_const c 0, hasDerivAt_const c 0⟩
  | succ n ih =>
    obtain ⟨hz, hd⟩ := ih
    constructor
    · change HasDerivAt (fun t => orbit t n ^ 2 + t) (2 * orbit c n * exactDerivative c n + 1) c
      have h := (hz.fun_pow 2).fun_add (hasDerivAt_id' c)
      have he : ((2 : ℕ) : ℂ) * orbit c n ^ (2 - 1 : ℕ) * exactDerivative c n + 1 =
          2 * orbit c n * exactDerivative c n + 1 := by norm_num
      rwa [he] at h
    · change HasDerivAt (fun t => 2 * orbit t n * exactDerivative t n + 1)
        (secondUpdate (orbit c n) (exactDerivative c n) (exactSecond c n)) c
      have h := ((HasDerivAt.const_mul (2 : ℂ) hz).fun_mul hd).add_const 1
      have he : 2 * exactDerivative c n * exactDerivative c n +
          (2 * orbit c n) * exactSecond c n =
          secondUpdate (orbit c n) (exactDerivative c n) (exactSecond c n) := by
        unfold secondUpdate
        ring
      rwa [he] at h

/-- First-derivative propagation also applies to stored scaled derivatives
    with a fixed forcing term other than one. -/
theorem firstUpdate_error {z d z₀ d₀ forcing next : ℂ} {ez ed localError : ℝ}
    (hz : norm1 (z - z₀) ≤ ez) (hd : norm1 (d - d₀) ≤ ed)
    (hn : norm1 (next - firstUpdate z d forcing) ≤ localError) :
    norm1 (next - firstUpdate z₀ d₀ forcing) ≤
      localError + 2 * (norm1 z * ed + ez * (norm1 d + ed)) := by
  refine (norm1_sub_triangle _ (firstUpdate z d forcing) _).trans (add_le_add hn ?_)
  have h := doubled_error (product_error hz hd)
  unfold firstUpdate
  rw [add_sub_add_right_eq_sub]
  exact h.trans (mul_le_mul_of_nonneg_left (add_le_add (le_refl _)
    (mul_le_mul_of_nonneg_left (norm1_of_error_le hd) ((norm1_nonneg _).trans hz))) (by norm_num))

theorem secondUpdate_error {z d q z₀ d₀ q₀ next : ℂ} {ez ed eq localError : ℝ}
    (hz : norm1 (z - z₀) ≤ ez) (hd : norm1 (d - d₀) ≤ ed) (hq : norm1 (q - q₀) ≤ eq)
    (hn : norm1 (next - secondUpdate z d q) ≤ localError) :
    norm1 (next - secondUpdate z₀ d₀ q₀) ≤ localError +
      2 * ((2 * norm1 d + ed) * ed + (norm1 z * eq + ez * (norm1 q + eq))) := by
  refine (norm1_sub_triangle _ (secondUpdate z d q) _).trans (add_le_add hn ?_)
  apply doubled_error
  have hp := (product_error hz hq).trans (add_le_add (le_refl _)
    (mul_le_mul_of_nonneg_left (norm1_of_error_le hq) ((norm1_nonneg _).trans hz)))
  exact rounded_sum_error (zero_error _) (square_error_of_le hd) hp |>.trans
    (zero_add _).le

structure Budget where
  stateError : ℝ
  firstError : ℝ
  secondError : ℝ

def Budget.Encloses (e : Budget) (observed exact : Jet) : Prop :=
  norm1 (observed.z - exact.z) ≤ e.stateError ∧
    norm1 (observed.d - exact.d) ≤ e.firstError ∧
    norm1 (observed.q - exact.q) ≤ e.secondError

/-- Local residuals include the MPIR copy into derivative precision and
    the native `mpf_get_d` inputs to the HDR second-derivative expression. -/
noncomputable def Budget.next (localError incoming : Budget) (observed : Jet)
    (working target : ℂ) : Budget :=
  ⟨(2 * norm1 observed.z + incoming.stateError) * incoming.stateError +
      norm1 (working - target) + localError.stateError,
    localError.firstError + 2 * (norm1 observed.z * incoming.firstError +
      incoming.stateError * (norm1 observed.d + incoming.firstError)),
    localError.secondError + 2 * ((2 * norm1 observed.d + incoming.firstError) * incoming.firstError +
      (norm1 observed.z * incoming.secondError +
        incoming.stateError * (norm1 observed.q + incoming.secondError)))⟩

noncomputable def prefixBound (observed : ℕ → Jet) (localError : ℕ → Budget)
    (working target : ℂ) : ℕ → Budget
  | 0 => ⟨0, 0, 0⟩
  | n + 1 => (localError n).next (prefixBound observed localError working target n)
      (observed n) working target

theorem prefix_bound_le (observed : ℕ → Jet) (localError : ℕ → Budget) (working target : ℂ)
    (last : ℕ) (hzero : observed 0 = Jet.zero)
    (hlocal : ∀ n, n < last → (localError n).Encloses (observed (n + 1)) ((observed n).step working)) :
    ∀ n, n ≤ last → (prefixBound observed localError working target n).Encloses
      (observed n) (exactJet target n) := by
  intro n
  induction n with
  | zero =>
    intro _
    rw [hzero]
    exact ⟨zero_error _, zero_error _, zero_error _⟩
  | succ n ih =>
    intro h
    obtain ⟨hz, hd, hq⟩ := ih (by omega)
    obtain ⟨lz, ld, lq⟩ := hlocal n (by omega)
    rw [exactJet_succ]
    exact ⟨propagate_error target working _ _ _ _ _ hz lz,
      firstUpdate_error hz hd ld, secondUpdate_error hz hd hq lq⟩

/-- The scheduler works on represented state. Its `step` uses the same
    candidate and precision settings on both runs, including any metadata
    that affects rounding. `start + k` is the index before the next body. -/
def runSteps {State : Type} (step : ℕ → State → State) (start : ℕ) : ℕ → State → State
  | 0, state => state
  | k + 1, state => step (start + k) (runSteps step start k state)

theorem runSteps_append {State : Type} (step : ℕ → State → State) (start m n : ℕ) (state : State) :
    runSteps step start (m + n) state =
      runSteps step (start + m) n (runSteps step start m state) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change step (start + (m + n)) (runSteps step start (m + n) state) =
      step (start + m + n) (runSteps step (start + m) n (runSteps step start m state))
    rw [ih, Nat.add_assoc start m n]

def evaluate {State : Type} (step : ℕ → State → State) (zero supplied : State)
    (start completed : ℕ) : State :=
  runSteps step start (completed - start) (if start = 0 then zero else supplied)

@[simp] theorem evaluate_fresh {State : Type} (step : ℕ → State → State) (zero supplied : State)
    (completed : ℕ) : evaluate step zero supplied 0 completed = runSteps step 0 completed zero := by
  simp [evaluate]

/-- The progress callback before body `index` observes the state after
    `index` completed bodies, including any bodies from before this call. -/
theorem before_body {State : Type} (step : ℕ → State → State) (zero supplied : State)
    {start index : ℕ} (h : start ≤ index) :
    evaluate step zero supplied start (index + 1) =
      step index (evaluate step zero supplied start index) := by
  unfold evaluate
  rw [show index + 1 - start = index - start + 1 by omega, runSteps, Nat.add_sub_of_le h]

theorem checkpoint_resume {State : Type} (step : ℕ → State → State) (zero saved : State)
    {start completed : ℕ} (hpositive : 0 < start) (hcompleted : start ≤ completed)
    (hrestored : saved = runSteps step 0 start zero) :
    evaluate step zero saved start completed = evaluate step zero saved 0 completed := by
  rw [evaluate, ite_eq_right hpositive.ne', hrestored, evaluate_fresh]
  simpa only [Nat.zero_add, Nat.add_sub_of_le hcompleted] using
    (runSteps_append step 0 start (completed - start) zero).symm

theorem evaluate_exact (c : ℂ) (supplied : Jet) (completed : ℕ) :
    evaluate (fun _ => Jet.step c) Jet.zero supplied 0 completed = exactJet c completed := by
  rw [evaluate_fresh]
  induction completed with
  | zero => rfl
  | succ n ih => rw [runSteps, ih, exactJet_succ]

end FractalSharkProofs.ReferenceOrbit.FeatureEndpoint
