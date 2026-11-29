module

public import Mathlib.Data.Nat.Basic

/-! A finite witness for a cycle in the uncompressed CUDA scalar tail.
    Escape terminates an attempted step. An accepted step advances the
    cursor and perturbation components before consuming one unit of fuel. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.ScalarCycle

variable {State : Type}

/-- A fixed transition returns the next complete state only if bailout
    accepts the update. The iteration counter is represented by fuel. -/
def advance (step : State → Option State) : ℕ → State → Option State
  | 0, s => some s
  | n + 1, s => (step s).bind (advance step n)

theorem advance_add (step : State → Option State) (n m : ℕ) (s : State) :
    advance step (n + m) s = (advance step n s).bind (advance step m) := by
  induction n generalizing s with
  | zero => simp [advance]
  | succ n ih =>
    rw [Nat.succ_add]
    cases h : step s with
    | none => simp [advance, h]
    | some next => simpa only [advance, h, Option.bind] using ih next

theorem accepted_prefix (step : State → Option State) (s t : State) {n m : ℕ}
    (h : advance step n s = some t) (hm : m ≤ n) : (advance step m s).isSome = true := by
  have hsplit := advance_add step m (n - m) s
  rw [Nat.add_sub_of_le hm, h] at hsplit
  cases hg : advance step m s with
  | none => simp [hg] at hsplit
  | some _ => rfl

/-- A witnessed safe return to the complete state supplies accepted updates
    for any requested remaining budget. -/
theorem repeat_accepts (step : State → Option State) (s : State) {period : ℕ}
    (hpositive : 0 < period) (hreturn : advance step period s = some s) (fuel : ℕ) :
    (advance step fuel s).isSome = true := by
  induction fuel using Nat.strong_induction_on with
  | ind fuel ih =>
    by_cases h : fuel ≤ period
    · exact accepted_prefix step s s hreturn h
    · have hle : period ≤ fuel := by omega
      have hlt : fuel - period < fuel := by omega
      have heq := advance_add step period (fuel - period) s
      rw [Nat.add_sub_of_le hle, hreturn] at heq
      change advance step fuel s = advance step (fuel - period) s at heq
      rw [heq]
      exact ih _ hlt

/-- For the uncompressed plain binary32 kernel, the cursor identifies the
    reference sample in a fixed table. Retain both raw perturbation words,
    including the sign of zero. Offset and instruction policy are fixed per run. -/
structure Key where
  cursor : ℕ
  deltaX : BitVec 32
  deltaY : BitVec 32
  deriving DecidableEq

structure Witness where
  scalarStart : ℕ
  firstIteration : ℕ
  repeatIteration : ℕ
  cap : ℕ
  referenceSize : ℕ
  first : Key
  repeated : Key

def Witness.Valid (w : Witness) : Prop :=
  w.scalarStart ≤ w.firstIteration ∧ w.firstIteration < w.repeatIteration ∧
  w.repeatIteration ≤ w.cap ∧ w.first.cursor + 1 < w.referenceSize ∧ w.first = w.repeated

/-- The native observation supplies an accepted path between the two recorded
    endpoints. Lean checks equality, ordering, and the readable cursor and
    proves that all remaining updates are accepted.

    View 26 motivates the test of this premise. The float probes at
    (97,78) and (128,65) reached 500,000,000, and the corresponding double
    probes escaped. The checkpoint search found no matching key and left
    recurrence unresolved. `ViewPrecisionWitness.view26_cap_escape` checks
    the observed terminal guards, and `ScalarEscape` gives a checked finite
    example with pairwise distinct states. -/
theorem Witness.reaches_cap (w : Witness) (step : Key → Option Key) (h : w.Valid)
    (hrun : advance step (w.repeatIteration - w.firstIteration) w.first = some w.repeated) :
    (advance step (w.cap - w.firstIteration) w.first).isSome = true := by
  have hperiod : 0 < w.repeatIteration - w.firstIteration := Nat.sub_pos_of_lt h.2.1
  rw [← h.2.2.2.2] at hrun
  exact repeat_accepts step w.first hperiod hrun _

end FractalSharkProofs.ReferenceOrbit.GPU.ScalarCycle
