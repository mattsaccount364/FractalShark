module

public import FractalSharkProofs.ReferenceOrbit.GPU.Iteration
public import FractalSharkProofs.ReferenceOrbit.GPU.Raster
public import FractalSharkProofs.ReferenceOrbit.SingleThreaded.Exact
public import FractalSharkProofs.ReferenceOrbit.MT3.Exact
import Mathlib.Tactic.Ring

/-! A state-dependent device loop. A successful pack has to copy its input,
never to predict the next state. A missing pack represents an unsupported plan.
The ancillary periodicity shadow is separate from the mathematical jet. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Dispatch
open FeatureEndpoint Iteration
noncomputable section

inductive Job where
  | origin (c : ℂ)
  | transform {s m n : ℕ} (f : Frame s m n)

def Job.before : Job → Jet
  | .origin _ => Jet.zero
  | .transform f => f.before

def Job.parameter : Job → ℂ
  | .origin c => c
  | .transform f => f.c

/-- The fresh four-way path has no products but must still add one.
On the orbit-only path the first two cases both just copy c. -/
def Job.execute : Job → Jet
  | .origin c => ⟨c, 1, 0⟩
  | .transform f => f.fourWay

theorem Job.correct (j : Job) : j.execute = j.before.step j.parameter := by
  cases j with
  | origin c => simp [execute, before, parameter, Jet.zero, Jet.step, firstUpdate, secondUpdate]
  | transform f => exact four_way f

structure Device (c : ℂ) where
  issue : ℕ → Jet → Option Job
  copies : ∀ i x j, issue i x = some j → j.before = x ∧ j.parameter = c
  near : ℕ → Jet → Bool
  escaped : ℕ → Jet → Bool

structure Result where
  exit : Trace.Exit
  entries : List ℂ
  state : Jet

def Result.push (z : ℂ) (r : Result) : Result :=
  ⟨r.exit.after 1, z :: r.entries, r.state⟩

variable {c : ℂ} (d : Device c)

def run : ℕ → ℕ → Jet → Result
  | 0, _, x => ⟨⟨0, 0, .limit⟩, [], x⟩
  | fuel+1, i, x =>
    if d.near i x then ⟨Trace.terminal .nearReturn, [x.z], x⟩
    else if d.escaped i x then ⟨Trace.terminal .escape, [x.z], x⟩
    else match d.issue i x with
      | none => ⟨Trace.terminal .unsupported, [], x⟩
      | some j => (run fuel (i+1) j.execute).push x.z

def decision (i : ℕ) : Trace.Decision :=
  let x := exactJet c i
  Trace.decideStep (d.near i x) (d.escaped i x) (d.issue i x).isSome

def specification (i : ℕ) (e : Trace.Exit) : Result :=
  ⟨e, List.ofFn (fun j : Fin e.published => orbit c (i+j.val)), exactJet c (i+e.completed)⟩

theorem prepend (i : ℕ) (e : Trace.Exit) :
    (specification (c := c) (i+1) e).push (orbit c i) = specification (c := c) i (e.after 1) := by
  cases e with
  | mk a b r =>
    simp only [specification, Result.push, Trace.Exit.after, Nat.one_add b, List.ofFn_succ,
      Nat.add_assoc, Nat.add_comm 1]
    rfl

/-- The same induction identifies the published array, the exact internal
jet, the first stopping branch and both counters. -/
theorem run_spec (fuel i : ℕ) :
    run d fuel i (exactJet c i) =
      specification (c := c) i (Trace.runFrom (decision d) fuel i) := by
  induction fuel generalizing i with
  | zero => simp [run, specification, Trace.runFrom]
  | succ fuel ih =>
    by_cases a : d.near i (exactJet c i) = true
    · simp [run, Trace.runFrom, decision, Trace.decideStep, a, specification, Trace.terminal,
        List.ofFn_succ]
      rfl
    by_cases b : d.escaped i (exactJet c i) = true
    · simp [run, Trace.runFrom, decision, Trace.decideStep, a, b, specification, Trace.terminal,
        List.ofFn_succ]
      rfl
    cases h : d.issue i (exactJet c i) with
    | none =>
      simp [run, Trace.runFrom, decision, Trace.decideStep, a, b, h, specification, Trace.terminal]
    | some j =>
      obtain ⟨hx, hc⟩ := d.copies _ _ _ h
      have he : j.execute = exactJet c (i+1) := by
        rw [Job.correct, hx, hc, exactJet_succ]
      simp only [run, a, b, h, Bool.false_eq_true, ite_false, he, ih, Trace.runFrom]
      have hd : decision d i = .advance := by simp [decision, Trace.decideStep, a, b, h]
      rw [hd]
      exact prepend i _

def render (fuel : ℕ) : Result := run d fuel 1 ⟨c, 1, 0⟩

theorem render_spec (fuel : ℕ) :
    render d fuel = specification (c := c) 1 (Trace.runFrom (decision d) fuel 1) := by
  have h : exactJet c 1 = ⟨c,1,0⟩ := by
    simp [exactJet, exactDerivative, exactSecond, secondUpdate, orbit]
  rw [render, ← h, run_spec]

theorem published (fuel : ℕ) :
    0 :: (render d fuel).entries =
      List.ofFn (fun j : Fin ((render d fuel).exit.published+1) => orbit c j.val) := by
  rw [render_spec]
  simp only [specification, List.ofFn_succ, Nat.one_add]
  rfl

theorem published_at (fuel i : ℕ) (h : i ≤ (render d fuel).exit.published) :
    (0 :: (render d fuel).entries)[i]? = some (orbit c i) := by
  rw [published, List.getElem?_eq_getElem (by simp; omega), List.getElem_ofFn]

theorem uninterrupted (fuel start : ℕ)
    (h : ∀ k, k < fuel → decision d (start+k) = .advance) :
    run d fuel start (exactJet c start) = specification (c := c) start ⟨fuel,fuel,.limit⟩ := by
  rw [run_spec]
  have ha := Trace.run_after_prefix (decision d) fuel 0 start h
  simp only [Nat.add_zero, Trace.runFrom, Trace.Exit.after] at ha
  rw [ha]

/-- Endpoints at a chunk boundary are consumed once, in the next chunk. -/
theorem resume (start a b : ℕ) (h : ∀ k, k < a → decision d (start+k) = .advance) :
    let first := run d a start (exactJet c start)
    let second := run d b (start+a) first.state
    run d (a+b) start (exactJet c start) =
      ⟨second.exit.after a, first.entries ++ second.entries, second.state⟩ := by
  dsimp only
  rw [uninterrupted d a start h, run_spec, Trace.chunk_append _ _ _ _ h]
  dsimp only [specification]
  rw [run_spec]
  simp only [specification, Trace.Exit.after, List.ofFn_add, Fin.val_natAdd,
    Nat.add_assoc]
  rfl

/-- Lossless delivery of the actual published list, including the host origin. -/
def delivered (fuel : ℕ) : ScalarRebase.Prefix :=
  ⟨(render d fuel).exit.published,
    fun i => (0 :: (render d fuel).entries)[i.val]?.getD 0, rfl⟩

theorem delivered_eq (fuel : ℕ) (i : Fin ((delivered d fuel).last+1)) :
    (delivered d fuel).sample i = orbit c i.val := by
  change (0 :: (render d fuel).entries)[i.val]?.getD 0 = _
  rw [published_at d fuel _ (Nat.le_of_lt_succ i.isLt)]
  rfl

theorem residual_zero (fuel : ℕ) (i : Fin (delivered d fuel).last) :
    (delivered d fuel).residual c i = 0 := by
  rw [ScalarRebase.Prefix.residual, delivered_eq, delivered_eq, Fin.val_succ,
    Fin.val_castSucc, orbit, sub_self]

/-- A short reference may be traversed repeatedly. Only one successor
is required. The result also identifies the first escaping value. -/
theorem render_pixel (fuel limit : ℕ) (target : ℂ) (live : 0 < (delivered d fuel).last) :
    (ScalarRebase.run ScalarRebase.exact (target-c) limit
      (⟨0, ⟨0,live⟩, 0⟩ : ScalarRebase.State (delivered d fuel))).observed =
    ScalarRebase.direct target limit 0 := by
  apply ScalarRebase.run_exact c target (residual_zero d fuel)
  simp [ScalarRebase.State.value, delivered_eq, orbit]

theorem serial_agreement (fuel : ℕ) :
    0 :: (render d fuel).entries =
      SingleThreaded.exactPrefix c (render d fuel).exit.published := by
  rw [published, SingleThreaded.exactPrefix_eq]

end
end FractalSharkProofs.ReferenceOrbit.GPU.Dispatch
