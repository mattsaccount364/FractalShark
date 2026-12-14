module
public import FractalSharkProofs.ReferenceOrbit.GPU.EndToEnd

/-! Stop and resume the rounded reference using the states actually fed to dispatch.
The auxiliary derivative used for a near return is a separate shadow recurrence. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Rounded
open FeatureEndpoint Dispatch ParallelOrbit
noncomputable section
variable {c : ℂ} (d : Device c) (s : ℕ → Schedule) (g : ℕ → OutputGrid)
  (rd : ℕ → Jet → ℂ × ℂ)

/-- Extend the mathematical sequence past a stop only to specify the next
decision. No entry beyond the published prefix is available to consumers. -/
def stored (param : ℂ) : ℕ → Jet
  | 0 => Jet.zero
  | 1 => ⟨param,1,0⟩
  | i+2 =>
    let y := (stored param (i+1)).step param
    ⟨(g (i+1)).store y.z,(rd (i+1) y).1,(rd (i+1) y).2⟩

def check (i : ℕ) :=
  let x := stored g rd c i
  Trace.decideStep (d.near i x) (d.escaped i x) (d.issue i x).isSome

def result (param : ℂ) (i : ℕ) (e : Trace.Exit) : Dispatch.Result :=
  ⟨e,List.ofFn (fun j : Fin e.published => (stored g rd param (i+j.val)).z),
    stored g rd param (i+e.completed)⟩

theorem execution (n i : ℕ) (pos : 0 < i) :
    run d s g rd n i (stored g rd c i) =
      result g rd c i (Trace.runFrom (check d g rd) n i) := by
  induction n generalizing i with
  | zero => simp [run,result,Trace.runFrom]
  | succ n ih =>
    by_cases a : d.near i (stored g rd c i) = true
    · simp [run,Trace.runFrom,check,Trace.decideStep,a,result,Trace.terminal,List.ofFn_succ]
      rfl
    by_cases b : d.escaped i (stored g rd c i) = true
    · simp [run,Trace.runFrom,check,Trace.decideStep,a,b,result,Trace.terminal,List.ofFn_succ]
      rfl
    cases h : d.issue i (stored g rd c i) with
    | none => simp [run,Trace.runFrom,check,Trace.decideStep,a,b,h,result,Trace.terminal]
    | some j =>
      obtain ⟨hx,hc⟩ := d.copies _ _ _ h
      have hs : check d g rd i = .advance := by simp [check,Trace.decideStep,a,b,h]
      have he : execute (s i) j = (stored g rd c i).step c := by
        rw [execute_eq,Job.correct,hx,hc]
      rw [run,ite_eq_right a,ite_eq_right b,h,Trace.runFrom,hs]
      simp only [he]
      have next : (⟨(g i).store ((stored g rd c i).step c).z,
          (rd i ((stored g rd c i).step c)).1,(rd i ((stored g rd c i).step c)).2⟩ : Jet)
          = stored g rd c (i+1) := by cases i with
        | zero => omega
        | succ i => rfl
      rw [next,ih _ (by omega)]
      simp only [result,Dispatch.Result.push,Trace.Exit.after,List.ofFn_succ,
        Nat.add_assoc,Nat.add_comm 1]
      rfl

theorem resume (t : ℕ → Schedule) (i a b : ℕ) (pos : 0 < i)
    (ok : ∀ k, k < a → check d g rd (i+k) = .advance) :
    let first := run d s g rd a i (stored g rd c i)
    let last := run d t g rd b (i+a) first.state
    run d s g rd (a+b) i (stored g rd c i) =
      ⟨last.exit.after a,first.entries ++ last.entries,last.state⟩ := by
  have h := Trace.chunk_append _ a 0 i ok
  simp [Trace.runFrom,Trace.Exit.after] at h
  dsimp only
  rw [execution _ _ _ _ _ _ pos,Trace.chunk_append _ _ _ _ ok,execution _ _ _ _ _ _ pos,h]
  dsimp only [result]
  rw [execution _ _ _ _ _ _ (by omega)]
  simp only [result,Trace.Exit.after,List.ofFn_add,Fin.val_natAdd,Nat.add_assoc]
  rfl

variable {α : Type} (ops : Trace.ShadowArithmetic α) (radius : α)
  (project : ℂ → α × α) (initial : α × α)

def derivative (param : ℂ) : ℕ → α × α
  | 0 => initial
  | 1 => initial
  | i+2 => Trace.advanceShadow ops (project (stored g rd param (i+1)).z)
      (derivative param (i+1))

def shadow : Device c where
  issue := d.issue
  copies := d.copies
  near i x := Trace.nearReturnCheck ops radius (project x.z) (derivative g rd ops project initial c i)
  escaped _ x := Trace.escapeCheck ops (project x.z) (project c)

def compare (i : ℕ) :=
  let x := stored g rd c i
  Trace.shadowStep ops radius (project x.z) (derivative g rd ops project initial c i)
    (project c) (d.issue i x).isSome

theorem publication (n : ℕ) :
    output (shadow d g rd ops radius project initial) s g rd n =
      result g rd c 1 (Trace.runFrom (fun i => (compare d g rd ops radius project initial i).1) n 1) := by
  refine (execution _ _ _ _ n 1 (by decide)).trans ?_
  apply congrArg (result g rd c 1)
  apply Trace.run_congr
  intro i _
  simp only [check,shadow,compare,Trace.shadowStep,Trace.decideStep]
  split <;> simp_all
  rfl

end
end FractalSharkProofs.ReferenceOrbit.GPU.Rounded
