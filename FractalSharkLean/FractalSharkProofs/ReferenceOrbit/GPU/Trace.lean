module

public import FractalSharkProofs.ReferenceOrbit.GPU.Orbit
import Mathlib.Tactic.Linarith

/-! The persistent GPU loop stores the current shadow before attempting a
step. Only a completed step or a terminal shadow check counts the sample. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.Trace

inductive Decision where
  | advance
  | nearReturn
  | escape
  | unsupported
  deriving DecidableEq, Repr

inductive Reason where
  | limit
  | nearReturn
  | escape
  | unsupported
  deriving DecidableEq, Repr

def decideStep (nearReturn escape planFits : Bool) : Decision :=
  if nearReturn then .nearReturn else if escape then .escape else
    if planFits then .advance else .unsupported

/-- Arithmetic on the represented shadow components. Reduction is explicit
because an HDR exponent comparison depends on normalized mantissas. -/
structure ShadowArithmetic (α : Type) where
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  abs : α → α
  reduce : α → α
  maxPositive : α → α → α
  less : α → α → Bool
  greater : α → α → Bool
  one : α
  two : α
  escapeLimit : α

def nearReturnCheck {α : Type} (a : ShadowArithmetic α) (radius : α)
    (z d : α × α) : Bool :=
  let orbitMagnitude := a.maxPositive (a.abs (a.reduce z.1)) (a.abs (a.reduce z.2))
  let derivativeMagnitude := a.maxPositive (a.abs (a.reduce d.1)) (a.abs (a.reduce d.2))
  a.less orbitMagnitude (a.reduce (a.mul (a.mul radius derivativeMagnitude) a.two))

def advanceShadow {α : Type} (a : ShadowArithmetic α) (z d : α × α) : α × α :=
  let x := a.reduce z.1
  let y := a.reduce z.2
  let dx := a.reduce d.1
  let dy := a.reduce d.2
  (a.add (a.mul a.two (a.sub (a.mul x dx) (a.mul y dy))) a.one,
    a.mul a.two (a.add (a.mul x dy) (a.mul y dx)))

def escapeCheck {α : Type} (a : ShadowArithmetic α) (z c : α × α) : Bool :=
  let x := a.add (a.reduce z.1) c.1
  let y := a.add (a.reduce z.2) c.2
  a.greater (a.reduce (a.add (a.mul x x) (a.mul y y))) a.escapeLimit

/-- The shadow derivative advances before the escape or plan decision. A
near return leaves both derivative components reduced but unadvanced. -/
def shadowStep {α : Type} (a : ShadowArithmetic α) (radius : α)
    (z d c : α × α) (planFits : Bool) : Decision × (α × α) :=
  if nearReturnCheck a radius z d then (.nearReturn, (a.reduce d.1, a.reduce d.2))
  else (decideStep false (escapeCheck a z c) planFits, advanceShadow a z d)

theorem shadow_priority {α : Type} (a : ShadowArithmetic α) (radius : α)
    (z d c : α × α) (planFits : Bool) (h : nearReturnCheck a radius z d = true) :
    shadowStep a radius z d c planFits = (.nearReturn, (a.reduce d.1, a.reduce d.2)) := by
  simp [shadowStep, h]

structure Exit where
  completed : ℕ
  published : ℕ
  reason : Reason
  deriving DecidableEq, Repr

def Exit.after (result : Exit) (steps : ℕ) : Exit :=
  ⟨steps + result.completed, steps + result.published, result.reason⟩

theorem Exit.after_add (result : Exit) (n m : ℕ) :
    (result.after m).after n = result.after (n + m) := by
  simp [Exit.after, Nat.add_assoc]

def terminal : Decision → Exit
  | .advance => ⟨0, 0, .limit⟩
  | .nearReturn => ⟨0, 1, .nearReturn⟩
  | .escape => ⟨0, 1, .escape⟩
  | .unsupported => ⟨0, 0, .unsupported⟩

def runFrom (checks : ℕ → Decision) : ℕ → ℕ → Exit
  | 0, _ => ⟨0, 0, .limit⟩
  | fuel + 1, start =>
    match checks start with
    | .advance => (runFrom checks fuel (start + 1)).after 1
    | stop => terminal stop

def samples (e : Exit) : List ℕ := List.range (e.published + 1)

def periodMetadata (e : Exit) : ℕ :=
  if e.reason = .nearReturn then e.published + 1 else 0

theorem counts (checks : ℕ → Decision) (fuel start : ℕ) :
    let e := runFrom checks fuel start
    e.completed ≤ e.published ∧ e.published ≤ fuel ∧
      e.published = e.completed + if e.reason = .nearReturn ∨ e.reason = .escape then 1 else 0 := by
  induction fuel generalizing start with
  | zero => simp [runFrom]
  | succ fuel ih =>
    cases h : checks start
    · obtain ⟨hc, hp, he⟩ := ih (start + 1)
      simp only [runFrom, h, Exit.after]
      refine ⟨by omega, by omega, ?_⟩
      omega
    · simp [runFrom, h, terminal]
    · simp [runFrom, h, terminal]
    · simp [runFrom, h, terminal]

theorem run_after_prefix (checks : ℕ → Decision) (n fuel start : ℕ)
    (h : ∀ i, i < n → checks (start + i) = .advance) :
    runFrom checks (n + fuel) start = (runFrom checks fuel (start + n)).after n := by
  induction n generalizing start with
  | zero =>
    simp only [Nat.zero_add, Nat.add_zero]
    generalize runFrom checks fuel start = e
    cases e
    simp [Exit.after]
  | succ n ih =>
    have hfirst := h 0 (Nat.zero_lt_succ n)
    rw [Nat.add_zero] at hfirst
    have hrest : ∀ i, i < n → checks (start + 1 + i) = .advance := by
      intro i hi
      rw [show start + 1 + i = start + (i + 1) by omega]
      exact h (i + 1) (by omega)
    rw [show n + 1 + fuel = n + fuel + 1 by omega, runFrom, hfirst, ih (start + 1) hrest,
      Exit.after_add]
    rw [show start + 1 + n = start + (n + 1) by omega, Nat.add_comm 1 n]

/-- Every earlier check advanced and the reported stopping iterate is the
first non-advance check. A failed plan does not count its staged sample. -/
theorem first_stop (checks : ℕ → Decision) (start i remaining : ℕ)
    (hprefix : ∀ j, j < i → checks (start + j) = .advance)
    (hstop : checks (start + i) ≠ .advance) :
    runFrom checks (i + (remaining + 1)) start = (terminal (checks (start + i))).after i := by
  rw [run_after_prefix checks i _ start hprefix, runFrom]
  cases hd : checks (start + i) <;> simp_all

theorem run_congr (left right : ℕ → Decision) (fuel start : ℕ)
    (agree : ∀ i, i < fuel → left (start + i) = right (start + i)) :
    runFrom left fuel start = runFrom right fuel start := by
  induction fuel generalizing start with
  | zero => rfl
  | succ fuel ih =>
    have hfirst := agree 0 (Nat.zero_lt_succ fuel)
    rw [Nat.add_zero] at hfirst
    have htail : ∀ i, i < fuel → left (start + 1 + i) = right (start + 1 + i) := by
      intro i hi
      rw [show start + 1 + i = start + (i + 1) by omega]
      exact agree (i + 1) (by omega)
    simp only [runFrom, hfirst, ih (start + 1) htail]

/-- Dispatches may be partitioned arbitrarily after an all-advance chunk. -/
theorem chunk_append (checks : ℕ → Decision) (first second start : ℕ)
    (h : ∀ i, i < first → checks (start + i) = .advance) :
    runFrom checks (first + second) start = (runFrom checks second (start + first)).after first :=
  run_after_prefix checks first second start h

theorem published_at (target working : ℂ) (grids : ℕ → OutputGrid) (exit : Exit)
    {n : ℕ} (h : n ∈ samples exit) :
    n ≤ exit.published ∧
      norm1 (renderedOrbit working grids n - orbit target n) ≤ referenceBudget target working grids n := by
  have hn := List.mem_range.mp h
  exact ⟨by omega, rendered_prefix target working grids n⟩

/-- Compare only reached checks. The CPU derivative is the derivative
carried by its own loop, and the GPU decisions can use a different shadow
arithmetic. A plan rejection or an unmatched CPU abort ends correspondence. -/
def MatchesCpu (backend : Backend) (cpu : ShadowChecks) (gpu : ℕ → Decision) :
    ℕ → ℕ → ℕ → ℂ → Prop
  | 0, _, _, _ => True
  | fuel + 1, body, sample, d =>
    let check := checkPeriodicity .enabled cpu sample d
    cpu.abortBefore body = false ∧ backend.observation body = some sample ∧
      gpu sample = decideStep check.1 (cpu.bailout sample) true ∧
      (gpu sample = .advance → MatchesCpu backend cpu gpu fuel (body + 1) (sample + 1) check.2)

def reasonOfCpu : StopReason → Reason
  | .limit => .limit
  | .nearReturn => .nearReturn
  | .bailout => .escape
  | .cancelled => .unsupported

theorem cpu_trace_agrees (backend : Backend) (cpu : ShadowChecks) (gpu : ℕ → Decision)
    (fuel body sample : ℕ) (d : ℂ) (h : MatchesCpu backend cpu gpu fuel body sample d) :
    let c := ReferenceOrbit.runFrom backend .enabled cpu fuel body d
    let g := runFrom gpu fuel sample
    c.entered = body + g.published ∧ reasonOfCpu c.reason = g.reason := by
  induction fuel generalizing body sample d with
  | zero => simp [ReferenceOrbit.runFrom, runFrom, reasonOfCpu]
  | succ fuel ih =>
    obtain ⟨hborder, hobserve, hdecision, hrest⟩ := h
    let check := checkPeriodicity .enabled cpu sample d
    change gpu sample = decideStep check.1 (cpu.bailout sample) true at hdecision
    simp only [ReferenceOrbit.runFrom, hborder, Bool.false_eq_true, ite_false, hobserve, runFrom]
    let cpuExit : LoopExit :=
      if check.1 then ⟨body + 1, check.2, .nearReturn⟩
      else if cpu.bailout sample then ⟨body + 1, check.2, .bailout⟩
      else ReferenceOrbit.runFrom backend .enabled cpu fuel (body + 1) check.2
    let gpuExit : Exit := match gpu sample with
      | .advance => (runFrom gpu fuel (sample + 1)).after 1
      | stop => terminal stop
    change cpuExit.entered = body + gpuExit.published ∧ reasonOfCpu cpuExit.reason = gpuExit.reason
    by_cases hn : check.1 = true
    · have hg : gpu sample = .nearReturn := by simpa [decideStep, hn] using hdecision
      simp [cpuExit, gpuExit, hn, hg, terminal, reasonOfCpu]
    · by_cases hb : cpu.bailout sample = true
      · have hg : gpu sample = .escape := by simpa [decideStep, hn, hb] using hdecision
        simp [cpuExit, gpuExit, hn, hb, hg, terminal, reasonOfCpu]
      · have hg : gpu sample = .advance := by simpa [decideStep, hn, hb] using hdecision
        have hs := ih (body + 1) (sample + 1) check.2 (hrest hg)
        simpa [cpuExit, gpuExit, hn, hb, hg, Exit.after, Nat.add_assoc] using hs

theorem st_samples_agree (cpu : ShadowChecks) (gpu : ℕ → Decision)
    (fuel : ℕ) (h : MatchesCpu .singleThreaded cpu gpu fuel 0 1 1) :
    (ReferenceOrbit.run .singleThreaded .enabled cpu fuel).samples .singleThreaded =
      samples (runFrom gpu fuel 1) := by
  have ha := (cpu_trace_agrees .singleThreaded cpu gpu fuel 0 1 1 h).1
  rw [serial_samples, ReferenceOrbit.run, samples, ha, Nat.zero_add]

theorem mt3_samples_agree (cpu : ShadowChecks) (gpu : ℕ → Decision)
    (fuel : ℕ) (hstart : cpu.abortBefore 0 = false)
    (h : MatchesCpu .mt3 cpu gpu fuel 1 1 1) :
    (ReferenceOrbit.run .mt3 .enabled cpu (fuel + 1)).samples .mt3 =
      samples (runFrom gpu fuel 1) := by
  have ha := (cpu_trace_agrees .mt3 cpu gpu fuel 1 1 1 h).1
  rw [delayed_samples, ReferenceOrbit.run, ReferenceOrbit.runFrom]
  simp only [hstart, Bool.false_eq_true, ite_false, Backend.observation, Nat.zero_add]
  rw [ha, samples, max_eq_right (by omega), Nat.add_comm]

theorem strict_lt_of_margin {x y shadowX shadowY errorX errorY : ℝ}
    (hx : |shadowX - x| ≤ errorX) (hy : |shadowY - y| ≤ errorY)
    (h : x + errorX < y - errorY) :
    shadowX < shadowY := by
  linarith only [(abs_le.mp hx).2, (abs_le.mp hy).1, h]

theorem not_strict_lt_of_margin {x y shadowX shadowY errorX errorY : ℝ}
    (hx : |shadowX - x| ≤ errorX) (hy : |shadowY - y| ≤ errorY)
    (h : y + errorY ≤ x - errorX) :
    ¬ shadowX < shadowY := by
  linarith only [(abs_le.mp hx).1, (abs_le.mp hy).2, h]

/-- Rational bounds can be checked outside the renderer. Overlapping
intervals report an unresolved comparison. -/
structure Enclosure where
  lower : ℚ
  upper : ℚ

def Enclosure.contains (e : Enclosure) (x : ℚ) : Prop := e.lower ≤ x ∧ x ≤ e.upper

def compareEnclosures (x y : Enclosure) : Option Bool :=
  if x.upper < y.lower then some true else
    if y.upper ≤ x.lower then some false else none

theorem comparison_sound {left right : Enclosure} {x y : ℚ} {decision : Bool}
    (hx : left.contains x) (hy : right.contains y)
    (h : compareEnclosures left right = some decision) :
    decide (x < y) = decision := by
  unfold compareEnclosures at h
  split at h
  · rename_i hgap
    cases h
    exact decide_eq_true ((hx.2.trans_lt hgap).trans_le hy.1)
  · split at h
    · rename_i hgap
      cases h
      exact decide_eq_false (not_lt_of_ge ((hy.2.trans hgap).trans hx.1))
    · contradiction

end FractalSharkProofs.ReferenceOrbit.GPU.Trace
