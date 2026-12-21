module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.NewtonPublication

/-! The application checks a completed file with a fresh guarded numerical
endpoint. The caller matches the request, including seed and squared radius.
The separate publication theorem below describes the independent test oracle. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.NewtonResume

-- ChooseDerivPrec_ImaginaStyle. Losing the entire relative window is
-- possible at the zero sentinel and at finite exponents. Keep a full slope
-- there. The local lower bound is positivity, not a fixed minimum, since
-- an ordinary coordinate cap can be smaller than the predictor floor.
def derivative (target minimum : ℕ) (scale exponent : ℤ) : ℕ :=
  let lost := (-(32+exponent)).toNat
  -- P = 256 - scale at a scale-dominated request. A higher user target
  -- imposes the same quarter-width floor using the implied depth P - 256.
  let width := max (max (32-scale).toNat (target-224) / 4) minimum
  if target ≤ lost ∨ width = 0 then target else min width (target-lost)

theorem safe {t : ℕ} (pos : 0 < t) (m : ℕ) (s e : ℤ) :
    0 < derivative t m s e ∧ derivative t m s e ≤ t := by
  unfold derivative
  dsimp only
  split <;> omega

theorem tiny {t : ℕ} {e : ℤ} (low : e + 32 + t ≤ 0) (m : ℕ) (s : ℤ) :
    derivative t m s e = t := by
  unfold derivative
  dsimp only
  split <;> omega

/-- Once the user width dominates, the scale cannot make the slope
arbitrarily narrow. The coordinate exponent cap still applies last. -/
theorem floor {t : ℕ} (m : ℕ) (s e : ℤ) :
    min ((t-224)/4) (t - (-(32+e)).toNat) ≤ derivative t m s e := by
  unfold derivative
  dsimp only
  split <;> omega

theorem ordinary (t m : ℕ) (s e : ℤ) (scale : (t : ℤ) ≤ 256 - s) :
    derivative t m s e =
      let lost := (-(32+e)).toNat
      let width := max ((32-s).toNat/4) m
      if t ≤ lost ∨ width = 0 then t else min width (t-lost) := by
  unfold derivative
  rw [max_eq_left (show t-224 ≤ (32-s).toNat by omega)]

inductive Phase
  | main | final | complete
  deriving DecidableEq, Repr

structure Saved where
  period : ℕ
  target : ℕ
  outer : ℕ
  phase : Phase
  inner : ℕ
  slope : ℕ
  active : ℕ
  recovery : Bool
  deriving Repr

-- CPU/legacy checkpoints use zero for the active GPU width. The
-- derivative is separate. Legal but mismatched combinations replay.
def valid (c : Saved) : Bool :=
  let lo := if c.recovery then c.target else Control.first c.target
  let width := match c.phase with
    | .main => decide (lo ≤ c.active ∧ c.active ≤ c.target)
    | .final => decide (c.active = c.target ∨ c.active = Control.finalWidth c.target)
    | .complete => decide (c.active = c.target)
  decide (0 < c.period ∧ 0 < c.target ∧ c.target ≤ (2^31-1)/2 ∧
    c.outer ≤ 32 ∧ (c.phase = .main → c.outer < 32) ∧ c.inner ≤ c.period ∧
    0 < c.slope ∧ c.slope ≤ c.target+128) && (c.active == 0 || width)

structure Plan where
  outer : ℕ
  phase : Phase
  start : ℕ
  deriving DecidableEq, Repr

-- saved/requested widths are in bits. The request already reflects the
-- selected phase (including four guard limbs for the last evaluation).
def resume (c : Saved) (active slope : ℕ) : Option Plan :=
  if valid c then
    let start := if c.active = active ∧ c.slope = slope then c.inner else 0
    match c.phase with
    | .complete => some ⟨c.outer,.complete,0⟩
    | .final => some ⟨c.outer,.final,start⟩
    | .main => some ⟨if c.inner = 0 then c.outer+1 else c.outer,.main,start⟩
  else none

theorem bounds {c : Saved} {a d : ℕ} {p : Plan} (ok : resume c a d = some p) :
    p.outer ≤ 32 ∧ p.start ≤ c.period ∧ p.phase = c.phase ∧
    (0 < p.start → c.phase ≠ .complete ∧ c.active = a ∧ c.slope = d ∧ p.start = c.inner) := by
  unfold resume at ok
  split at ok
  · rename_i validSave
    have guard := (Bool.and_eq_true_iff.mp validSave).1
    have all := of_decide_eq_true guard
    cases phase : c.phase <;> simp only [phase, Option.some.injEq] at ok <;> subst p <;>
      simp only [phase] at * <;> (try split_ifs) <;> simp_all
  · contradiction

theorem complete {c : Saved} (ok : valid c = true) (h : c.phase = .complete) (a d : ℕ) :
    resume c a d = some ⟨c.outer,.complete,0⟩ := by simp [resume,ok,h]

-- The saved endpoint itself is a valid resume point. This is stronger
-- than just restart equivalence for strict prefixes of the period.
theorem endpoint {c : Saved} (ok : valid c = true) (h : c.phase = .final)
    (last : c.inner = c.period) :
    resume c c.active c.slope = some ⟨c.outer,.final,c.period⟩ := by
  simp [resume,ok,h,last]

theorem replay {α : Type} {c : Saved} {a d : ℕ} {p : Plan}
    (ok : resume c a d = some p) (seed stored : α) (f : α → α)
    (consistent : c.phase ≠ .complete → c.active = a → c.slope = d →
      0 < c.inner → c.inner ≤ c.period → stored = f^[c.inner] seed) :
    let state := if p.start = 0 then seed else stored
    f^[c.period-p.start] state = f^[c.period] seed := by
  obtain ⟨_,le,_,live⟩ := bounds ok
  by_cases zero : p.start = 0
  · simp [zero]
  · obtain ⟨phase,matchA,matchD,idx⟩ := live (by omega)
    have eq := consistent phase matchA matchD (by omega) (by omega)
    rw [← idx] at eq
    simp only [zero, ↓reduceIte,eq,Independent.resume,Nat.add_sub_of_le le]

-- Test oracle only. No hypothesis about the saved orbit or its provenance is needed for
-- the root theorem. It applies in particular to a forged Complete flag.
def publish (c : Saved) (a d : ℕ) (q : FinalAcceptance.Request) (sq : ℚ)
    (g : IntegerScan.G) (attempt : FinalAcceptance.Attempt g) (x : PrecisionEstimate.Parameter)
    (comparisonReady cancelled : Bool) :=
  (resume c a d).isSome && (c.period == q.period && c.target == q.bits) &&
    NewtonPublication.admit q sq g attempt x comparisonReady cancelled

theorem verified {c : Saved} {a d : ℕ} {q : FinalAcceptance.Request} {sq : ℚ}
    {g : IntegerScan.G} {attempt : FinalAcceptance.Attempt g} {x : PrecisionEstimate.Parameter}
    {ready stop : Bool} (h : publish c a d q sq g attempt x ready stop = true) :
    c.period = q.period ∧ c.target = q.bits ∧ stop = false ∧ attempt.completed = true ∧
    NewtonPublication.Valid q sq x := by
  simp only [publish,Bool.and_eq_true,beq_iff_eq] at h
  exact ⟨h.1.2.1,h.1.2.2,NewtonPublication.sound h.2⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.NewtonResume
