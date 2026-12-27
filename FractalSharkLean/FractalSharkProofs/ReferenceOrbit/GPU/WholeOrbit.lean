module

public import FractalSharkProofs.ReferenceOrbit.GPU.Plan
public import FractalSharkProofs.ReferenceOrbit.MT9.Karatsuba
public import FractalSharkProofs.ReferenceOrbit.SimpleReplay
public import FractalSharkProofs.ReferenceOrbit.ImaginaReplay
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Common sample semantics for a packed GPU job, a signed split product,
the expanded CPU update and the serial executable prefix. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.WholeOrbit
open Plan Dispatch FeatureEndpoint
noncomputable section

variable {l : ℕ} {c : ℂ}

/-- An encoder supplies only a lossless representation of the incoming
jet and parameter. Failure to fit terminates dispatch before consumption. -/
structure Encoding (c : ℂ) (x : Jet) (l : ℕ) where
  request : Request l
  fits : request.s ≤ 25
  state : request.jet = x
  parameter : (⟨request.cx.real,request.cy.real⟩ : ℂ) = c

def machine (pos : 0 < l) (pack : ∀ _ : ℕ, ∀ x, Option (Encoding c x l))
    (near escaped : ℕ → Jet → Bool) : Device c where
  near := near
  escaped := escaped
  issue i x := (pack i x).map fun a => Job.transform (a.request.frame pos a.fits)
  copies := by
    intro i x j hj
    obtain ⟨a,_,rfl⟩ := Option.map_eq_some_iff.mp hj
    exact ⟨(packed_before _ _ _).trans a.state, a.parameter⟩

/-- The no-stop specialization only needs encodability through the
requested finite prefix. No hypothesis concerns arithmetic results. -/
theorem packed_orbit (pos : 0 < l) (pack : ∀ _ : ℕ, ∀ x, Option (Encoding c x l))
    (fuel : ℕ) (ok : ∀ i, 1 ≤ i → i ≤ fuel → (pack i (exactJet c i)).isSome = true) :
    let d := machine pos pack (fun _ _ => false) (fun _ _ => false)
    0 :: (render d fuel).entries = SingleThreaded.exactPrefix c fuel ∧
    (render d fuel).state = exactJet c (fuel+1) ∧
    (render d fuel).exit = ⟨fuel, fuel, .limit⟩ := by
  let d := machine pos pack (fun _ _ => false) (fun _ _ => false)
  have h : ∀ i, i < fuel → decision d (1+i) = .advance := by
    intro i hi
    simp [decision, Trace.decideStep, d, machine, ok (1+i) (by omega) (by omega)]
  have he : render d fuel = specification (c := c) 1 ⟨fuel,fuel,.limit⟩ := by
    have h₁ : exactJet c 1 = ⟨c,1,0⟩ := by
      simp [exactJet, exactDerivative, exactSecond, secondUpdate, orbit]
    rw [render, ← h₁, uninterrupted d fuel 1 h]
  change 0 :: (render d fuel).entries = _ ∧ (render d fuel).state = _ ∧ (render d fuel).exit = _
  rw [serial_agreement, he]
  simp [specification, Nat.one_add]

/-- Restore the two binary points after the signed integer worker assembly. -/
def splitMul (cut : ℕ) (x y : Component l) : ℝ :=
  (MT9.signedAssembly cut x.mant y.mant : ℝ) * 2^(x.exp+y.exp)

theorem splitMul_eq (cut : ℕ) (x y : Component l) : splitMul cut x y = x.real*y.real := by
  rw [splitMul, MT9.signedAssembly_eq, Int.cast_mul, zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
  unfold Component.real
  ring

def workers (cut : ℕ) (r : Request l) : ℂ :=
  ⟨splitMul cut r.x r.x - splitMul cut r.y r.y + r.cx.real,
    2 * splitMul cut r.x r.y + r.cy.real⟩

theorem backends (cut : ℕ) (r : Request l) (pos : 0 < l) (fit : r.s ≤ 25) :
    let f := r.frame pos fit
    workers cut r = MT3.exactStep f.c f.before.z ∧
    MT3.exactStep f.c f.before.z = SingleThreaded.exactStep f.c f.before.z ∧
    SingleThreaded.exactStep f.c f.before.z = f.twoWay := by
  dsimp only
  rw [Iteration.two_way, fusedOrbit_eq, SingleThreaded.exactStep_eq]
  refine ⟨?_, MT3.exactStep_eq _ _, rfl⟩
  rw [packed_before]
  simp only [workers, splitMul_eq, MT3.exactStep, pow_two, Request.jet, Iteration.Frame.c,
    Request.frame]

variable (d : Device c) (fuel : ℕ)

/-- Copy arbitrary waypoints from the actual GPU output list. -/
def Copied (t : SimpleReplay.Table ℂ 0) : Prop :=
  t.last = (render d fuel).exit.published ∧
  ∀ j, j < t.count → (0 :: (render d fuel).entries)[t.index j]? = some (t.value j)

theorem decompressed {t : SimpleReplay.Table ℂ 0} (copy : Copied d fuel t) (i : ℕ) (hi : i ≤ t.last) :
    t.read (SingleThreaded.exactStep c) i = orbit c i := by
  have h := t.predecessor_covers i
  refine (SimpleReplay.encoder_segment_matches t _ (orbit c) _ i h ?_ ?_).symm
  · have e := copy.2 _ h.1
    rw [published_at d fuel _ (h.2.1.trans (hi.trans_eq copy.1))] at e
    exact Option.some.inj e
  · intro k _ _
    rw [SingleThreaded.exactStep_eq, orbit]

theorem sequential {t : SimpleReplay.Table ℂ 0} (copy : Copied d fuel t)
    (cache : SimpleReplay.Cache ℂ) (valid : cache.Valid t (SingleThreaded.exactStep c))
    (next : cache.sample + 1 ≤ t.last) :
    (cache.next t (SingleThreaded.exactStep c)).value = orbit c (cache.sample+1) := by
  rw [SimpleReplay.Cache.sequential_read valid, decompressed d fuel copy _ next]

def replayed (t : SimpleReplay.Table ℂ 0) (copy : Copied d fuel t) : ScalarRebase.Prefix :=
  ⟨t.last, fun i => t.read (SingleThreaded.exactStep c) i.val,
    decompressed d fuel copy 0 (Nat.zero_le _)⟩

def components (ref delta offset : ℂ) : ℂ :=
  let a := 2*ref.re + delta.re
  let b := 2*ref.im + delta.im
  ⟨delta.re*a - delta.im*b + offset.re, delta.re*b + delta.im*a + offset.im⟩

theorem components_eq : components = ScalarRebase.deltaStep := by
  funext ref delta offset
  apply Complex.ext <;> simp [components, ScalarRebase.deltaStep, Complex.mul_re, Complex.mul_im]

def scalar : ScalarRebase.Arithmetic := ⟨components, (· + ·), Complex.normSq⟩

/-- The sample location is arbitrary. Both escape attempt and count
are preserved through the decoder, rewinds and workspace changes. -/
theorem compressed_pixel (t : SimpleReplay.Table ℂ 0) (copy : Copied d fuel t)
    (live : 0 < t.last) (pixel : ℂ) (cap : ℕ) :
    (ScalarRebase.run scalar (pixel-c) cap
      (⟨0, ⟨0,live⟩, 0⟩ : ScalarRebase.State (replayed d fuel t copy))).observed =
      ScalarRebase.direct pixel cap 0 := by
  have he : scalar = ScalarRebase.exact := by rw [scalar, components_eq]; rfl
  rw [he]
  apply ScalarRebase.run_exact c pixel
  · intro r
    change t.read _ (r.val+1) - ((t.read _ r.val)^2 + c) = 0
    have h : r.val < t.last := r.isLt
    rw [decompressed d fuel copy _ h, decompressed d fuel copy _ h.le, orbit, sub_self]
  · change t.read _ 0 + 0 = orbit pixel 0
    rw [decompressed d fuel copy 0 (by omega), orbit, orbit, zero_add]

/-- A real, nonzero full-orbit fixture. The derivative alternates too.
The second derivative is read exactly by the separate HDR path here. -/
def unitDigit (x : ℤ) (h : x.natAbs ≤ 1) : Component 1 :=
  ⟨x, 0, h.trans_lt (by decide)⟩

def periodRequest (phase : Bool) (q : ℂ) : Request 1 :=
  ⟨if phase then unitDigit (-1) (by decide) else unitDigit 0 (by decide),
    unitDigit 0 (by decide),
    if phase then unitDigit 1 (by decide) else unitDigit (-1) (by decide),
    unitDigit 0 (by decide), q, ⟨[-1],0⟩, Iteration.zero⟩

theorem period_jet (n : ℕ) :
    (orbit (-1) n = -1 ∧ exactDerivative (-1) n = 1) ∨
      (1 ≤ n ∧ orbit (-1) n = 0 ∧ exactDerivative (-1) n = -1) ∨ n = 0 := by
  induction n with
  | zero => exact Or.inr (Or.inr rfl)
  | succ n ih =>
    rcases ih with ⟨hz,hd⟩ | ⟨_,hz,hd⟩ | rfl
    · norm_num [exactDerivative, orbit, hz, hd]
    · norm_num [exactDerivative, orbit, hz, hd]
    · norm_num [exactDerivative, orbit]

theorem representable (n : ℕ) (h : 1 ≤ n) :
    Nonempty (Encoding (-1) (exactJet (-1) n) 1) := by
  rcases period_jet n with ⟨hz,hd⟩ | ⟨_,hz,hd⟩ | hn
  · refine ⟨periodRequest true (exactSecond (-1) n), ?_, ?_, ?_⟩
    · change (periodRequest true 0).s ≤ 25
      decide +kernel
    · simp [Request.jet, periodRequest, exactJet, unitDigit, Component.real, hz, hd]
      constructor <;> apply Complex.ext <;> simp
    · apply Complex.ext <;> simp [periodRequest, Iteration.Linear.real, Iteration.zero, FusedCarry.value]
  · refine ⟨periodRequest false (exactSecond (-1) n), ?_, ?_, ?_⟩
    · change (periodRequest false 0).s ≤ 25
      decide +kernel
    · simp [Request.jet, periodRequest, exactJet, unitDigit, Component.real, hz, hd]
      constructor <;> apply Complex.ext <;> simp
    · apply Complex.ext <;> simp [periodRequest, Iteration.Linear.real, Iteration.zero, FusedCarry.value]
  · omega

def encoder (param : ℂ) (width : ℕ) (_i : ℕ) (x : Jet) : Option (Encoding param x width) := by
  classical
  exact if h : Nonempty (Encoding param x width) then some (Classical.choice h) else none

theorem period_two_full (fuel : ℕ) :
    let dev := machine (by decide : 0 < 1) (encoder (-1) 1) (fun _ _ => false) (fun _ _ => false)
    0 :: (render dev fuel).entries = SingleThreaded.exactPrefix (-1) fuel ∧
    (render dev fuel).state = exactJet (-1) (fuel+1) ∧
    (render dev fuel).exit = ⟨fuel,fuel,.limit⟩ := by
  apply packed_orbit
  intro i hi _
  simp [encoder, representable i hi]

end
end FractalSharkProofs.ReferenceOrbit.GPU.WholeOrbit
