module

public import FractalSharkProofs.ReferenceOrbit.GPU.Dispatch
public import FractalSharkProofs.ReferenceOrbit.GPU.Layout
public import FractalSharkProofs.ReferenceOrbit.GPU.ParallelCarry
import Mathlib.Data.Nat.Log
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Constructive packing from signed integers, including the residual
bit of an alignment shift. Lengths are in B16 digits, stages are log₂ N. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Plan
open Spectral FusedCarry
noncomputable section

def digits : ℕ → ℕ → List ℤ
  | 0, _ => []
  | n+1, a => ↑(a % 65536) :: digits n (a / 65536)

theorem digits_spec (n a : ℕ) :
    (digits n a).length = n ∧ Bounded (digits n a) 65535 ∧
    (a < 65536^n → polynomial (digits n a) = a) := by
  induction n generalizing a with
  | zero => simp [digits, polynomial, Bounded]; omega
  | succ n ih =>
    obtain ⟨l,b,h⟩ := ih (a/65536)
    rw [digits]
    refine ⟨by simp [l], ?_, ?_⟩
    · intro x hx
      rcases List.mem_cons.mp hx with rfl | hr
      · omega
      · exact b _ hr
    · intro ha
      rw [pow_succ] at ha
      rw [polynomial, h ((Nat.div_lt_iff_lt_mul (by decide : 0 < 65536)).mpr ha)]
      omega

structure Component (limbs : ℕ) where
  mant : ℤ
  exp : ℤ
  fits : mant.natAbs < 2^(32*limbs)

variable {l : ℕ}

def Component.real (a : Component l) : ℝ := (a.mant:ℝ)*2^a.exp
def common (a b : Component l) :=
  if a.mant = 0 then b.exp else if b.mant = 0 then a.exp else min a.exp b.exp

def shift (a : Component l) (e : ℤ) : ℕ := if a.mant = 0 then 0 else (a.exp-e).toNat
def width (a : Component l) (e : ℤ) := Packing.packedWidth l (shift a e)
def span (a b : Component l) := max (width a (common a b)) (width b (common a b))

def signed (a : Component l) (e : ℤ) :=
  (digits (width a e) (a.mant.natAbs * 2^shift a e)).map
    ((if a.mant < 0 then (-1:ℤ) else 1) * ·)

theorem signed_bound (a : Component l) (e : ℤ) : Bounded (signed a e) 65535 := by
  have h := (digits_spec (width a e) (a.mant.natAbs * 2^shift a e)).2.1
  unfold signed
  split <;> exact (h.scale _).weaken (by decide)

def input (a : Component l) (e : ℤ) (s m : ℕ) (len : width a e ≤ m)
    (fit : m ≤ 2^s) (hs : s ≤ 25) : Input s m where
  words := signed a e
  bins k := (Field.inputScale s : K) * Montgomery.radix *
    Layout.scheduled s (s/2) (root s) (Layout.samples (signed a e)) k
  len := by rw [signed, List.length_map, (digits_spec _ _).1]; exact len
  small := signed_bound a e
  eq k := Layout.scheduled_forward s (s/2) k (signed a e)
    (by rw [signed, List.length_map, (digits_spec _ _).1]; exact len.trans fit) (by omega) hs

theorem signed_value (a : Component l) (e : ℤ) :
    polynomial (signed a e) = a.mant * 2^shift a e := by
  have hn : a.mant.natAbs * 2^shift a e < 65536^width a e :=
    Packing.packed_width l _ _ a.fits
  rw [signed, polynomial_scale, (digits_spec _ _).2.2 hn, Nat.cast_mul, Nat.cast_pow,
    Nat.cast_ofNat, ← mul_assoc]
  congr 1
  split <;> omega

theorem decode (a : Component l) (e : ℤ) (h : a.mant ≠ 0 → e ≤ a.exp) :
    (polynomial (signed a e) : ℝ)*2^e = a.real := by
  rw [signed_value, Int.cast_mul, Int.cast_pow, Int.cast_ofNat, mul_assoc]
  by_cases z : a.mant = 0
  · simp [z, Component.real]
  · rw [shift, ite_eq_right z, Iteration.shift_cancel (h z)]
    rfl

/-- Stage selection includes the active minimum imposed by the workspace. -/
def stages (minimum required : ℕ) := max minimum (Nat.clog 2 required)

theorem minimal (minimum required t : ℕ) :
    stages minimum required ≤ t ↔ minimum ≤ t ∧ required ≤ 2^t := by
  rw [stages, max_le_iff, Nat.clog_le_iff_le_pow (by decide : 1 < 2)]

def required (m n : ℕ) := max (m + (m-1)) (m + (n-1))

theorem fits (minimum m n : ℕ) :
    let s := stages minimum (required m n)
    minimum ≤ s ∧ m + (m-1) ≤ 2^s ∧ m + (n-1) ≤ 2^s := by
  have h := (minimal minimum (required m n) _).mp le_rfl
  exact ⟨h.1,max_le_iff.mp h.2⟩

theorem cache_slot {minimum required capacity : ℕ} (h : stages minimum required ≤ capacity) :
    stages minimum required - minimum < capacity - minimum + 1 ∧
    minimum + (stages minimum required - minimum) = stages minimum required := by
  have := ((minimal minimum required _).mp le_rfl).1
  omega

theorem capacity_mono {minimum required old new : ℕ}
    (h : stages minimum required ≤ old) (more : old ≤ new) :
    stages minimum required ≤ new := h.trans more

theorem work_limbs (bits : ℕ) :
    bits + 64 ≤ 32*((bits+31)/32+2) ∧ 32*((bits+31)/32+2) < bits + 96 := by omega

structure Request (limbs : ℕ) where
  x : Component limbs
  y : Component limbs
  dx : Component limbs
  dy : Component limbs
  q : ℂ
  cx : Iteration.Linear
  cy : Iteration.Linear

variable (r : Request l)
def Request.s := stages 1 (required (span r.x r.y) (span r.dx r.dy))

theorem state_fit : span r.x r.y ≤ 2^r.s := by
  have h : span r.x r.y + (span r.x r.y - 1) ≤ 2^r.s := (fits 1 _ _).2.1
  omega

theorem derivative_fit (pos : 0 < l) : span r.dx r.dy ≤ 2^r.s := by
  have h : span r.x r.y + (span r.dx r.dy - 1) ≤ 2^r.s := (fits 1 _ _).2.2
  have w : 0 < span r.x r.y := by unfold span width Packing.packedWidth; omega
  omega

def Request.frame (pos : 0 < l) (ok : r.s ≤ 25) :
    Iteration.Frame r.s (span r.x r.y) (span r.dx r.dy) where
  x := input r.x _ _ _ (le_max_left _ _) (state_fit r) ok
  y := input r.y _ _ _ (le_max_right _ _) (state_fit r) ok
  dx := input r.dx _ _ _ (le_max_left _ _) (derivative_fit r pos) ok
  dy := input r.dy _ _ _ (le_max_right _ _) (derivative_fit r pos) ok
  e := common r.x r.y
  de := common r.dx r.dy
  q := r.q
  cx := r.cx
  cy := r.cy
  lo := (fits 1 _ _).1
  hi := ok
  zz := (fits 1 _ _).2.1
  zd := (fits 1 _ _).2.2

def Request.jet : FeatureEndpoint.Jet :=
  ⟨⟨r.x.real, r.y.real⟩, ⟨r.dx.real,r.dy.real⟩, r.q⟩

theorem common_left (a b : Component l) (h : a.mant ≠ 0) : common a b ≤ a.exp := by
  simp [common, h]
  split <;> simp

theorem common_right (a b : Component l) (h : b.mant ≠ 0) : common a b ≤ b.exp := by
  simp [common, h]
  split <;> simp

theorem packed_before (pos : 0 < l) (ok : r.s ≤ 25) : (r.frame pos ok).before = r.jet := by
  simp only [Iteration.Frame.before, Request.frame, input, Request.jet,
    decode _ _ (common_left _ _), decode _ _ (common_right _ _)]

theorem packed_step (pos : 0 < l) (ok : r.s ≤ 25) :
    (r.frame pos ok).fourWay = r.jet.step ⟨r.cx.real, r.cy.real⟩ := by
  rw [Iteration.four_way, packed_before]
  rfl

theorem scaled_digit {a b : ℕ} (ha : a < 65536) (hb : b < Montgomery.radix) :
    (Packing.scaledB16 a b : K) = (a : K)*b := by
  rw [Packing.scaled_b16_eq _ _ ha hb, ZMod.natCast_mod, Nat.cast_mul]

end
end FractalSharkProofs.ReferenceOrbit.GPU.Plan
