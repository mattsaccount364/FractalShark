module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Qualification
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.OperandPlan
public import FractalSharkProofs.ReferenceOrbit.GPU.Protocol
import Mathlib.Tactic.Ring

/-! A guarded transform consumes the original aligned operands once.
Signed columns are formed before the transform. No decision depends on
a scene or on a benchmark precision. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.PackedState
open Published Qualification
open Montgomery (prime)

def slots (a : OperandPlan.Frame) (w : ℕ) :=
  max (Production.span w a.limbs (OperandPlan.offset a.x (OperandPlan.common a.x a.y)))
      (Production.span w a.limbs (OperandPlan.offset a.y (OperandPlan.common a.x a.y)))

theorem fits {w n gap x m : ℕ} (hw : 0 < w) (input : x < 2^(32*n))
    (space : Production.span w n gap ≤ m) : x*2^gap < (2^w)^m := by
  have lo := (rounds_le hw).mp (le_refl (rounds (32*n) w))
  have hi := (rounds_le hw).mp (le_refl (rounds gap w))
  have bound := Nat.mul_le_mul_right w space
  rw [Production.span,Nat.add_mul] at bound
  rw [← pow_mul,Nat.mul_comm w m]
  apply lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right input (by positivity : 0 < 2^gap))
  rw [← pow_add]
  exact Nat.pow_le_pow_right (by decide) (by omega)

theorem resources {a : OperandPlan.Frame} {w s k : ℕ} {signed : Bool}
    (present : a.x.isSome || a.y.isSome)
    (ok : OperandPlan.trial a w signed = .ok s k) :
    let m := slots a w + signed.toNat
    m+(m-1) ≤ 2^s ∧ 2*m*(digitLimit signed w * digitLimit signed w) ≤ (prime-1)/2 ∧
    s ≤ a.maxStage ∧ a.valid s ∧ k ≤ 2^a.maxStage/2+4 ∧ Production.tokens k a.threads ≤ 2^30 := by
  obtain ⟨size,st,valid,room,limbs,tok⟩ := OperandPlan.admitted ok
  have re := (le_max_left (OperandPlan.counts a w signed).re
    (OperandPlan.counts a w signed).im).trans ((le_max_left _ _).trans size)
  have common : OperandPlan.common a.y a.x = OperandPlan.common a.x a.y := by
    cases a.y <;> cases a.x <;> simp [OperandPlan.common,min_comm]
  simp only [OperandPlan.counts, present, ite_true, OperandPlan.extent, common,
    max_add_add_right] at re
  have bound := (Nat.mul_le_mul_right _ (le_max_left _ _)).trans room
  simp only [OperandPlan.extent, common, max_add_add_right, sq] at bound
  refine ⟨?_,bound,st,valid,limbs,tok⟩
  dsimp [slots]
  omega

-- The bound needed here is for two real products, not a derivative.
-- The caller supplies the actual guarded support from resources.
def aligned (s w n x y shift : ℕ) (negX negY signed : Bool) (cx cy : ℤ)
    (hw : 0 < w) (width : w = 16 ∨ Packing.Gather w)
    (hx : x < (2^w)^n) (hy : y < (2^w)^n)
    (lo : 1 ≤ s) (hi : s ≤ 25)
    (support : n+signed.toNat+(n+signed.toNat-1) ≤ 2^s)
    (room : 2*(n+signed.toNat)*(digitLimit signed w * digitLimit signed w) ≤ (prime-1)/2) :
    Published.Frame w s (n+signed.toNat) (digitLimit signed w) :=
  ⟨source s w n x signed negX hw hx,source s w n y signed negY hw hy,shift,cx,cy,
    support,lo,hi,width,by rw [two_mul,add_mul] at room; exact room⟩

def store (bits : ℕ) (p : ℤ × ℤ) :=
  (Production.normalize bits p.1,Production.normalize bits p.2)

theorem result (s w n x y shift bits : ℕ) (negX negY signed : Bool) (cx cy : ℤ)
    (hw : 0 < w) (width : w = 16 ∨ Packing.Gather w)
    (hx : x < (2^w)^n) (hy : y < (2^w)^n)
    (lo : 1 ≤ s) (hi : s ≤ 25)
    (support : n+signed.toNat+(n+signed.toNat-1) ≤ 2^s)
    (room : 2*(n+signed.toNat)*(digitLimit signed w * digitLimit signed w) ≤ (prime-1)/2)
    (q : ParallelOrbit.Schedule) :
    let X := if negX then -(x:ℤ) else x
    let Y := if negY then -(y:ℤ) else y
    store bits ((aligned s w n x y shift negX negY signed cx cy hw width hx hy lo hi support room).execute q)
      = store bits ((X*X-Y*Y)*2^shift+cx,2*X*Y*2^shift+cy) := by
  dsimp only
  rw [Published.step]
  simp only [Published.Frame.ideal,aligned,sourceValue]

theorem chop_error (x : ℤ) (u : ℕ) (pos : 0 < u) :
    |x-Dispatch.chop x u*u| < (u:ℤ) := by
  have h : (0:ℤ) < u := by omega
  unfold Dispatch.chop
  split
  · rw [neg_mul, mul_comm, show x - -((u:ℤ)*(-x / u)) = -((-x)%u) by rw [Int.emod_def]; ring,abs_neg,
        abs_of_nonneg (Int.emod_nonneg _ h.ne')]
    exact Int.emod_lt_of_pos _ h
  · rw [mul_comm,← Int.emod_def,abs_of_nonneg (Int.emod_nonneg _ h.ne')]
    exact Int.emod_lt_of_pos _ h

theorem disagreement (x y truth : ℤ) (u v : ℕ) (hx : |x-truth| ≤ (u:ℤ)) (hy : |y-truth| ≤ (v:ℤ)) :
    |x-y| ≤ (u:ℤ)+v := by
  rw [show x-y = (x-truth)-(y-truth) by ring]
  exact (abs_sub _ _).trans (add_le_add hx hy)

-- A generation denotes the interval between two initialization fences.
-- It is a ghost index, not an additional field in the device descriptor.
-- Reads-from is constrained by the device and block scope proofs in Protocol.
inductive Action
  | reset | publish (part batch status payload : ℕ) | cancel

structure Slot where
  openForWork : Bool
  payload : Option (ℕ × ℕ)

def transition (count : ℕ) (x : Slot) : Action → Slot
  | .reset => ⟨true,none⟩
  | .cancel => ⟨false,none⟩
  | .publish p b s v =>
    if x.openForWork && b < count && s < 4 then
      ⟨true,some (Protocol.packedStatus (Protocol.token p b count) s,v)⟩ else x

theorem stale (count : ℕ) (before after : List Action) (x y : Slot) :
    (before ++ .reset :: after).foldl (transition count) x =
      after.foldl (transition count) (transition count y .reset) := by
  rw [List.foldl_append,List.foldl_cons]
  rfl

theorem cancelled (count : ℕ) (xs : List Action) (h : Action.reset ∉ xs) :
    xs.foldl (transition count) ⟨false,none⟩ = ⟨false,none⟩ := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    cases a <;> simp [transition] at h ⊢
    all_goals exact ih h

theorem identify {i j a b count old status value : ℕ} (ha : a < count) (hb : b < count)
    (h1 : old < 4) (h2 : status < 4)
    (ok : (transition count ⟨true,none⟩ (.publish i a old value)).payload =
      some (Protocol.packedStatus (Protocol.token j b count) status,value)) :
    i = j ∧ a = b ∧ old = status := by
  simp [transition,ha,h1] at ok
  exact Protocol.same_publication ha hb h1 h2 ok

-- Prohibit blindly using the whole padded half-transform as the number
-- of contributing products. The safe terminal case has to be checked.
theorem cliff :
    2*16383*(2^24*2^24) ≤ (prime-1)/2 ∧
    (prime-1)/2 < 2*16384*(2^24*2^24) ∧
    Production.span 25 11892 26578 + 1 = 16287 := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.PackedState
