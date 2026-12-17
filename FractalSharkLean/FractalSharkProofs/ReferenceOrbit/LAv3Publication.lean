module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.WindowPublication
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelBlocks
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! The three reference projections and the fourth encoding-only control
in LAAccuracy_ProjectedRows. Distinguish local sample error from the
behavior of an iterated, thresholded computation. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Publication
open GPU.Research.WindowPublication

-- A nonzero significand has 53 leading bits, 11 remaining window
-- bits and a tail smaller than B. Only a sticky test of the *unread*
-- bits can distinguish the two nearest-even rules at the midpoint.
def sticky (q k : ℕ) (extra : Bool) :=
  if k > 1024 ∨ (k = 1024 ∧ (extra ∨ q%2 = 1)) then q+1 else q

theorem project (q k r : ℕ) :
    sticky q k false = window q k ∧ sticky q k (r != 0) = nearest q k r := by
  simp only [sticky,window,up,nearest,bne_iff_ne]
  split_ifs <;> simp_all <;> omega

theorem strict (q k r B : ℕ) (tail : r < B) (diff : window q k ≠ nearest q k r) :
    let x := q*(2048*B)+k*B+r
    distance (nearest q k r*(2048*B)) x + 2*r = distance (window q k*(2048*B)) x := by
  obtain ⟨rfl,even,nonzero⟩ := (discrepancy q k r).mp diff
  clear diff
  have no : window q 1024 = q := by simp [window,up,even]
  have yes : nearest q 1024 r = q+1 := by simp [nearest,nonzero]
  dsimp only
  rw [no,yes,Nat.add_mul q,Nat.one_mul]
  generalize q * (2048 * B) = a
  unfold distance
  omega

-- At the output scale the exact nearest point minimizes distance to
-- every integer significand, including either side of a binade carry.
theorem closest (q k r B m : ℕ) (bin : k < 2048) (tail : r < B) :
    let x := q*(2048*B)+k*B+r
    distance (nearest q k r*(2048*B)) x ≤ distance (m*(2048*B)) x ∧
    distance (nearest q k r*(2048*B)) x ≤ 1024*B := by
  have ceiling := Nat.mul_le_mul_right B (show k ≤ 2047 by omega)
  have side : m*(2048*B) ≤ q*(2048*B) ∨ (q+1)*(2048*B) ≤ m*(2048*B) :=
    (le_or_gt m q).imp (fun h => Nat.mul_le_mul_right _ h) (fun h => Nat.mul_le_mul_right _ h)
  rw [Nat.add_mul q,Nat.one_mul] at side
  have choice := exact_decision q k r B tail
  simp only [distance,nearest] at choice ⊢
  split_ifs at *
  all_goals try simp only [Nat.add_mul,Nat.one_mul]
  all_goals omega

-- frexp stores [1/2,1) and the normalized representation stores [1,2).
-- A rounding carry into the next binade is represented canonically.
def normalize (q : ℕ) (e : ℤ) :=
  if q = 2^53 then ((2:ℕ)^52,e+1) else (q,e)

def unpack (w : ℕ × ℤ) : ℚ := w.1/2^52 * (2:ℚ)^w.2

theorem encoding (q : ℕ) (e : ℤ) (lo : 2^52 ≤ q) (hi : q ≤ 2^53) :
    let w := normalize q e
    2^52 ≤ w.1 ∧ w.1 < 2^53 ∧ unpack w = (q:ℚ)/2^53 * 2^(e+1) := by
  dsimp only [normalize]
  split
  · next h => subst q; norm_num [unpack]
  · next h =>
    refine ⟨lo,lt_of_le_of_ne hi h,?_⟩
    simp only [unpack,zpow_add₀ (by norm_num : (2:ℚ) ≠ 0),zpow_one]
    ring

theorem signed (a b scale : ℚ) (positive : 0 < scale) :
    |(-a)*scale-(-b)*scale| = |a-b| * scale := by
  rw [← sub_mul,abs_mul,abs_of_pos positive,neg_sub_neg,abs_sub_comm]

-- The sensitivity is exact for a single mathematical perturbation
-- step with identical delta and dc. It does not bound subsequent LA
-- branch choices or the accumulated deviations of an actual kernel.
noncomputable section
def perturb (z d c : ℂ) := (2*z+d)*d+c

theorem response (z w d c : ℂ) :
    ‖perturb z d c-perturb w d c‖ = 2*‖z-w‖*‖d‖ := by
  rw [show perturb z d c-perturb w d c = 2*(z-w)*d by unfold perturb; ring,
    norm_mul,norm_mul]
  norm_num

theorem composed (a b c d u v : ℂ) :
    (a+u)*(b+v)+c+d-(a*b+c) = u*b + a*v + u*v + d := by ring

-- A common guard threshold cannot be inferred from a small ulp bound.
-- It is sufficient to prove an actual positive distance from the gate.
theorem gate {a b threshold margin : ℝ} (err : |a-b| ≤ margin)
    (slack : margin < |a-threshold|) : a < threshold ↔ b < threshold := by
  rcases abs_le.mp err with ⟨x,y⟩
  rcases lt_abs.mp slack with l|l <;> constructor <;> intro h <;> linarith

end

-- The cap is a successful prefix, even when the next value escapes.
-- Include the input sample identity in an agreement check.
structure Verdict where
  id : ℕ
  count : ℕ
  escaped : Bool
  deriving DecidableEq, Repr

def decided (v : Verdict) (limit : ℕ) :=
  if v.escaped then v.count < limit else v.count = limit

theorem consensus {v w : Verdict} {cap : ℕ} (a : decided v cap) (b : decided w cap)
    (id : v.id = w.id) (same : v.count = w.count) : v = w := by
  obtain ⟨i,x,s⟩ := v
  obtain ⟨j,y,t⟩ := w
  cases s <;> cases t <;> simp [decided] at * <;> omega

/-- The independent CPU experiment looks at twelve low bits of the
64-bit magnitude. The twelfth bit is the parity of the retained integer. -/
theorem mask (q k : ℕ) (bin : k < 2048) :
    (2048*q+k)%4096 = 1024 ↔ k = 1024 ∧ q%2 = 0 := by
  omega

/-- B is the radix of the omitted suffix. B=1 means no omitted bits.
The expensive divisibility query is confined to potential even ties. -/
def guarded (q k r B : ℕ) :=
  if 1 < B ∧ (2048*q+k)%4096 = 1024 then
    if 0 < r then q+1 else window q k
  else window q k

theorem guarded_exact (q k r B : ℕ) (bin : k < 2048) (tail : r < B) :
    guarded q k r B = nearest q k r := by
  unfold guarded
  simp only [mask q k bin]
  by_cases h : window q k = nearest q k r
  · have no := mt (discrepancy q k r).mpr (not_not.mpr h)
    split_ifs <;> first | exact h | omega
  · obtain ⟨rfl,even,nz⟩ := (discrepancy q k r).mp h
    have above : 1 < B := by omega
    simp [nearest,above,even,nz]

/-- No deterministic function of the leading window alone can reproduce
both answers when an even tie may hide at least one more bit. -/
theorem missing_bit (q : ℕ) (even : q%2 = 0) (pick : ℕ → ℕ) :
    pick (2048*q+1024) ≠ nearest q 1024 0 ∨
      pick (2048*q+1024) ≠ nearest q 1024 1 := by
  simp [nearest,even]
  omega

end FractalSharkProofs.ReferenceOrbit.LAv3.Publication
