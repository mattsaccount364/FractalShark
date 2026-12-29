module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapBall
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A sufficient integer certificate for a rounded HDR binary64
component with an unrestricted binary exponent in the supported range.
A binade edge or midpoint inside the ball gives an inconclusive result.
The returned integer is the signed projected value times the grid scale. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapWord
section

open GPU.Research IntegerScan ReturnMapBall SampleConversion

/-- Determine the binade and the nearest signed grid integer. A tie
cannot pass the strict final test, so tie-breaking in the proposal
cannot affect an accepted result. -/
def cell (g : G) (n rad : ℤ) : Option ℤ :=
  let j := n.natAbs.log2 - 52
  let e := (j:ℤ) + 53 - g.fractionBits
  let s := (2:ℤ)^j
  let k := (2*n+s) >>> (j+1)
  if -268435454 ≤ e ∧ e ≤ 2147483646 ∧
      2^52*s + rad ≤ |n| ∧ |n| + rad < 2^53*s ∧
      2*(|k*s-n| + rad) < s then some (k*s) else none

theorem rounded_grid (x h : ℝ) : ∃ k : ℤ, rounded x h = k*h := by
  have near : ∃ j : ℤ, nearestEven |x| h = j*h := by
    unfold nearestEven
    dsimp only
    split
    · exact ⟨_,rfl⟩
    · exact ⟨⌊|x|/h⌋ + 1,by push_cast; rfl⟩
  obtain ⟨j,hj⟩ := near
  unfold rounded
  rw [hj]
  split
  · exact ⟨-j,by simp⟩
  · exact ⟨j,rfl⟩

theorem nearest {x h : ℝ} {k : ℤ} (hp : 0 < h)
    (inside : |(k:ℝ)*h-x| < h/2) : rounded x h = (k:ℝ)*h := by
  obtain ⟨j,hj⟩ := rounded_grid x h
  have err := rounded_error x hp
  rw [hj] at err ⊢
  have close := (abs_sub_le ((k:ℝ)*h) x ((j:ℝ)*h)).trans_lt
    (show |(k:ℝ)*h-x|+|x-(j:ℝ)*h| < h by rw [abs_sub_comm x];linarith)
  rw [← sub_mul,abs_mul,abs_of_pos hp,← Int.cast_sub,← Int.cast_abs] at close
  have small : ((|k-j|:ℤ):ℝ) < 1 := (mul_lt_mul_iff_left₀ hp).mp (by rwa [one_mul])
  have one : |k-j| < 1 := by exact_mod_cast small
  obtain ⟨_,_⟩ := abs_lt.mp one
  rw [show j = k by omega]

variable {g : G} {n rad w : ℤ} {x : ℝ}

/-- Binade and nearest-cell inequalities after scaling by U = 2^bits.
The same proof covers either sign and cancellation near zero. -/
theorem on_grid {j : ℕ} {k : ℤ} (input : component g n rad x)
    (lower : (2:ℤ)^52*2^j + rad ≤ |n|)
    (upper : |n| + rad < (2:ℤ)^53*2^j)
    (close : 2*(|k*2^j-n| + rad) < (2:ℤ)^j) :
    (2:ℝ)^52*(2^j/(unit g:ℝ)) ≤ |x| ∧ |x| < (2:ℝ)^53*(2^j/(unit g:ℝ)) ∧
    |(k:ℝ)*(2^j/(unit g:ℝ))-x| < (2^j/(unit g:ℝ))/2 := by
  have hu : 0 < (unit g:ℝ) := by unfold unit; positivity
  have err := component_error input
  have diff := (abs_abs_sub_abs_le _ _).trans err
  rw [abs_mul,abs_of_pos hu] at diff
  have lo : (2:ℝ)^52*2^j + rad ≤ |(n:ℝ)| := by exact_mod_cast lower
  have hi : |(n:ℝ)| + rad < (2:ℝ)^53*2^j := by exact_mod_cast upper
  have ct : 2*(|(k:ℝ)*2^j-n| + rad) < (2:ℝ)^j := by exact_mod_cast close
  refine ⟨?_,?_,?_⟩
  · rw [← mul_div_assoc,div_le_iff₀ hu]
    linarith only [lo,(abs_le.mp diff).2]
  · rw [← mul_div_assoc,lt_div_iff₀ hu]
    linarith only [hi,(abs_le.mp diff).1]
  · have h := (abs_sub_le ((k:ℝ)*2^j) n (x*(unit g:ℝ))).trans (add_le_add_right err _)
    rw [← mul_div_assoc,div_sub' hu.ne',mul_comm (unit g:ℝ) x,abs_div,abs_of_pos hu,
      div_right_comm,div_lt_div_iff_of_pos_right hu]
    linarith only [h,ct]

theorem sound (input : component g n rad x) (pass : cell g n rad = some w) :
    convert .hdr64 x = some (IntegerScan.read g w : ℝ) := by
  let j := n.natAbs.log2 - 52
  let e := (j:ℤ) + 53 - g.fractionBits
  let k := (2*n+(2:ℤ)^j) >>> (j+1)
  simp only [cell] at pass
  split at pass
  · rename_i ok
    obtain ⟨low,high,lo,hi,margin⟩ := ok
    obtain ⟨a,b,close⟩ := on_grid (j := j) (k := k) input lo hi margin
    have step : (2:ℝ)^j / (unit g:ℝ) = (2:ℝ)^(e-53) := by
      rw [show e-53 = (j:ℤ)-g.fractionBits by unfold e;omega,zpow_sub₀ (by norm_num)]
      simp [unit]
    rw [step] at a b close
    have join (d : ℕ) : (2:ℝ)^d * (2:ℝ)^(e-53) = (2:ℝ)^((d:ℤ)+(e-53)) := by
      rw [zpow_add₀ (by norm_num),zpow_natCast]
    rw [join,show ((52:ℕ):ℤ)+(e-53) = e-1 by omega] at a
    rw [join,show ((53:ℕ):ℤ)+(e-53) = e by omega] at b
    have id := exponent_of_bin a b
    have nonzero : x ≠ 0 := abs_pos.mp ((zpow_pos (by norm_num) _).trans_le a)
    have wval : w = k * (2:ℤ)^j := (Option.some.inj pass).symm
    have round := nearest (zpow_pos (by norm_num) _) close
    rw [convert,ite_eq_right nonzero,id,wval,scaled_value]
    have valid : -268435454 ≤ e ∧ e ≤ 2147483646 := ⟨low,high⟩
    simp only [finish,extract,Format.extractionUnit,Format.extractionShift,Format.narrows,
      Format.isHdr,ite_eq_left valid,ite_true,Bool.false_eq_true,ite_false]
    rw [round,← step]
    push_cast
    congr 1
    ring
  · contradiction

abbrev Words := ℤ × ℤ

def words (g : G) (u : Ball) : Option Words :=
  match cell g u.mid.x u.rad, cell g u.mid.y u.rad with
  | some x, some y => some (x,y)
  | _, _ => none

def PairAgrees (x y : ℂ) : Prop :=
  convert .hdr64 x.re = convert .hdr64 y.re ∧ convert .hdr64 x.im = convert .hdr64 y.im

theorem pair_sound {u : Ball} {z : ℂ} {s : Words} (input : u.contains g z)
    (pass : words g u = some s) :
    convert .hdr64 z.re = some (IntegerScan.read g s.1 : ℝ) ∧
    convert .hdr64 z.im = some (IntegerScan.read g s.2 : ℝ) := by
  unfold words at pass
  cases first : cell g u.mid.x u.rad <;> cases second : cell g u.mid.y u.rad <;>
    simp [first,second] at pass
  subst s
  exact ⟨sound (components input).1 first,sound (components input).2 second⟩

theorem read_injective (g : G) :
    Function.Injective (fun n => (IntegerScan.read g n : ℝ)) := by
  intro a b h
  dsimp only at h
  rw [scaled_value,scaled_value] at h
  have hp : (unit g:ℝ) ≠ 0 := by unfold unit; positivity
  exact_mod_cast (div_left_inj₀ hp).mp h

theorem compare {u v : Ball} {z t : ℂ} {s p : Words}
    (hz : u.contains g z) (ht : v.contains g t)
    (left : words g u = some s) (right : words g v = some p) :
    PairAgrees z t ↔ s = p := by
  obtain ⟨zx,zy⟩ := pair_sound hz left
  obtain ⟨tx,ty⟩ := pair_sound ht right
  rw [PairAgrees,zx,zy,tx,ty,Option.some.injEq,Option.some.injEq]
  exact ⟨fun h => Prod.ext (read_injective g h.1) (read_injective g h.2),
    fun h => by rw [h];exact ⟨rfl,rfl⟩⟩

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapWord
