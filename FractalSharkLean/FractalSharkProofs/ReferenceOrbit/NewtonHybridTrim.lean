module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridReplay
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Different retained widths for the two derivatives. The value
continues on the original integer grid. The discarded bits are charged
after every update, including the training coefficients. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridTrim
section

open FeatureEndpoint NewtonHybridReplay ReturnMapBall ReturnMapSeries
open scoped NewtonHybridJet
open GPU.Research.IntegerScan (G unit pair)

/-- Within one complex derivative, real and imaginary components share
a shift but retain independent signs. All widths exclude the sign. -/
structure Widths where
  slope : ℕ
  curvature : ℕ

def dropBits (w : Ball) (keep : ℕ) :=
  max w.mid.x.natAbs.log2 w.mid.y.natAbs.log2 + 1 - keep

def signed (n : ℤ) (drop : ℕ) : ℤ :=
  let mag := (n.natAbs >>> drop : ℕ)
  if n < 0 then -(mag:ℤ) else mag

def cut (n : ℤ) (drop : ℕ) := signed n drop * 2^drop

def trim (w : Ball) (keep : ℕ) : Ball :=
  let j := dropBits w keep
  if j = 0 then w
  else ⟨⟨cut w.mid.x j, cut w.mid.y j⟩,w.rad+2*2^j⟩

theorem fits (n : ℤ) (keep j : ℕ) (space : n.natAbs.log2 + 1 ≤ keep + j) :
    (signed n j).natAbs < 2^keep := by
  have small := Nat.lt_log2_self (n := n.natAbs)
  have h := Nat.pow_le_pow_right (show 0 < 2 by decide) space
  rw [pow_add _ keep j] at h
  have bound := (Nat.div_lt_iff_lt_mul (show 0 < 2^j by positivity)).mpr (small.trans_le h)
  unfold signed
  simp only [Nat.shiftRight_eq_div_pow]
  split <;> simp only [Int.natAbs_neg,Int.natAbs_natCast] <;> exact bound

theorem widths (w : Ball) (keep : ℕ) :
    let j := dropBits w keep
    (signed w.mid.x j).natAbs < 2^keep ∧ (signed w.mid.y j).natAbs < 2^keep := by
  unfold dropBits
  exact ⟨fits _ _ _ (by omega),fits _ _ _ (by omega)⟩

theorem component (g : G) (n : ℤ) (j : ℕ) :
    |(GPU.Research.IntegerScan.read g (cut n j):ℝ)-(GPU.Research.IntegerScan.read g n:ℝ)| ≤
      2^j/(unit g:ℝ) := by
  have hp : 0 < (unit g:ℝ) := by unfold unit; positivity
  have small := HybridReturnMap.discard_low n.natAbs j
  let a := n.natAbs / 2^j * 2^j
  have hlo : (a:ℤ) ≤ (n.natAbs:ℤ) := by exact_mod_cast small.1
  have hhi : (n.natAbs:ℤ) < (a:ℤ)+2^j := by exact_mod_cast small.2
  have h : |cut n j-n| ≤ 2^j := by
    simp only [cut,signed,Nat.shiftRight_eq_div_pow]
    have ha : (a:ℤ) = (n.natAbs/2^j:ℕ)*((2:ℤ)^j) := by
      unfold a
      push_cast
      rfl
    have low : (↑(n.natAbs / 2^j) : ℤ) * (2 : ℤ)^j ≤ (n.natAbs : ℤ) := by
      simpa only [ha] using hlo
    have rest : (n.natAbs : ℤ) < (↑(n.natAbs / 2^j) : ℤ) * (2 : ℤ)^j + (2 : ℤ)^j := by
      simpa only [ha] using hhi
    split <;> simp only [neg_mul,abs_le] <;> omega
  rw [scaled_value,scaled_value,← sub_div,abs_div,abs_of_pos hp]
  apply div_le_div_of_nonneg_right _ hp.le
  exact_mod_cast h

theorem trim_ok {w : Ball} {g : G} {z : ℂ} (hw : w.contains g z) (keep : ℕ) :
    (trim w keep).contains g z := by
  unfold trim
  dsimp only
  split
  · exact hw
  · let j := dropBits w keep
    let mid := (pair g ⟨cut w.mid.x j,cut w.mid.y j⟩).value
    have shift : ‖mid-(pair g w.mid).value‖ ≤ 2*(2^j/(unit g:ℝ)) :=
      HybridReturnMap.complex_window (component g w.mid.x j) (component g w.mid.y j)
    refine (norm_sub_le_norm_sub_add_norm_sub mid (pair g w.mid).value z).trans
      ((add_le_add shift hw).trans_eq ?_)
    rw [scaled_value,scaled_value]
    push_cast
    ring

def retain (w : Option Widths) (x : Box) : Box :=
  match w with
  | none => x
  | some b => ⟨x.z,trim x.d b.slope,trim x.q b.curvature⟩

def row (w : Option Widths) (x : Series Box) : Series Box :=
  ⟨retain w x.base,retain w x.linear,retain w x.quad,retain w x.cubic⟩

variable {g : G} {x p : Box} {z c : Jet}

theorem retain_ok (w : Option Widths) (hx : x.contains g z) :
    (retain w x).contains g z := by
  cases w with
  | none => exact hx
  | some b => exact ⟨hx.1,trim_ok hx.2.1 _,trim_ok hx.2.2 _⟩

theorem row_ok (w : Option Widths) {u : Series Box} {s : Series Jet} (hu : covers g u s) :
    covers g (row w u) s :=
  ⟨retain_ok w hu.1,retain_ok w hu.2.1,retain_ok w hu.2.2.1,retain_ok w hu.2.2.2⟩

def step (g : G) (p : Box) (w : Option Widths) (x : Box) :=
  retain w (NewtonHybridReplay.next g p x)

theorem continue_ok (w : Option Widths) (hp : p.contains g c) (hx : x.contains g z)
    (n : ℕ) : ((step g p w)^[n] x).contains g (follow c z n) := by
  induction n with
  | zero => exact hx
  | succ n ih =>
    rw [Function.iterate_succ_apply',follow]
    exact retain_ok w (add_ok (pow_ok ih) hp)

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridTrim
