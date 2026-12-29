module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapReplay
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Rigorous bit ranges for the continuation experiment. Integer
square-root proposals are checked by squaring, and every comparison
against a power of two is made on integers. No floating-point logarithm
or unverified rounding of a very small coordinate enters the result. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapMagnitude
section

open GPU.Research IntegerScan ReturnMapBall ReturnMapSeries ReturnMapReplay

def difference (u v : Ball) : Ball :=
  ⟨⟨u.mid.x-v.mid.x,u.mid.y-v.mid.y⟩,u.rad+v.rad⟩

variable {g : G} {u v : Ball} {x y : ℂ} {k : ℤ}

theorem difference_ok (hu : u.contains g x) (hv : v.contains g y) :
    (difference u v).contains g (x-y) := by
  have mid : pair g (difference u v).mid = FractalSharkProofs.DirectPrecision.ReturnMap.sub
      (pair g u.mid) (pair g v.mid) := by
    simp [difference,pair,IntegerScan.read,FractalSharkProofs.DirectPrecision.ReturnMap.sub,
      sub_div]
  rw [Ball.contains,mid,FractalSharkProofs.DirectPrecision.ReturnMap.value_sub,sub_sub_sub_comm]
  refine (norm_sub_le _ _).trans ((add_le_add hu hv).trans_eq ?_)
  simp [difference,IntegerScan.read,add_div]

def square (w : Ball) : ℤ := w.mid.x^2 + w.mid.y^2

def fits (w : Ball) (q : ℤ) : Prop :=
  0 ≤ q ∧ q^2 ≤ square w ∧ square w < (q+1)^2

instance (w : Ball) (q : ℤ) : Decidable (fits w q) := by
  unfold fits
  infer_instance

theorem mid_square (g : G) (w : Ball) :
    (‖(pair g w.mid).value‖ * (unit g:ℝ))^2 = (square w:ℝ) := by
  have h : (unit g:ℝ) ≠ 0 := by unfold unit; positivity
  rw [mul_pow,← Complex.normSq_eq_norm_sq,Complex.normSq_apply]
  simp only [pair,PrecisionEstimate.Parameter.value,scaled_value,square]
  push_cast
  field_simp

theorem bound (hu : u.contains g x) (fit : fits u k) :
    (k:ℝ)-u.rad ≤ ‖x‖ * (unit g:ℝ) ∧ ‖x‖ * (unit g:ℝ) < (k:ℝ)+1+u.rad := by
  let m := ‖(pair g u.mid).value‖ * (unit g:ℝ)
  have hm : 0 ≤ m := by unfold m; positivity
  have hp : 0 < (unit g:ℝ) := by unfold unit; positivity
  have hk : 0 ≤ (k:ℝ) := by exact_mod_cast fit.1
  have lo : (k:ℝ)^2 ≤ m^2 := by
    unfold m; rw [mid_square]; exact_mod_cast fit.2.1
  have hi : m^2 < ((k:ℝ)+1)^2 := by
    unfold m; rw [mid_square]; exact_mod_cast fit.2.2
  have l : (k:ℝ) ≤ m := le_of_sq_le_sq lo hm
  have h : m < (k:ℝ)+1 := by nlinarith only [hi,hk,hm]
  have near := (abs_norm_sub_norm_le _ _).trans hu
  rw [scaled_value,le_div_iff₀ hp,← abs_of_pos hp,← abs_mul,sub_mul] at near
  change |m - ‖x‖ * (unit g:ℝ)| ≤ (u.rad:ℝ) at near
  constructor <;> linarith only [l,h,(abs_le.mp near).1,(abs_le.mp near).2]

/-- Compare two norms in common grid units. Positive and negative
exponents use the same cross multiplication. -/
def bracket (top bottom : Ball) (e : ℤ) : Bool :=
  let t := ((square top).toNat.sqrt : ℤ)
  let b := ((square bottom).toNat.sqrt : ℤ)
  let num := (2:ℤ)^e.toNat
  let den := (2:ℤ)^(-e).toNat
  decide (fits top t ∧ fits bottom b ∧ bottom.rad < b ∧
    num*(b+1+bottom.rad) ≤ den*(t-top.rad) ∧
    den*(t+1+top.rad) ≤ 2*num*(b-bottom.rad))

def relative (exact estimate : Ball) (e : ℤ) : Bool :=
  bracket (difference estimate exact) exact e

theorem dyadic (e : ℤ) : (2:ℝ)^e = (2:ℝ)^e.toNat / (2:ℝ)^(-e).toNat := by
  rw [← zpow_natCast, ← zpow_natCast,← zpow_sub₀ (by norm_num),
    show (e.toNat:ℤ)-(-e).toNat = e by omega]

def Bin (x y : ℂ) (e : ℤ) : Prop :=
  0 < ‖y‖ ∧ (2:ℝ)^e < ‖x‖/‖y‖ ∧ ‖x‖/‖y‖ < (2:ℝ)^(e+1)

theorem bracket_ok (hu : u.contains g x) (hv : v.contains g y) (pass : bracket u v k = true) :
    Bin x y k := by
  let t := ((square u).toNat.sqrt : ℤ)
  let b := ((square v).toNat.sqrt : ℤ)
  let num := (2:ℝ)^k.toNat
  let den := (2:ℝ)^(-k).toNat
  simp only [bracket,decide_eq_true_eq] at pass
  obtain ⟨ht,hb,above,low,high⟩ := pass
  obtain ⟨xt,xu⟩ := bound hu ht
  obtain ⟨yt,yu⟩ := bound hv hb
  have hp : 0 < (unit g:ℝ) := by unfold unit; positivity
  have hy' : (v.rad:ℝ) < b := by exact_mod_cast above
  have hy : 0 < ‖y‖ := by
    have pos := (sub_pos.mpr hy').trans_le yt
    exact pos_of_mul_pos_left pos hp.le
  have hn : 0 < num := by unfold num; positivity
  have hd : 0 < den := by unfold den; positivity
  have lo : num*((b:ℝ)+1+v.rad) ≤ den*((t:ℝ)-u.rad) := by
    unfold num den t b
    exact_mod_cast low
  have hi : den*((t:ℝ)+1+u.rad) ≤ 2*num*((b:ℝ)-v.rad) := by
    unfold num den t b
    exact_mod_cast high
  have first := ((mul_lt_mul_of_pos_left yu hn).trans_le lo).trans_le
    (mul_le_mul_of_nonneg_left xt hd.le)
  have last := ((mul_lt_mul_of_pos_left xu hd).trans_le hi).trans_le
    (mul_le_mul_of_nonneg_left yt (by positivity))
  rw [← mul_assoc,← mul_assoc den] at first
  rw [← mul_assoc den,← mul_assoc (2*num)] at last
  refine ⟨hy,?_,?_⟩
  · rw [dyadic,div_lt_div_iff₀ hd hy,mul_comm ‖x‖]
    exact (mul_lt_mul_iff_left₀ hp).mp first
  · rw [zpow_add₀ (by norm_num),zpow_one,dyadic,mul_comm _ (2:ℝ),← mul_div_assoc,
      div_lt_div_iff₀ hy hd,mul_comm ‖x‖]
    exact (mul_lt_mul_iff_left₀ hp).mp last

theorem relative_ok (hu : u.contains g x) (hv : v.contains g y) (pass : relative u v k = true) :
    Bin (y-x) x k := bracket_ok (difference_ok hv hu) hu pass

/-- Apply the same bound separately to each truncation. The base is
the independently continued direct orbit, including for the final row. -/
def row (q : Series Ball) (a b h : ℤ) : Bool :=
  relative q.base q.linear a && relative q.base q.quad b && relative q.base q.cubic h

def Range (q : Series ℂ) (a b h : ℤ) : Prop :=
  Bin (q.linear-q.base) q.base a ∧ Bin (q.quad-q.base) q.base b ∧ Bin (q.cubic-q.base) q.base h

theorem row_ok {q : Series Ball} {data : Series ℂ} {a b h : ℤ}
    (hu : q.covers g data) (pass : row q a b h = true) : Range data a b h := by
  simp only [row,Bool.and_eq_true] at pass
  exact ⟨relative_ok hu.1 hu.2.1 pass.1.1,relative_ok hu.1 hu.2.2.1 pass.1.2,
    relative_ok hu.1 hu.2.2.2 pass.2⟩

/-- Diagnostic exponent proposal. Only successful brackets count.
A ratio too close to a power of two can be undecidable on this grid. -/
def locate (u v : Ball) : Option ℤ :=
  let guess := ((upperInt u.mid).natAbs.log2:ℤ) - (upperInt v.mid).natAbs.log2
  [guess,guess-1,guess+1].find? (bracket u v)

theorem locate_ok (hu : u.contains g x) (hv : v.contains g y) (pass : locate u v = some k) :
    Bin x y k := bracket_ok hu hv (List.find?_some pass)

/-- Separate the growth in *absolute* endpoint error from the
amplification due solely to division by a smaller reference value. -/
theorem split {u v z t : ℂ} (hu : u ≠ 0) (hz : z ≠ u) (hv : v ≠ 0) :
    (‖t-v‖/‖v‖) / (‖z-u‖/‖u‖) = (‖t-v‖/‖z-u‖) * (‖u‖/‖v‖) := by
  field_simp [norm_ne_zero_iff.mpr hu,norm_ne_zero_iff.mpr (sub_ne_zero.mpr hz),
    norm_ne_zero_iff.mpr hv]

theorem lost_bits {a b c d : ℂ} {i j : ℤ} (one : Bin a b i) (two : Bin c d j) :
    (2:ℝ)^(j-i-1) < (‖c‖/‖d‖)/(‖a‖/‖b‖) ∧
    (‖c‖/‖d‖)/(‖a‖/‖b‖) < (2:ℝ)^(j-i+1) := by
  have pos : 0 < ‖a‖/‖b‖ := (zpow_pos (by norm_num) _).trans one.2.1
  rw [show j-i-1 = j-(i+1) by omega,show j-i+1 = j+1-i by omega,
    zpow_sub₀ (by norm_num),zpow_sub₀ (by norm_num)]
  exact ⟨div_lt_div₀ two.2.1 one.2.2.le (by positivity) pos,
    div_lt_div₀ two.2.2 one.2.1.le (by positivity) (by positivity)⟩

def Loss (u v z t : ℂ) (n : ℤ) : Prop :=
  let ratio := (‖t-v‖/‖v‖)/(‖z-u‖/‖u‖)
  (2:ℝ)^(n-1) < ratio ∧ ratio < (2:ℝ)^(n+1)

/-- An accepted replay with both measured rows in brackets k bits
apart certifies the same loss to within one bit for each order.
The reported exponents themselves need never be trusted. -/
theorem replay_loss {c : ℂ} {g : G} {z : Ball} {w : Witness} {m d n : ℕ}
    {a b h k : ℤ} (hc : z.contains g c)
    (run : replay g z m d n = some w)
    (first : row w.chosen a b h = true)
    (last : row w.last (a+k) (b+k) (h+k) = true) :
    let q := proposals c (m+1+d) m
    let out := after c q n
    Loss q.base out.base q.linear out.linear k ∧
      Loss q.base out.base q.quad out.quad k ∧
      Loss q.base out.base q.cubic out.cubic k := by
  obtain ⟨_,start,stop,_⟩ := replay_ok hc run
  obtain ⟨a₁,b₁,h₁⟩ := row_ok start first
  obtain ⟨a₂,b₂,h₂⟩ := row_ok stop last
  refine ⟨?_,?_,?_⟩
  · simpa only [Loss,add_sub_cancel_left] using lost_bits a₁ a₂
  · simpa only [Loss,add_sub_cancel_left] using lost_bits b₁ b₂
  · simpa only [Loss,add_sub_cancel_left] using lost_bits h₁ h₂

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapMagnitude
