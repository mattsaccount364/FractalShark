module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapHorizon
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.IntegerScan
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Executable dyadic enclosures for checking a finite return and
the effect of continuing from a polynomial endpoint. Coordinates and
radii use the same grid. The verifier uses integer products and directed
shifts. Decoding into rationals and reals occurs only in the proof. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapBall
section

open FractalSharkProofs.DirectPrecision.ReturnMap
open GPU.Research IntegerScan

structure Ball where
  mid : Pair
  rad : ℤ
  deriving Inhabited

def origin : Ball := ⟨⟨0,0⟩,0⟩
def identity (g : G) : Ball := ⟨⟨unit g,0⟩,0⟩

def Ball.contains (w : Ball) (g : G) (z : ℂ) : Prop :=
  ‖(pair g w.mid).value-z‖ ≤ (IntegerScan.read g w.rad : ℝ)

def Ball.plus (u v : Ball) : Ball :=
  ⟨⟨u.mid.x+v.mid.x,u.mid.y+v.mid.y⟩,u.rad+v.rad⟩

/-- Bound the Euclidean norm after keeping 32 leading bits of the
larger component. Keeping all bits would require a large square root.
An ℓ¹ norm compounds its overestimate on every orbit step. -/
def upperInt (w : Pair) : ℤ :=
  let x := w.x.natAbs
  let y := w.y.natAbs
  let j := max x.log2 y.log2 + 1 - 32
  let a := (x + 2^j - 1) >>> j
  let b := (y + 2^j - 1) >>> j
  Int.ofNat (Certified.upper a b * 2^j)

def Ball.times (u : Ball) (g : G) (v : Ball) : Ball :=
  let j := g.fractionBits
  let x := (u.mid.x*v.mid.x-u.mid.y*v.mid.y) >>> j
  let y := (u.mid.x*v.mid.y+u.mid.y*v.mid.x) >>> j
  let e := upperInt u.mid*v.rad + u.rad*(upperInt v.mid+v.rad)
  ⟨⟨x,y⟩,-((-e) >>> j)+2⟩

def Ball.sq (u : Ball) (g : G) : Ball := u.times g u

variable {g : G} {u v : Ball} {x y : ℂ}

theorem origin_ok (g : G) : origin.contains g 0 := by
  simp [Ball.contains,origin,pair,IntegerScan.read,PrecisionEstimate.Parameter.value]
  rfl

theorem identity_ok (g : G) : (identity g).contains g 1 := by
  simp [Ball.contains,identity,pair,IntegerScan.read,PrecisionEstimate.Parameter.value,
    IntegerScan.scale,div_self g.scale_pos.ne']
  exact sub_self _

theorem plus_ok (hu : u.contains g x) (hv : v.contains g y) :
    (u.plus v).contains g (x+y) := by
  have c : pair g (u.plus v).mid = add (pair g u.mid) (pair g v.mid) := by
    simp [Ball.plus,pair,IntegerScan.read,add,add_div]
  rw [Ball.contains,c,value_add,add_sub_add_comm]
  refine (norm_add_le _ _).trans ((add_le_add hu hv).trans_eq ?_)
  simp [Ball.plus,IntegerScan.read,add_div]

theorem upper_ok (g : G) (w : Pair) :
    ‖(pair g w).value‖ ≤ (IntegerScan.read g (upperInt w) : ℝ) := by
  have same : upperInt w = upper g 32 w := by
    simp only [upperInt,upper,pair,magnitude,Nat.shiftRight_eq_div_pow,Certified.ceilDiv]
    rfl
  rw [same,← IntegerScan.norm]
  exact (g.normUp_bound _).trans (by exact_mod_cast (FinalAcceptance.scaled g 32).dominates _)

theorem quantized (g : G) (u v : Ball) :
    pair g (u.times g v).mid = g.quantize (mul (pair g u.mid) (pair g v.mid)) := by
  have cut (n : ℤ) : IntegerScan.read g (n >>> g.fractionBits) = g.down ((n:ℚ)/g.scale^2) := by
    simpa [Int.shiftRight_eq_div_pow, unit, down, IntegerScan.read] using IntegerScan.floor g n 0
  simp only [Ball.times,pair,Grid.quantize,mul,cut]
  unfold IntegerScan.read
  push_cast
  rw [show ((u.mid.x:ℚ)*v.mid.x-u.mid.y*v.mid.y) / g.scale^2 =
    u.mid.x/g.scale*(v.mid.x/g.scale) - u.mid.y/g.scale*(v.mid.y/g.scale) by ring,
    show ((u.mid.x:ℚ)*v.mid.y+u.mid.y*v.mid.x) / g.scale^2 =
    u.mid.x/g.scale*(v.mid.y/g.scale) + u.mid.y/g.scale*(v.mid.x/g.scale) by ring]

theorem charged (g : G) (u v : Ball) :
    IntegerScan.read g (u.times g v).rad = g.up (IntegerScan.read g (upperInt u.mid) * IntegerScan.read g v.rad +
      IntegerScan.read g u.rad * (IntegerScan.read g (upperInt v.mid) + IntegerScan.read g v.rad) + g.slack) := by
  let e := upperInt u.mid*v.rad + u.rad*(upperInt v.mid+v.rad)
  have same : (u.times g v).rad = up g e 2 := by
    simp [Ball.times,up,e,unit,Int.shiftRight_eq_div_pow]
  rw [same,IntegerScan.ceil]
  congr 1
  unfold e IntegerScan.read Grid.slack
  push_cast
  ring

theorem times_ok (hu : u.contains g x) (hv : v.contains g y) :
    (u.times g v).contains g (x*y) := by
  rw [Ball.contains,quantized,charged]
  refine le_trans ?_ (show (↑(_ : ℚ) : ℝ) ≤ _ from by exact_mod_cast g.le_up _)
  push_cast
  let a := (pair g u.mid).value
  let b := (pair g v.mid).value
  have quant := g.quantize_error (mul (pair g u.mid) (pair g v.mid))
  rw [value_mul,norm_sub_rev] at quant
  have by' : ‖y‖ ≤ (IntegerScan.read g (upperInt v.mid) : ℝ) + (IntegerScan.read g v.rad : ℝ) := by
    have h := norm_sub_le b (b-y)
    rw [sub_sub_cancel] at h
    exact h.trans (add_le_add (upper_ok _ _) hv)
  refine (norm_sub_le_norm_sub_add_norm_sub _ (a*b) _).trans ?_
  rw [add_comm]
  refine add_le_add ?_ quant
  rw [show a*b-x*y = a*(b-y)+(a-x)*y by ring]
  exact CertifiedReturnMap.add_ball (CertifiedReturnMap.mul_ball (upper_ok _ _) hv)
    (CertifiedReturnMap.mul_ball hu by')

theorem sq_ok (hu : u.contains g x) : (u.sq g).contains g (x^2) := by
  rw [pow_two]
  exact times_ok hu hu

def component (g : G) (n rad : ℤ) (t : ℝ) : Prop :=
  |(IntegerScan.read g n : ℝ)-t| ≤ (IntegerScan.read g rad : ℝ)

theorem components (h : u.contains g x) :
    component g u.mid.x u.rad x.re ∧ component g u.mid.y u.rad x.im :=
  ⟨(Complex.abs_re_le_norm _).trans h,(Complex.abs_im_le_norm _).trans h⟩

theorem scaled_value (g : G) (n : ℤ) :
    (IntegerScan.read g n : ℝ) = (n:ℝ)/(unit g:ℝ) := by
  rw [IntegerScan.read,← IntegerScan.scale]
  push_cast
  rfl

theorem component_error {n rad : ℤ} {t : ℝ} (h : component g n rad t) :
    |(n:ℝ) - t*(unit g:ℝ)| ≤ (rad:ℝ) := by
  have hp : 0 < (unit g:ℝ) := by unfold unit; positivity
  rw [component,scaled_value,scaled_value,div_sub' hp.ne',mul_comm (unit g:ℝ) t,
    abs_div,abs_of_pos hp,div_le_div_iff_of_pos_right hp] at h
  exact h

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapBall
