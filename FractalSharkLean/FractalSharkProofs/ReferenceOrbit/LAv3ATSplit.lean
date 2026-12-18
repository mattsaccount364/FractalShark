module

public import FractalSharkProofs.ReferenceOrbit.LAv3ATOptimal
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The host conversion used by the AT copy. Prove exact subtraction in
binary64 and the actual six binary32 additions of sum2. A second sum2
models a copy which renormalizes the two stored words. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ATGrid
open DirectPrecision GPU.Research.DoubleFloat

variable {x a b s : ℚ}

theorem subtraction (hx : Word double x) : Word double (x-single.round x) := by
  have h : index double x ≤ index single x := by
    unfold index bin
    rw [show double.emin = -1022 from rfl,show single.emin = -126 from rfl,
        show (double.mantissaBits : ℤ) = 53 from rfl,
        show (single.mantissaBits : ℤ) = 24 from rfl]
    omega
  apply smaller (Grid.sub hx ((lattice single x).finer h))
  rw [abs_sub_comm]
  exact zero_bound _ _

-- The closed half-minimum interval includes both ties to even zero.
set_option maxHeartbeats 2000000 in
theorem tiny (h : |x| ≤ pow2 (-150)) : single.round x = 0 := by
  rcases h.eq_or_lt with eq|lt
  · rcases le_total 0 x with pos|neg
    · rw [abs_of_nonneg pos] at eq
      rw [eq]; decide +kernel
    · rw [abs_of_nonpos neg] at eq
      rw [show x = -pow2 (-150) by linarith]; decide +kernel
  · apply Format.round_near_zero
    rw [show pow2 single.emin * single.unit = pow2 (-150) by decide +kernel]
    exact lt

theorem separated (x : ℚ) : 4*|single.round (x-single.round x)| ≤ |single.round x| := by
  have h := single_half x
  rw [abs_sub_comm] at h
  by_cases sub : bin single x = -126
  · rw [sub] at h
    rw [tiny h,abs_zero,mul_zero]
    exact abs_nonneg _
  by_cases nz : x = 0
  · simp [nz,Format.round]
  have normal : bin single x = Int.log 2 |x| := by
    unfold bin at *
    rw [show single.emin = -126 from rfl] at sub ⊢
    omega
  have base : pow2 (bin single x) ≤ |x| := by
    rw [normal]; exact Int.zpow_log_le_self (by decide) (abs_pos.mpr nz)
  rw [show bin single x = bin single x - 24 + 24 by omega,pow2_add,
    show pow2 24 = 16777216 by decide +kernel] at base
  have e := zero_bound single (x-single.round x)
  linarith only [e,base,h,abs_nonneg x,
    abs_sub_abs_le_abs_sub x (single.round x),
    abs_sub_abs_le_abs_sub (single.round (x-single.round x)) (x-single.round x)]

theorem checked_fixed {f : Format} (w : Word f x) (fit : |x| ≤ f.largest) :
    f.checked x = some x := by simp [Format.checked,fixed w,fit]

theorem plus_rn (a b : ℚ) (h : |single.round (a+b)| ≤ single.largest) :
    plus false a b = some (single.round (a+b)) := by
  simp [plus,rn,flush,Format.checked,h]

theorem plus_fixed (w : Word single x) (h : |x| ≤ single.largest) (e : a+b = x) :
    plus false a b = some x := by
  simp [plus,rn,flush,e,checked_fixed w h]

theorem plus_zero (e : a+b = 0) : plus false a b = some 0 :=
  plus_fixed (grid_zero _) (by decide +kernel) e

-- A rounded sum need not have the original head at a midpoint.
-- Recover the exact correction at the *new* head before recopying.
def normalized (a b : ℚ) : Pair :=
  let h := single.round (a+b)
  ⟨h,b-(h-a)⟩

theorem normalized_value (a b : ℚ) : value (normalized a b) = a+b := by
  unfold value normalized; dsimp only; ring

theorem recopy (w : Word single s) (l : Word single b)
    (fs : |s| ≤ single.largest) (fb : |b| ≤ single.largest)
    (e : single.round (s+b) = s) : sum2 false s b = some ⟨s,b⟩ := by
  have sum := plus_rn s b (by rwa [e])
  rw [e] at sum
  simp only [sum2,sum,bind,Option.bind,
    plus_zero (a := s) (b := -s) (by ring),
    plus_fixed (a := s) (b := -0) w fs (by ring),
    plus_fixed (a := b) (b := -0) l fb (by ring),
    plus_fixed (a := b) (b := 0) l fb (by ring)]
  rfl

theorem renormalize (wa : Word single a) (wb : Word single b)
    (sep : 4*|b| ≤ |a|) (fa : |a| ≤ single.largest)
    (fs : |single.round (a+b)| ≤ single.largest) :
    sum2 false a b = some (normalized a b) ∧
    sum2 false (normalized a b).hi (normalized a b).lo = some (normalized a b) := by
  let s := single.round (a+b)
  let u := s-a
  let l := b-u
  have ws : Word single s := word _ (by decide) _
  have hl : |l| ≤ |b| := by
    rw [show l = -(s-(a+b)) by unfold l u; ring,abs_neg]
    have h := nearest (x := a+b) (by decide) wa
    rwa [show a-(a+b) = -b by ring,abs_neg] at h
  have hu : |u| ≤ 2*|b| := by
    have e := abs_sub_le b 0 l
    rw [sub_zero,zero_sub,abs_neg,show b-l = u by unfold l;ring] at e
    linarith
  have nb := abs_nonneg b
  have hs : |a|-|s| ≤ |u| := by
    rw [show |u| = |a-s| from abs_sub_comm ..]
    exact abs_sub_abs_le_abs_sub ..
  have wu : Word single u := by
    by_cases nz : u = 0
    · rw [nz]; exact grid_zero _
    exact (ws.on_grid nz (by linarith)).sub (wa.on_grid nz (by linarith))
  have wl : Word single l := by
    by_cases nz : l = 0
    · rw [nz]; exact grid_zero _
    exact (wb.on_grid nz hl).sub
      ((ws.on_grid nz (by linarith)).sub (wa.on_grid nz (by linarith)))
  have fl : |l| ≤ single.largest := by linarith
  have fu : |u| ≤ single.largest := by linarith
  constructor
  · have p : plus false a b = some s := plus_rn a b fs
    have d : plus false s (-a) = some u := plus_fixed wu fu (by unfold u;ring)
    have v : plus false s (-u) = some a := plus_fixed wa fa (by unfold u;ring)
    have t : plus false b (-u) = some l := plus_fixed wl fl (by unfold l;ring)
    have z : plus false a (-a) = some 0 := plus_zero (by ring)
    have last : plus false l 0 = some l := plus_fixed wl fl (by ring)
    simp only [sum2,p,bind,Option.bind,d,v,t,z,last]
    rfl
  · apply recopy ws wl fs fl
    rw [show s+l = a+b by unfold l u;ring]

end FractalSharkProofs.ReferenceOrbit.ATGrid
