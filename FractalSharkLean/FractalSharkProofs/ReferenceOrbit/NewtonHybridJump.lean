module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridMajorant
public import FractalSharkProofs.ReferenceOrbit.NewtonHybridTrim
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A direct-free acceptance test for a single cubic jump and continuation.
The integer ledger is updated while training. The check needs no
sample or derivative from the skipped interval. It bounds both Newton
and Halley steps at the requested index in one experiment. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridJump
section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridReplay ReturnMapSeries
open ReturnMapBall ReturnMapMagnitude
open GPU.Research.IntegerScan (G unit pair)

/-- Every error and magnitude on the grid uses units of 2^(-fractionBits). -/
noncomputable def amount (g : G) (n : ℤ) : ℝ := (n:ℝ)/(unit g:ℝ)

noncomputable def weight (s : ℕ) : ℝ := 1/2^s

def ceilShift (n : ℤ) (k : ℕ) : ℤ := -((-n) >>> k)
def magnitude (u : Ball) : ℤ := upperInt u.mid + u.rad
def major (s : ℕ) (v : Box) : ℤ :=
  magnitude v.z + ceilShift (magnitude v.d) s + ceilShift (magnitude v.q) (2*s+1)

/-- The trial radius R and both scales are powers of two. The gap
asserts W(t) ≤ R / 2^gap. The derivative weight is 2^(-scale). -/
structure Settings where
  radiusBits : ℕ
  gap : ℕ
  scale : ℕ
  keep : Option NewtonHybridTrim.Widths

def radius (g : G) (s : Settings) : ℤ := 2^(g.fractionBits-s.radiusBits)

structure State where
  data : Series Box
  budget : ℤ

def start (g : G) (p : Box) (s : Settings) : State :=
  ⟨fit g p 0,radius g s⟩

def push (g : G) (p : Box) (s : Settings) (w : State) : State :=
  let b := 2*major s.scale w.data.base + w.budget
  ⟨NewtonHybridTrim.row s.keep (NewtonHybridReplay.advance g p w.data),
    ceilShift (b*w.budget) g.fractionBits⟩

/-- Stop doubling the bit length of an already unhelpful budget.
Rejecting early can only make the certificate inconclusive. -/
def trainChecked (g : G) (p : Box) (s : Settings) (k : ℕ) : Option State :=
  let take (previous : Option State) := do
    let w ← previous
    if w.budget ≤ (unit g:ℤ) then some (push g p s w) else none
  take^[k] (some (start g p s))

def grow (v : Ball) (e : ℤ) : Ball := {v with rad := v.rad+e}

def enclose (u : Box) (e : ℤ) (s : ℕ) : Box :=
  ⟨grow u.z e, grow u.d (e*2^s), grow u.q (e*2^(2*s+1))⟩

/-- Make the jump only after bounding the true squared entrance.
The last n steps, if any, begin with the enlarged disks. -/
def jump (g : G) (z : Ball) (s : Settings) (k offset n : ℕ) : Option Box := do
  let p := NewtonHybridReplay.parameter g z
  let w ← trainChecked g p s k
  let x := (NewtonHybridTrim.step g p s.keep)^[offset] w.data.base
  let t := x.sq g
  if major s.scale t * 2^s.gap ≤ radius g s then
    let h := (estimate g w.data t).cubic
    let e := ceilShift w.budget (4*s.gap)
    let start := NewtonHybridTrim.retain s.keep (enclose h e s.scale)
    return (NewtonHybridTrim.step g p s.keep)^[n] start
  else none

/-- The result is the correction from the represented fraction centers.
A residual check against the disks bounds its relative error without
access to the exact orbit or an independently computed correction. -/
def point (u : Ball) : Ball := {u with rad := 0}

def below (w v : Ball) (k : ℕ) : Bool :=
  let a := ((ReturnMapMagnitude.square v).toNat.sqrt : ℤ)
  decide (fits v a ∧ v.rad < a ∧ magnitude w * 2^k < a-v.rad)

def sufficient (g : G) (u : Fraction Ball) (k : ℕ) : Bool :=
  let den := point u.den
  let base := u.num.times g den
  let defect := ReturnMapMagnitude.difference ((point u.num).times g u.den) base
  below origin u.den 0 && below defect base k

variable {g : G} {x : ℂ} {X : Jet} {s : Settings} {w : State}
  {p u : Box} {v : Ball} {k : ℕ}

theorem unit_pos (g : G) : 0 < (unit g:ℝ) := by unfold unit; positivity

theorem weight_pos (s : ℕ) : 0 < weight s := by unfold weight; positivity

theorem ceiling (n : ℤ) (k : ℕ) : n ≤ ceilShift n k * 2^k := by
  have pos : (0:ℤ) < 2^k := by positivity
  have e := Int.ediv_mul_le (-n) pos.ne'
  rw [ceilShift,Int.shiftRight_eq_div_pow,Nat.cast_pow,Nat.cast_ofNat,neg_mul]
  omega

theorem shift_bound (g : G) (n : ℤ) (k : ℕ) :
    amount g n * weight k ≤ amount g (ceilShift n k) := by
  have h : (n:ℝ) ≤ (ceilShift n k:ℝ)*2^k := by exact_mod_cast ceiling n k
  have hu := unit_pos g
  unfold amount weight
  field_simp
  linarith only [h]

theorem magnitude_ok (hv : v.contains g x) : ‖x‖ ≤ amount g (magnitude v) := by
  have h := norm_sub_le (pair g v.mid).value ((pair g v.mid).value-x)
  rw [sub_sub_cancel] at h
  apply (h.trans (add_le_add (upper_ok _ _) hv)).trans_eq
  rw [scaled_value,scaled_value,← add_div,amount,magnitude,Int.cast_add]

theorem major_ok (hu : u.contains g X) (d : ℕ) :
    size (weight d) X ≤ amount g (major d u) := by
  have ht (a : ℂ) (b : Ball) (h : b.contains g a) (i : ℕ) :
      weight i*‖a‖ ≤ amount g (ceilShift (magnitude b) i) := by
    rw [mul_comm]
    exact (mul_le_mul_of_nonneg_right (magnitude_ok h) (weight_pos i).le).trans
      (shift_bound _ _ _)
  have he : weight d^2/2 = weight (2*d+1) := by
    unfold weight
    rw [pow_succ (2:ℝ) (2*d),pow_mul',div_pow]
    ring
  rw [size,he]
  apply (add_le_add (add_le_add (magnitude_ok hu.1) (ht _ _ hu.2.1 d))
    (ht _ _ hu.2.2 (2*d+1))).trans_eq
  simp only [major,amount,Int.cast_add,add_div]

theorem charge (g : G) (a b : ℤ) :
    (2*amount g a + amount g b)*amount g b ≤
    amount g (ceilShift ((2*a+b)*b) g.fractionBits) := by
  apply le_trans _ (shift_bound _ _ _)
  unfold amount weight unit
  push_cast
  apply le_of_eq
  ring

/-- The scalar budget need only be computed once, before the
entrance is known. It quantifies over every jet in the disk. -/
def Valid (g : G) (s : Settings) (X : Jet) (k : ℕ) (w : State) : Prop :=
  covers g w.data (coeff X k) ∧ ∀ t : Jet,
    size (weight s.scale) t ≤ amount g (radius g s) →
    NewtonHybridMajorant.mass (weight s.scale) (amount g (radius g s))
      (coeff X k) (tail X t k) ≤ amount g w.budget

theorem start_ok (hp : p.contains g X) (s : Settings) :
    Valid g s X 0 (start g p s) := by
  refine ⟨fit_ok hp _, fun t _ => ?_⟩
  rw [NewtonHybridMajorant.initial]
  exact le_rfl

theorem push_ok (hp : p.contains g X) (hw : Valid g s X k w) :
    Valid g s X (k+1) (push g p s w) := by
  constructor
  · apply NewtonHybridTrim.row_ok
    obtain ⟨h₀,h₁,h₂,h₃⟩ := hw.1
    have a := add_ok h₀ h₀
    have b := add_ok h₁ h₁
    rw [← two_mul] at a b
    exact ⟨add_ok (pow_ok h₀) hp,mul_ok a h₁,add_ok (mul_ok a h₂) (pow_ok h₁),
      add_ok (mul_ok a h₃) (mul_ok b h₂)⟩
  · intro t ht
    exact (NewtonHybridMajorant.advance (weight_pos _).le ht
      (major_ok hw.1.1 _) (hw.2 t ht)).trans (charge _ _ _)

theorem train_ok (hp : p.contains g X) (h : trainChecked g p s k = some w) :
    Valid g s X k w := by
  induction k generalizing w with
  | zero =>
    change some (start g p s) = some w at h
    cases h
    exact start_ok hp _
  | succ k ih =>
    rw [trainChecked,Function.iterate_succ_apply'] at h
    change (do
      let prev ← trainChecked g p s k
      if prev.budget ≤ (unit g:ℤ) then some (push g p s prev) else none) = some w at h
    cases prev : trainChecked g p s k with
    | none => simp [prev] at h
    | some old =>
      simp only [prev,Option.bind_eq_bind,Option.bind_some] at h
      split at h
      · cases h
        exact push_ok hp (ih prev)
      · contradiction

theorem grow_ok {y : ℂ} {e : ℤ} (hv : v.contains g x) (he : ‖y-x‖ ≤ amount g e) :
    (grow v e).contains g y := by
  rw [Ball.contains,scaled_value] at hv ⊢
  rw [norm_sub_rev] at he
  exact (norm_sub_le_norm_sub_add_norm_sub _ x _).trans
    ((add_le_add hv he).trans_eq (by simp [grow,amount,add_div]))

theorem enclose_ok {Y : Jet} {e : ℤ} {d : ℕ} (hu : u.contains g X)
    (he : size (weight d) (Y-X) ≤ amount g e) :
    (enclose u e d).contains g Y := by
  obtain ⟨a,b,c⟩ := components (weight_pos d) he
  refine ⟨grow_ok hu.1 a, grow_ok hu.2.1 (b.trans_eq ?_), grow_ok hu.2.2 (c.trans_eq ?_)⟩
  · unfold amount weight
    push_cast
    rw [one_div,div_inv_eq_mul]
    ring
  · unfold amount weight
    push_cast
    rw [pow_succ (2:ℝ) (2*d),pow_mul',div_pow,one_pow,one_div,div_inv_eq_mul]
    ring

theorem scale_ok (hu : u.contains g X) (h : major s.scale u*2^s.gap ≤ radius g s) :
    size (weight s.scale) X ≤ amount g (radius g s)*weight s.gap ∧
      size (weight s.scale) X ≤ amount g (radius g s) := by
  have hp : 0 < amount g (radius g s) := by unfold amount radius unit; positivity
  have le : amount g (major s.scale u) ≤ amount g (radius g s)*weight s.gap := by
    have h' : (major s.scale u:ℝ)*2^s.gap ≤ (radius g s:ℝ) := by exact_mod_cast h
    have pos := unit_pos g
    unfold amount weight
    field_simp
    exact h'
  have hs := (major_ok hu s.scale).trans le
  have small : weight s.gap ≤ 1 := by
    rw [weight,div_le_iff₀ (by positivity),one_mul]
    exact one_le_pow₀ (by norm_num)
  exact ⟨hs,hs.trans (mul_le_of_le_one_right hp.le small)⟩

theorem jump_ok {offset n : ℕ} (hv : v.contains g x)
    (take : jump g v s k offset n = some u) :
    u.contains g (exactJet x (k+1+offset+(k+1)+n)) := by
  let par := NewtonHybridReplay.parameter g v
  have hp : par.contains g (variableAt x) := ⟨hv,identity_ok g,origin_ok g⟩
  cases old : trainChecked g par s k with
  | none => simp [jump,show NewtonHybridReplay.parameter g v = par from rfl,old] at take
  | some state =>
    have valid := train_ok hp old
    have ht := NewtonHybridTrim.continue_ok s.keep hp valid.1.1 offset
    rw [base_exact,follow_exact] at ht
    have input := pow_ok ht
    simp only [jump,show NewtonHybridReplay.parameter g v = par from rfl,
      old,Option.bind_eq_bind,Option.bind_some,Option.pure_def] at take
    split at take
    · rename_i small
      cases take
      obtain ⟨scaled,inside⟩ := scale_ok (s := s) input small
      have pos : 0 ≤ amount g (radius g s) := by unfold amount radius unit; positivity
      have delta := NewtonHybridMajorant.skip (weight_pos _).le pos scaled (valid.2 _ inside)
      have charge : weight s.gap^4 = weight (4*s.gap) := by
        rw [weight,weight,pow_mul',div_pow,one_pow]
      rw [charge] at delta
      have h := (estimate_ok valid.1 input).2.2.2
      have ok := enclose_ok h (delta.trans (shift_bound _ _ _))
      have final := NewtonHybridTrim.continue_ok s.keep hp (NewtonHybridTrim.retain_ok s.keep ok) n
      rw [follow_exact] at final
      exact final
    · contradiction

noncomputable def center (g : G) (v : Ball) : ℂ := (pair g v.mid).value

noncomputable def proposal (g : G) (v : Fraction Ball) : ℂ :=
  center g v.num / center g v.den

theorem point_ok (g : G) (v : Ball) : (point v).contains g (center g v) := by
  simp [point,Ball.contains,center,GPU.Research.IntegerScan.read]

theorem below_ok {a b : Ball} {y : ℂ} (ha : a.contains g x) (hb : b.contains g y)
    (pass : below a b k = true) : ‖x‖*2^k < ‖y‖ := by
  simp only [below,decide_eq_true_eq] at pass
  obtain ⟨fit,_,test⟩ := pass
  have mag := magnitude_ok ha
  rw [amount,le_div_iff₀ (unit_pos g)] at mag
  have lower := (bound hb fit).1
  have hi : (magnitude a:ℝ)*2^k < _ :=
    (show (magnitude a:ℝ)*2^k < ((ReturnMapMagnitude.square b).toNat.sqrt:ℝ)-b.rad
      from by exact_mod_cast test)
  push_cast at lower
  apply lt_of_mul_lt_mul_right _ (unit_pos g).le
  rw [mul_right_comm]
  exact (mul_le_mul_of_nonneg_right mag (by positivity)).trans_lt (hi.trans_le lower)

/-- Both the true denominator and the particular center denominator
must be nonzero. A vanishing step has no relative precision claim. -/
def Accurate (g : G) (v : Fraction Ball) (z d : ℂ) (k : ℕ) : Prop :=
  d ≠ 0 ∧ center g v.den ≠ 0 ∧ z ≠ 0 ∧
  ‖proposal g v-z/d‖/‖z/d‖ < weight k

theorem certified {v : Fraction Ball} {z d : ℂ} (h : v.encloses g ⟨z,d⟩)
    (pass : sufficient g v k = true) : Accurate g v z d k := by
  simp only [sufficient,Bool.and_eq_true] at pass
  have first : ‖(0:ℂ)‖*2^0 < ‖d‖ := below_ok (origin_ok g) h.2 pass.1
  have hd : d ≠ 0 := norm_pos_iff.mp (by simpa using first)
  have base := times_ok h.1 (point_ok g v.den)
  have test : ‖center g v.num*d-z*center g v.den‖*2^k < ‖z*center g v.den‖ :=
    below_ok (difference_ok (times_ok (point_ok g v.num) h.2) base) base pass.2
  obtain ⟨hz,ht⟩ := mul_ne_zero_iff.mp (norm_pos_iff.mp ((by positivity :
    0 ≤ ‖center g v.num*d-z*center g v.den‖*2^k).trans_lt test))
  refine ⟨hd,ht,hz,?_⟩
  have he : ‖proposal g v-z/d‖/‖z/d‖ =
      ‖center g v.num*d-z*center g v.den‖/‖z*center g v.den‖ := by
    rw [proposal,div_sub_div _ _ ht hd,norm_div,norm_div,norm_mul,norm_mul]
    field_simp [norm_ne_zero_iff.mpr hz,norm_ne_zero_iff.mpr ht,norm_ne_zero_iff.mpr hd]
  rw [he,weight,div_lt_div_iff₀ (norm_pos_iff.mpr (mul_ne_zero hz ht)) (by positivity),one_mul]
  exact test

/-- A check that uses no witness from inside the jumped interval.
The endpoint of the true orbit at the requested index supplies all
three entries. The two proposed steps can have different precision. -/
theorem both {offset n a b : ℕ} {c : PrecisionEstimate.Parameter}
    (take : jump g (ReturnMapReplay.encode g c) s k offset n = some u)
    (hN : sufficient g (newton u) a = true)
    (hH : sufficient g (halley g u) b = true) :
    let x := exactJet c.value (k+1+offset+(k+1)+n)
    Accurate g (newton u) x.z x.d a ∧
      Accurate g (halley g u) (2*x.z*x.d) (2*x.d^2-x.z*x.q) b := by
  have box := jump_ok (ReturnMapReplay.encode_ok g c) take
  exact ⟨certified (newton_ok box) hN,certified (halley_ok box) hH⟩

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridJump
