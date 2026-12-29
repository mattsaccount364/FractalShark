module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridCenters
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A tiny correction can vanish when subtracted from a parameter of
order one. Check the final, stored dyadic coordinate against the
original parameter. Neither the trustworthiness of the divider nor
a relative-error bound on its input is a premise. This model is for
the numerical study only. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridStored
section

open ReturnMapBall ReturnMapMagnitude NewtonHybridJump NewtonHybridReplay NewtonHybridCenters
open GPU.Research.IntegerScan (G Pair unit pair)

-- The integer pair w represents w/2^t. Embed it losslessly on
-- the working grid before checking any residual.
def stride (g : G) (t : ℕ) : ℤ := 2^(g.fractionBits-t)

def wire (g : G) (t : ℕ) (w : Pair) : Ball :=
  ⟨⟨w.x*stride g t, w.y*stride g t⟩,0⟩

noncomputable def value (t : ℕ) (w : Pair) : ℂ := (pair ⟨t⟩ w).value

/-- Form the proposed parameter in one rational expression using the
centers of the three input disks. Round to nearest, breaking ties
upward. A zero denominator or a grid too coarse for exact embedding
rejects the proposal. -/
def store (g : G) (z : Ball) (u : Fraction Ball) (t : ℕ) : Option Pair := do
  let n := u.num.mid
  let d := u.den.mid
  let a := square u.den
  if a = 0 ∨ g.fractionBits < t then none
  else
    let divisor := a*stride g t
    let rounded (old product : ℤ) :=
      (2*(old*a-product*unit g)+divisor)/(2*divisor)
    some ⟨rounded z.mid.x (n.x*d.x+n.y*d.y),rounded z.mid.y (n.y*d.x-n.x*d.y)⟩

def accurate (g : G) (z : Ball) (u : Fraction Ball) (t k : ℕ) (w : Pair) : Bool :=
  let step := difference z (wire g t w)
  below origin u.den 0 && below (difference (step.times g u.den) u.num) u.num k

/-- Feed the realized correction, with the input uncertainty still
attached, to the independent whole-disk check. -/
def validates (g : G) (z : Ball) (s : Cover) (h k t : ℕ) (w : Pair) : Bool :=
  within g s h k ⟨difference z (wire g t w),identity g⟩

variable {g : G} {t k h p j : ℕ} {c b x d : ℂ} {s : Cover} {z : Ball} {w : Pair}

theorem stride_ok (space : t ≤ g.fractionBits) :
    amount g (stride g t) = weight t := by
  simp only [amount,stride,unit,weight,Nat.cast_pow,Nat.cast_ofNat,Int.cast_pow,Int.cast_ofNat]
  rw [div_eq_div_iff (by positivity) (by positivity),one_mul,← pow_add,Nat.sub_add_cancel space]

theorem wire_ok (space : t ≤ g.fractionBits) (w : Pair) :
    (wire g t w).contains g (value t w) := by
  have component (n : ℤ) :
      (GPU.Research.IntegerScan.read g (n*stride g t):ℝ) =
      (GPU.Research.IntegerScan.read ⟨t⟩ n:ℝ) := by
    rw [scaled_value,scaled_value,Int.cast_mul,mul_div_assoc,← amount,stride_ok space]
    simp [weight,unit,div_eq_mul_inv]
  have eq : (pair g (wire g t w).mid).value = value t w := by
    simp only [pair,wire,value,PrecisionEstimate.Parameter.value,component]
  rw [Ball.contains,eq,sub_self,norm_zero,scaled_value]
  simp [wire]

/-- The target is the actual change in a stored coordinate divided
by the exact Newton or Halley correction, with 1 subtracted. -/
theorem accurate_ok {u : Fraction Ball} (space : t ≤ g.fractionBits)
    (hz : z.contains g c) (data : u.encloses g ⟨x,d⟩)
    (pass : accurate g z u t k w = true) :
    d ≠ 0 ∧ x ≠ 0 ∧ ‖(c-value t w)-x/d‖/‖x/d‖ < weight k := by
  simp only [accurate,Bool.and_eq_true] at pass
  have away : ‖(0:ℂ)‖*2^0 < ‖d‖ := below_ok (origin_ok g) data.2 pass.1
  have nd := norm_pos_iff.mp (by simpa using away : 0 < ‖d‖)
  have r := difference_ok hz (wire_ok space w)
  have defect : ‖(c-value t w)*d-x‖*2^k < ‖x‖ :=
    below_ok (difference_ok (times_ok r data.2) data.1) data.1 pass.2
  have pos := (by positivity : 0 ≤ ‖(c-value t w)*d-x‖*2^k).trans_lt defect
  have hd := norm_pos_iff.mpr nd
  refine ⟨nd,norm_pos_iff.mp pos,?_⟩
  rw [sub_div' nd,norm_div,norm_div,div_div_div_cancel_right₀ hd.ne',weight,
    div_lt_div_iff₀ pos (by positivity),one_mul]
  exact defect

theorem validates_ok (space : t ≤ g.fractionBits) (hz : z.contains g c)
    (ok : scan g z h p = some (j,s)) (pass : passes s h = true)
    (check : validates g z s h k t w = true) (root : orbit b p = 0)
    (close : ‖c-b‖ ≤ weight h) : ‖value t w-b‖ < 2*weight (h+k) := by
  have step := within_ok (v := ⟨difference z (wire g t w),identity g⟩) (x := c-value t w)
    (d := 1) ⟨difference_ok hz (wire_ok space w),identity_ok g⟩ hz ok pass check root close
  simpa using step.2

/-- Distance in one integer coordinate to the nearest multiple
of a positive stride. The Euclidean remainder works for either sign. -/
def gap (x d : ℤ) : ℤ := min (x%d) (d-x%d)

def gapPair (g : G) (t : ℕ) (a : Ball) : Ball :=
  let d := stride g t
  ⟨⟨gap a.mid.x d,gap a.mid.y d⟩,0⟩

/-- Given a finer approximation a with error at most 2*2^(-q),
test a stored point at width t against the goal, and exclude the
entire coarser grid at width t-1. All distances are Euclidean. -/
def tight (g : G) (a : Ball) (q goal t : ℕ) (w : Pair) : Bool :=
  let err := 2*stride g q
  let pad := grow origin (stride g goal + err)
  decide (0 < t ∧ t ≤ g.fractionBits ∧ goal ≤ g.fractionBits ∧ q ≤ g.fractionBits) &&
    below (difference (wire g t w) (grow (point a) err)) (identity g) goal &&
    below pad (gapPair g (t-1) a) 0

theorem gap_le (x n : ℤ) {l : ℤ} (pos : 0 < l) :
    gap x l ^ 2 ≤ (x-n*l)^2 := by
  have split := Int.emod_add_mul_ediv x l
  have left := Int.emod_nonneg x pos.ne'
  have right := Int.emod_lt_of_pos x pos
  have nn : 0 ≤ gap x l := le_min left (by omega)
  rcases le_or_gt n (x/l) with lo|hi
  · have hmul := mul_le_mul_of_nonneg_left lo pos.le
    have close : gap x l ≤ x-n*l := by
      linarith only [split,hmul,show gap x l ≤ x%l from min_le_left _ _]
    exact pow_le_pow_left₀ nn close 2
  · have hmul := mul_le_mul_of_nonneg_left (show x/l+1 ≤ n by omega) pos.le
    have close : gap x l ≤ -(x-n*l) := by
      linarith only [split,hmul,show gap x l ≤ l-x%l from min_le_right _ _]
    simpa only [neg_sq] using pow_le_pow_left₀ nn close 2

/-- Every point at a coarser precision is also a point of the
first excluded lattice. The two axis minima therefore give a common
lower bound, allowing an exclusion over infinitely many candidates. -/
theorem lattice {u : ℕ} (le : u ≤ t) (space : t ≤ g.fractionBits) (a : Ball) (w : Pair) :
    ‖center g (gapPair g t a)‖ ≤ ‖center g a-value u w‖ := by
  have divs : stride g t ∣ stride g u :=
    pow_dvd_pow 2 (by omega : g.fractionBits-t ≤ g.fractionBits-u)
  obtain ⟨m,eq⟩ := divs
  let b := difference (point a) (wire g u w)
  have same : center g b = center g a-value u w := by
    have d := difference_ok (point_ok g a) (wire_ok (le.trans space) w)
    rw [Ball.contains,scaled_value] at d
    change ‖center g b-(center g a-value u w)‖ ≤ ((0:ℤ):ℝ)/(unit g:ℝ) at d
    simpa [sub_eq_zero] using d
  have pos : 0 < stride g t := by unfold stride; positivity
  have per (x y : ℤ) : gap x (stride g t)^2 ≤ (x-y*stride g u)^2 := by
    rw [eq,mul_comm (stride g t),← mul_assoc]
    exact gap_le x (y*m) pos
  have boundSq : square (gapPair g t a) ≤ square b :=
    add_le_add (per _ _) (per _ _)
  rw [← same]
  apply le_of_mul_le_mul_right _ (unit_pos g)
  apply le_of_sq_le_sq _ (mul_nonneg (norm_nonneg _) (unit_pos g).le)
  unfold center
  rw [mid_square,mid_square]
  exact_mod_cast boundSq

/-- The output meets a strict absolute goal, while *no* pair on a
coarser common dyadic grid can do so. The center need not be exactly
known. Its uncertainty is included in both directions. -/
theorem tight_ok {q goal : ℕ} {a : Ball} (near : ‖center g a-b‖ ≤ 2*weight q)
    (pass : tight g a q goal t w = true) :
    ‖value t w-b‖ < weight goal ∧
    ∀ u < t, ∀ y, weight goal < ‖value u y-b‖ := by
  simp only [tight,Bool.and_eq_true,decide_eq_true_eq] at pass
  obtain ⟨⟨⟨_,room,lg,lq⟩,up⟩,lo⟩ := pass
  let e := 2*stride g q
  have radius : amount g e = 2*weight q := by
    rw [← stride_ok lq]
    simp [e,amount,mul_div_assoc]
  have full : amount g (stride g goal + e) = weight goal + 2*weight q := by
    rw [← radius,← stride_ok lg]
    simp [amount,add_div]
  have actual := grow_ok (point_ok g a) (show ‖b-center g a‖ ≤ amount g e by
    rwa [norm_sub_rev,radius])
  have high := below_ok (difference_ok (wire_ok room w) actual) (identity_ok g) up
  rw [norm_one] at high
  refine ⟨(lt_div_iff₀ (by positivity : (0:ℝ) < 2^goal)).mpr high,?_⟩
  intro u smaller y
  have nn : 0 ≤ weight goal + 2*weight q :=
    add_nonneg (weight_pos _).le (mul_nonneg (by norm_num) (weight_pos _).le)
  have pad := grow_ok (origin_ok g) (show
      ‖((weight goal + 2*weight q:ℝ):ℂ)-0‖ ≤ amount g (stride g goal + e) by
    rw [full,sub_zero,Complex.norm_real,Real.norm_eq_abs,abs_of_nonneg nn])
  have same : (gapPair g (t-1) a).contains g (center g (gapPair g (t-1) a)) :=
    point_ok g (gapPair g (t-1) a)
  have low := below_ok pad same lo
  rw [Complex.norm_real, Real.norm_eq_abs,abs_of_nonneg nn,pow_zero,mul_one] at low
  have d := (low.trans_le (lattice (by omega : u ≤ t-1) (by omega) a y)).trans_le
    (norm_sub_le_norm_sub_add_norm_sub _ b _)
  rw [norm_sub_rev b] at d
  linarith only [near,d]

/-- Combine the integer center search, the checked displacement and
the lattice test. The finer point is just a witness. The optimal
width and the lower bound apply to the actual isolated center. -/
theorem resolution {r goal : ℕ} {a : Pair} (hp : 0 < p) (hz : z.contains g c)
    (scanPass : scan g z h p = some (j,s)) (disk : passes s h = true)
    (space : r ≤ g.fractionBits) (check : validates g z s h k r a = true)
    (width : tight g (wire g r a) (h+k) goal t w = true) :
    ∃ root, GPU.Period.LeastPeriod root p ∧ weight (h+1) < ‖c-root‖ ∧ ‖c-root‖ < weight h ∧
      (∀ x, ‖x-c‖ ≤ weight h → orbit x p = 0 → x = root) ∧
      ‖value t w-root‖ < weight goal ∧ ∀ u < t, ∀ y, weight goal < ‖value u y-root‖ := by
  obtain ⟨root,far,close,period,unique⟩ := annulus hp hz scanPass disk
  have fine := validates_ok space hz scanPass disk check period.2.1 close.le
  have eq : center g (wire g r a) = value r a := by
    have h := wire_ok space a
    simpa [Ball.contains,wire,center,GPU.Research.IntegerScan.read,sub_eq_zero] using h
  exact ⟨root,period,far,close,unique,tight_ok (by rw [eq]; exact fine.le) width⟩

/-- A standalone acceptance gate on the stored coordinates. The
reference values are the exact derivatives at the requested index.
The independent disk scan is not a prerequisite of either bound. -/
theorem stored_jump {a : PrecisionEstimate.Parameter} {box : Box} {s : Settings}
    {steps offset n : ℕ} {outN outH : Pair} (space : t ≤ g.fractionBits)
    (jumped : jump g (ReturnMapReplay.encode g a) s steps offset n = some box)
    (newt : accurate g (ReturnMapReplay.encode g a) (newton box) t k outN = true)
    (hal : accurate g (ReturnMapReplay.encode g a) (halley g box) t k outH = true) :
    let x := FeatureEndpoint.exactJet a.value (steps+1+offset+(steps+1)+n)
    let nStep := x.z/x.d
    let hStep := 2*x.z*x.d/(2*x.d^2-x.z*x.q)
    x.d ≠ 0 ∧ 2*x.d^2-x.z*x.q ≠ 0 ∧ nStep ≠ 0 ∧ hStep ≠ 0 ∧
      ‖(a.value-value t outN)-nStep‖/‖nStep‖ < weight k ∧
      ‖(a.value-value t outH)-hStep‖/‖hStep‖ < weight k := by
  have hz := ReturnMapReplay.encode_ok g a
  have cover := jump_ok hz jumped
  obtain ⟨dn,zn,hn⟩ := accurate_ok space hz (newton_ok cover) newt
  obtain ⟨dh,zh,hh⟩ := accurate_ok space hz (halley_ok cover) hal
  exact ⟨dn,dh,div_ne_zero zn dn,div_ne_zero zh dh,hn,hh⟩

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridStored
