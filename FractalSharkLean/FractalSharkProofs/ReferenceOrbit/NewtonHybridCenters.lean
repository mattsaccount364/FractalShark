module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridIsolation
public import FractalSharkProofs.ReferenceOrbit.NewtonHybridJump
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Does a measured near-return actually have a nearby center?
Independently enclose the whole parameter disk, its derivative, and
the point value at its center. The verifier can confirm a least period,
a two-sided distance bracket, and the improvement after a proposed
correction. It never takes the existence of the desired root as input.
This audit visits every index, unlike the jump being investigated. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridCenters
section

open FeatureEndpoint ReturnMapBall ReturnMapMagnitude NewtonHybridJump NewtonHybridReplay
open GPU.Research.IntegerScan (G unit)

structure Cover where
  value : Ball
  disk : Ball
  slope : Ball

def initial : Cover := ⟨origin,origin,origin⟩

def widen (g : G) (z : Ball) (h : ℕ) := grow z (ceilShift (unit g) h)

def step (g : G) (z parameter : Ball) (s : Cover) : Cover :=
  let d := s.disk.times g s.slope
  ⟨(s.value.sq g).plus z, (s.disk.sq g).plus parameter, (d.plus d).plus (identity g)⟩

/-- A disk containing zero at a proper divisor may hide a smaller
period. Reject it. The size cap just stops an escaping interval before
its bit length doubles repeatedly. -/
def tick (g : G) (z parameter : Ball) (p : ℕ) (prior : Option (ℕ × Cover)) :
    Option (ℕ × Cover) := do
  let (j,s) ← prior
  if magnitude s.disk > 4*(unit g:ℤ) then none
  else if 0 < j ∧ j ∣ p ∧ below origin s.disk 0 = false then none
  else some (j+1,step g z parameter s)

def scan (g : G) (z : Ball) (h p : ℕ) :=
  (tick g z (widen g z h) p)^[p] (some (0,initial))

def floorSize (w : Ball) : ℤ := (square w).toNat.sqrt

/-- Bracket the correction on both sides using the derivative disk
on the whole neighborhood. Both integer square roots are checked.
All three radii and both proposed roots of sums of squares are in
grid units. -/
def passes (s : Cover) (h : ℕ) : Bool :=
  let a := floorSize s.value
  let b := floorSize s.slope
  decide (fits s.value a ∧ fits s.slope b ∧
    (a+1+s.value.rad)*2^h < b-s.slope.rad ∧
    b+1+s.slope.rad < (a-s.value.rad)*2^(h+1))

/-- Verify any proposed displacement enclosed as a fraction. Its
defect from the frozen-inverse step and the contraction cost must
each be below 2^(-k) times the disk radius. Including the numerator
radius lets a check refer to the actual change of stored coordinates. -/
def within (g : G) (s : Cover) (h k : ℕ) (v : Fraction Ball) : Bool :=
  let m := point s.slope
  let defect := difference (v.num.times g m) (s.value.times g v.den)
  decide (s.slope.rad*2^k < floorSize s.slope) && below defect (m.times g v.den) (h+k)

def improves (g : G) (s : Cover) (h k : ℕ) (v : Fraction Ball) : Bool :=
  within g s h k ⟨point v.num,point v.den⟩

variable {g : G} {c b : ℂ} {z : Ball} {s : Cover} {h p i j : ℕ}

theorem widen_ok (hz : z.contains g c) (dist : ‖b-c‖ ≤ weight h) :
    (widen g z h).contains g b := by
  apply grow_ok hz
  have u : amount g (unit g) = 1 := by
    simp [amount, div_self (unit_pos g).ne']
  have eq := shift_bound g (unit g) h
  rw [u,one_mul] at eq
  exact dist.trans eq

/-- The value at the particular center is tracked separately. Using
the radius of the whole disk as a residual would count the parameter
variation twice in the self-map test. -/
structure Valid (g : G) (c b : ℂ) (p i : ℕ) (s : Cover) : Prop where
  atPoint : s.value.contains g (orbit c i)
  atDisk : s.disk.contains g (orbit b i)
  uniform : s.slope.contains g (exactDerivative b i)
  shorter : ∀ d, 0 < d → d < i → d ∣ p → orbit b d ≠ 0

theorem prefix_ok (hz : z.contains g c) (dist : ‖b-c‖ ≤ weight h)
    (ok : (tick g z (widen g z h) p)^[i] (some (0,initial)) = some (j,s)) :
    j = i ∧ Valid g c b p i s := by
  induction i generalizing j s with
  | zero =>
    simp only [Function.iterate_zero_apply,Option.some.injEq,Prod.mk.injEq] at ok
    obtain ⟨rfl,rfl⟩ := ok
    exact ⟨rfl,origin_ok g,origin_ok g,origin_ok g,fun _ _ lt => False.elim (by omega)⟩
  | succ i ih =>
    rw [Function.iterate_succ_apply'] at ok
    cases prev : (tick g z (widen g z h) p)^[i] (some (0,initial)) with
    | none => simp [prev,tick] at ok
    | some old =>
      obtain ⟨r,t⟩ := old
      obtain ⟨rfl,good⟩ := ih prev
      rw [prev] at ok
      simp only [tick,Option.bind_eq_bind,Option.bind_some] at ok
      split at ok
      · contradiction
      split at ok
      · contradiction
      next keep =>
        simp only [Option.some.injEq,Prod.mk.injEq] at ok
        obtain ⟨rfl,rfl⟩ := ok
        have term := times_ok good.atDisk good.uniform
        have slope := plus_ok (plus_ok term term) (identity_ok g)
        rw [← two_mul,← mul_assoc] at slope
        refine ⟨rfl,plus_ok (sq_ok good.atPoint) hz,plus_ok (sq_ok good.atDisk)
          (widen_ok hz dist),slope,?_⟩
        intro d pos lt divides
        by_cases eq : d = r
        · subst d
          have away : below origin t.disk 0 = true := by
            cases test : below origin t.disk 0
            · exact False.elim (keep ⟨pos,divides,test⟩)
            · rfl
          have strict := below_ok (origin_ok g) good.atDisk away
          exact norm_pos_iff.mp (by simpa using strict)
        exact good.shorter d pos (by omega) divides

theorem scan_ok (hz : z.contains g c) (dist : ‖b-c‖ ≤ weight h)
    (ok : scan g z h p = some (j,s)) : j = p ∧ Valid g c b p p s := prefix_ok hz dist ok

/-- The slope radius has to be subtracted before the upper-distance
test, but added for the lower-distance test. Roundoff in the point
evaluation is distinct from the variation of the derivative. -/
theorem band (value : s.value.contains g c) (pass : passes s h = true) :
    let m := center g s.slope
    let e := amount g s.slope.rad
    ‖c‖ < (‖m‖-e)*weight h ∧ (‖m‖+e)*weight (h+1) < ‖c‖ := by
  simp only [passes,decide_eq_true_eq] at pass
  obtain ⟨fa,fb,top,bot⟩ := pass
  obtain ⟨al,ah⟩ := bound value fa
  obtain ⟨bl,bh⟩ := bound (point_ok g s.slope) (show fits (point s.slope) (floorSize s.slope) from fb)
  simp only [point,Int.cast_zero,sub_zero,add_zero] at bl bh
  have t : ((floorSize s.value:ℝ)+1+s.value.rad)*2^h <
      (floorSize s.slope:ℝ)-s.slope.rad := by exact_mod_cast top
  have b : (floorSize s.slope:ℝ)+1+s.slope.rad <
      ((floorSize s.value:ℝ)-s.value.rad)*2^(h+1) := by exact_mod_cast bot
  have hi := ((mul_lt_mul_of_pos_right ah (by positivity : (0:ℝ) < 2^h)).trans t).trans_le
    (sub_le_sub bl (le_refl _))
  have lo := ((add_lt_add_of_lt_of_le bh (le_refl _)).trans b).trans_le
    (mul_le_mul_of_nonneg_right al (by positivity))
  have hu := unit_pos g
  dsimp only [weight,amount]
  constructor
  · rw [← mul_div_assoc,mul_one,lt_div_iff₀ (by positivity)]
    apply lt_of_mul_lt_mul_right _ hu.le
    rw [sub_mul,div_mul_cancel₀ _ hu.ne',mul_right_comm]
    exact hi
  · rw [← mul_div_assoc,mul_one,div_lt_iff₀ (by positivity)]
    apply lt_of_mul_lt_mul_right _ hu.le
    rw [add_mul,div_mul_cancel₀ _ hu.ne',mul_right_comm ‖c‖]
    exact lo

theorem uniform_disk (hz : z.contains g c) (ok : scan g z h p = some (j,s)) :
    ∀ b, ‖b-c‖ ≤ weight h → ‖exactDerivative b p-center g s.slope‖ ≤ amount g s.slope.rad := by
  intro b hb
  have held := (scan_ok hz hb ok).2.uniform
  rw [Ball.contains,scaled_value,norm_sub_rev] at held
  exact held

/-- Compare the root with one frozen-inverse correction. The unknown
distance occurs on the right, so this gives both a forward error
bound and the reverse bound needed to certify a distance annulus. -/
theorem frozen {m : ℂ} {e : ℝ} (hm : m ≠ 0)
    (uniform : ∀ x, ‖x-c‖ ≤ weight h → ‖exactDerivative x p-m‖ ≤ e)
    (root : orbit b p = 0) (close : ‖c-b‖ ≤ weight h) :
    ‖(c-orbit c p/m)-b‖ ≤ e/‖m‖*‖c-b‖ := by
  have hc := Metric.mem_closedBall_self (x := c) (weight_pos h).le
  have hb : b ∈ Metric.closedBall c (weight h) := by
    rwa [Metric.mem_closedBall,dist_eq_norm,norm_sub_rev]
  have step := NewtonHybridIsolation.contraction hm uniform c b hc hb
  rw [dist_eq_norm,dist_eq_norm] at step
  simpa only [GPU.Refinement.correctionMap,root,mul_zero,sub_zero,inv_mul_eq_div] using step

/-- The lower half of the distance bracket uses the largest possible slope.
The upper half uses the contraction with its smallest admissible slope. -/
theorem annulus (hp : 0 < p) (hz : z.contains g c) (ok : scan g z h p = some (j,s))
    (pass : passes s h = true) :
    ∃ root, weight (h+1) < ‖c-root‖ ∧ ‖c-root‖ < weight h ∧ GPU.Period.LeastPeriod root p ∧
      (∀ a, ‖a-c‖ ≤ weight h → orbit a p = 0 → a = root) := by
  have positive := weight_pos h
  have atC : ‖c-c‖ ≤ weight h := by simpa using positive.le
  have uniform := uniform_disk hz ok
  obtain ⟨move,lo⟩ := band (scan_ok hz atC ok).2.atPoint pass
  have safe := sub_pos.mp (pos_of_mul_pos_left ((norm_nonneg _).trans_lt move) positive.le)
  obtain ⟨root,close,period,unique⟩ := NewtonHybridIsolation.isolate_disk hp positive.le uniform
    safe move.le (fun _ hb => (scan_ok hz hb ok).2.shorter)
  let m := center g s.slope
  let e := amount g s.slope.rad
  have nn : 0 ≤ e := (norm_nonneg _).trans (uniform c atC)
  have pos : 0 < ‖m‖ := nn.trans_lt safe
  have step := frozen (norm_pos_iff.mp pos) uniform period.2.1 close
  rw [div_mul_eq_mul_div,le_div_iff₀ pos] at step
  have upper := norm_sub_le (c-root) (c-orbit c p/m-root)
  rw [sub_sub_sub_cancel_right,sub_sub_cancel,norm_div] at upper
  have lower := norm_add_le (c-orbit c p/m-root) (orbit c p/m)
  rw [show c-orbit c p/m-root+orbit c p/m = c-root by ring,norm_div] at lower
  have high := (div_le_iff₀ pos).mp upper
  rw [add_comm _ (‖orbit c p‖ / ‖m‖),← sub_le_iff_le_add,le_div_iff₀ pos] at lower
  refine ⟨root,?_,?_,period,unique⟩
  · apply lt_of_mul_lt_mul_left _ (show 0 ≤ ‖m‖+e from by positivity)
    exact lo.trans_le (by linarith only [step,high])
  · apply lt_of_mul_lt_mul_left _ (sub_nonneg.mpr safe.le)
    exact lt_of_le_of_lt (by linarith only [step,lower]) move

/-- Check the actual correction even when the numerator or denominator
were produced indirectly. A zero denominator cannot pass. -/
theorem within_ok {v : Fraction Ball} {k : ℕ} {x d : ℂ}
    (input : v.encloses g ⟨x,d⟩) (hz : z.contains g c) (ok : scan g z h p = some (j,s))
    (pass : passes s h = true) (check : within g s h k v = true)
    (root : orbit b p = 0) (close : ‖c-b‖ ≤ weight h) :
    d ≠ 0 ∧ ‖(c-x/d)-b‖ < 2*weight (h+k) := by
  simp only [within, Bool.and_eq_true, decide_eq_true_eq] at check
  have atC : ‖c-c‖ ≤ weight h := by simpa using (weight_pos h).le
  have value := (scan_ok hz atC ok).2.atPoint
  have hm := point_ok g s.slope
  have num : v.num.contains g x := input.1
  have den : v.den.contains g d := input.2
  have test := below_ok (difference_ok (times_ok num hm) (times_ok value den))
    (times_ok hm den) check.2
  let m := center g s.slope
  let e := amount g s.slope.rad
  obtain ⟨nm,nd⟩ := mul_ne_zero_iff.mp (norm_pos_iff.mp ((by positivity :
    0 ≤ ‖x*m-orbit c p*d‖*2^(h+k)).trans_lt test))
  have pos : 0 < ‖m‖ := norm_pos_iff.mpr nm
  have residual : ‖x/d-orbit c p/m‖ < weight (h+k) := by
    rw [div_sub_div _ _ nd nm,norm_div,weight,
      div_lt_div_iff₀ (norm_pos_iff.mpr (mul_ne_zero nd nm)) (by positivity),one_mul,
      mul_comm d m,mul_comm d (orbit c p)]
    exact test
  simp only [passes,decide_eq_true_eq] at pass
  have lo := (bound hm (show fits (point s.slope) (floorSize s.slope) from pass.2.1)).1
  simp only [point,Int.cast_zero,sub_zero] at lo
  have raw : (s.slope.rad:ℝ)*2^k < floorSize s.slope := by exact_mod_cast check.1
  have rate : e/‖m‖ < weight k := by
    rw [weight,div_lt_div_iff₀ pos (by positivity),one_mul]
    unfold e amount
    rw [div_mul_eq_mul_div,div_lt_iff₀ (unit_pos g)]
    exact raw.trans_le lo
  have offset := (frozen nm (uniform_disk hz ok) root close).trans
    ((mul_le_mul_of_nonneg_right rate.le (norm_nonneg _)).trans
      (mul_le_mul_of_nonneg_left close (weight_pos _).le))
  rw [show weight k * weight h = weight (h+k) by
    rw [weight,weight,weight,pow_add,mul_comm]; ring] at offset
  refine ⟨nd,?_⟩
  have triangle := norm_sub_le_norm_sub_add_norm_sub (c-x/d) (c-orbit c p/m) b
  rw [sub_sub_sub_cancel_left,norm_sub_rev (orbit c p/m)] at triangle
  rw [two_mul]
  exact triangle.trans_lt (add_lt_add_of_lt_of_le residual offset)

/-- The independent test works with any proposed numerator and
denominator. It includes input and output scales but excludes rounding
the final quotient or subtracting it in a finite format. -/
theorem corrects {v : Fraction Ball} {k : ℕ}
    (hz : z.contains g c) (ok : scan g z h p = some (j,s))
    (pass : passes s h = true) (check : improves g s h k v = true)
    (root : orbit b p = 0) (close : ‖c-b‖ ≤ weight h) :
    center g v.den ≠ 0 ∧ ‖(c-proposal g v)-b‖ < 2*weight (h+k) := by
  exact within_ok (v := ⟨point v.num,point v.den⟩) (x := center g v.num) (d := center g v.den)
    ⟨point_ok g _,point_ok g _⟩ hz ok pass check root close

/-- Both corrections are checked against the same unique center.
The proof does not require that the numerical proposals use a
particular implementation, precision or return-map construction. -/
theorem same_center {u v : Fraction Ball} {k : ℕ}
    (hp : 0 < p) (hz : z.contains g c) (ok : scan g z h p = some (j,s))
    (pass : passes s h = true) (first : improves g s h k u = true)
    (second : improves g s h k v = true) :
    ∃ root, GPU.Period.LeastPeriod root p ∧ weight (h+1) < ‖c-root‖ ∧ ‖c-root‖ < weight h ∧
      (∀ a, ‖a-c‖ ≤ weight h → orbit a p = 0 → a = root) ∧
      ‖(c-proposal g u)-root‖ < 2*weight (h+k) ∧ ‖(c-proposal g v)-root‖ < 2*weight (h+k) := by
  obtain ⟨root,far,close,period,unique⟩ := annulus hp hz ok pass
  exact ⟨root,period,far,close,unique,
    (corrects hz ok pass first period.2.1 close.le).2,
    (corrects hz ok pass second period.2.1 close.le).2⟩

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridCenters
