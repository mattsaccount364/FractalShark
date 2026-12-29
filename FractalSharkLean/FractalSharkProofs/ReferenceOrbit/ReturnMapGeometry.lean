module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapAccuracy
public import FractalSharkProofs.ReferenceOrbit.Schedule
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! # Which orbits can repeat long prefixes?

A zoom path, an orbit segment and a numerical jump are three different
objects. We link parameter distance to a return radius and the radius to
a safe length. No membership or combinatorial classification of a copy of
the Mandelbrot set is assumed. The finite trace can include ST rounding. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapGeometry
noncomputable section

/-- Local finite-arithmetic contract through step n. A value at index
n+1 is never required. Zero noise includes the exact critical orbit. -/
structure Trace (c : ℂ) (z : ℕ → ℂ) (ν : ℝ) (n : ℕ) : Prop where
  start : z 0 = 0
  nonneg : 0 ≤ ν
  step : ∀ i < n, ‖z i * z i + c - z (i+1)‖ ≤ ν

variable {a c : ℂ} {z : ℕ → ℂ} {ν d : ℝ} {s n p : ℕ}

theorem Trace.exact (c : ℂ) (n : ℕ) : Trace c (orbit c) 0 n := by
  refine ⟨rfl,le_rfl,fun i _ => ?_⟩
  simp [orbit, pow_two]

theorem Trace.restrict (run : Trace c z ν n) (short : p ≤ n) : Trace c z ν p :=
  ⟨run.start,run.nonneg,fun i hi => run.step i (hi.trans_le short)⟩

/-- Absolute difference from the exact orbit of a nearby parameter a.
The parameter offset d is paid at every single iteration. -/
def displacement (a : ℂ) (d ν : ℝ) : ℕ → ℝ
  | 0 => 0
  | i+1 => (2*‖orbit a i‖ + displacement a d ν i) * displacement a d ν i + d + ν

/-- The error after subtracting the derivative times the *complex*
offset. Only quadratic displacement and arithmetic noise drive it. -/
def nonlinear (a : ℂ) (d ν : ℝ) : ℕ → ℝ
  | 0 => 0
  | i+1 => 2*‖orbit a i‖ * nonlinear a d ν i + (displacement a d ν i)^2 + ν

theorem near_parameter (run : Trace c z ν n) (near : ‖c-a‖ ≤ d) :
    ‖z n - orbit a n‖ ≤ displacement a d ν n ∧
    ‖z n - orbit a n - exactDerivative a n * (c-a)‖ ≤ nonlinear a d ν n := by
  induction n with
  | zero => simp [run.start,orbit,exactDerivative,displacement,nonlinear]
  | succ i ih =>
    obtain ⟨dist,first⟩ := ih (run.restrict (Nat.le_succ i))
    have noise := run.step i (Nat.lt_succ_self _)
    have size : ‖z i + orbit a i‖ ≤ 2*‖orbit a i‖ + displacement a d ν i := by
      have h := norm_add_le (z i - orbit a i) (orbit a i)
      rw [sub_add_cancel] at h
      linarith only [h,dist,norm_add_le (z i) (orbit a i)]
    rw [orbit, exactDerivative, displacement, nonlinear]
    constructor
    · rw [show z (i+1) - (orbit a i ^ 2 + a) =
          (z i + orbit a i)*(z i - orbit a i) + (c-a) - (z i*z i+c-z (i+1)) by ring]
      refine (norm_sub_le _ _).trans (add_le_add ((norm_add_le _ _).trans
        (add_le_add ?_ near)) noise)
      rw [norm_mul]
      exact mul_le_mul size dist (norm_nonneg _) ((norm_nonneg _).trans size)
    · rw [show z (i+1) - (orbit a i ^ 2 + a) - (2*orbit a i*exactDerivative a i+1)*(c-a) =
           2*orbit a i * (z i-orbit a i-exactDerivative a i*(c-a)) +
             (z i-orbit a i)^2 - (z i*z i+c-z (i+1)) by ring]
      refine (norm_sub_le _ _).trans (add_le_add ((norm_add_le _ _).trans ?_) noise)
      rw [norm_mul, norm_mul, norm_pow, Complex.norm_ofNat]
      exact add_le_add (mul_le_mul_of_nonneg_left first (by positivity))
        (pow_le_pow_left₀ (norm_nonneg _) dist _)

/-- A period-p center gives both a sufficient return test and an obstruction.
The root need not have *least* period p. A very large sensitivity can undo
a very small change of parameter. -/
theorem center_band (run : Trace c z ν n) (period : p ≤ n) (center : orbit a p = 0)
    (near : ‖c-a‖ ≤ d) :
    ‖exactDerivative a p‖ * ‖c-a‖ - nonlinear a d ν p ≤ ‖z p‖ ∧
    ‖z p‖ ≤ min (displacement a d ν p)
      (‖exactDerivative a p‖ * ‖c-a‖ + nonlinear a d ν p) := by
  obtain ⟨dist,res⟩ := near_parameter (run.restrict period) near
  rw [center, sub_zero] at dist res
  have diff := norm_sub_norm_le (z p) (exactDerivative a p * (c-a))
  have rev := norm_sub_norm_le (exactDerivative a p * (c-a)) (z p)
  rw [norm_sub_rev] at rev
  rw [norm_mul] at diff rev
  exact ⟨by linarith only [rev,res], le_min dist (by linarith only [diff,res])⟩

/-- Total travel after a parameter selection, in the parameter plane,
not the zoom factor or the number of screen pixels. -/
def travel (path : ℕ → ℂ) (i k : ℕ) : ℝ :=
  ∑ j ∈ Finset.range k, ‖path (i+j+1)-path (i+j)‖

theorem travel_bound (path : ℕ → ℂ) (i k : ℕ) :
    ‖path (i+k)-path i‖ ≤ travel path i k := by
  induction k with
  | zero => simp [travel]
  | succ k ih =>
    unfold travel at *
    rw [Finset.sum_range_succ, ← Nat.add_assoc]
    conv => rhs; rw [add_comm]
    rw [show path (i+k+1)-path i = (path (i+k+1)-path (i+k)) + (path (i+k)-path i) by ring]
    exact (norm_add_le _ _).trans (add_le_add le_rfl ih)

/-- Consecutive zoom targets may be off-center. Each period has its own
sensitivity, travel allowance, noise floor and desired return radius.
The *same* final trace satisfies all the successful tests simultaneously.
There is no divisibility requirement between the periods. -/
theorem several_returns (path centers : ℕ → ℂ) (length : ℕ → ℕ) (radius : ℕ → ℝ)
    (last : ℕ) (run : Trace (path last) z ν n)
    (periods : ∀ i ≤ last, length i ≤ n ∧ orbit (centers i) (length i) = 0)
    (budget : ∀ i ≤ last,
      let distance := travel path i (last-i) + ‖path i - centers i‖
      min (displacement (centers i) distance ν (length i))
        (‖exactDerivative (centers i) (length i)‖ * distance +
          nonlinear (centers i) distance ν (length i)) ≤ radius i) :
    ∀ i ≤ last, ‖z (length i)‖ ≤ radius i := by
  intro i hi
  have close := travel_bound path i (last-i)
  rw [Nat.add_sub_of_le hi] at close
  have dist := (norm_add_le (path last-path i) (path i-centers i)).trans
    (add_le_add close le_rfl)
  rw [sub_add_sub_cancel] at dist
  obtain ⟨len,center⟩ := periods i hi
  exact (center_band run len center dist).2.trans ((min_le_min le_rfl
    (add_le_add (mul_le_mul_of_nonneg_left dist (norm_nonneg _)) le_rfl)).trans (budget i hi))

/-- The exact complex identity behind prefix reuse. The first displacement
is the square of the small return. Every later amplification uses the sum
of the *two* orbit values. This is an equality, even at a cancellation. -/
theorem prefix_identity (c : ℂ) (s j : ℕ) :
    orbit c (s+(j+1)) - orbit c (j+1) =
      orbit c s ^ 2 * ∏ k ∈ Finset.range j, (orbit c (s+(k+1)) + orbit c (k+1)) := by
  induction j with
  | zero => simp [orbit]
  | succ j ih =>
    rw [Finset.prod_range_succ, ← mul_assoc, ← ih, ← Nat.add_assoc s (j+1) 1]
    conv => lhs; lhs; rw [orbit]
    conv => lhs; rhs; rw [orbit]
    ring

theorem exact_growth (c : ℂ) (s j : ℕ) :
    ‖orbit c (s+(j+1)) - orbit c (j+1)‖ =
      ‖orbit c s‖ ^ 2 * ∏ k ∈ Finset.range j, ‖orbit c (s+(k+1)) + orbit c (k+1)‖ := by
  rw [prefix_identity, norm_mul, norm_pow, norm_prod]

/-! ## A reusable, finite-precision prefix

The index j starts at one, immediately after squaring the input. The
four fields below are functions of the prefix index only. In particular,
a profile is constructed once and can be used for arbitrary later inputs. -/

open InterpolatedReturnMap

def block (c t : ℂ) : ℕ → ℂ
  | 0 => 0
  | 1 => c+t
  | j+2 => block c t (j+1) * block c t (j+1) + c

structure Profile where
  upper : ℕ → ℝ
  variation : ℕ → ℝ
  slope : ℕ → ℝ
  floor : ℕ → ℝ

/-- A scan through the prefix using InterpolationDisk::Advance.
Inequalities allow conservative bounds and outward rounding. -/
structure Scanned (P : Profile) (z : ℕ → ℂ) (R ν : ℝ) (p : ℕ) : Prop where
  positive : 0 < p
  first : R + 2*ν ≤ P.variation 1
  slopeOne : 1 ≤ P.slope 1
  floorOne : ν ≤ P.floor 1
  upper : ∀ j, 1 ≤ j → j < p → ‖z j‖ ≤ P.upper j
  variation : ∀ j, 1 ≤ j → j < p →
    (2*P.upper j + P.variation j)*P.variation j + 2*ν ≤ P.variation (j+1)
  slope : ∀ j, 1 ≤ j → j < p →
    2*(P.upper j + P.variation j)*P.slope j ≤ P.slope (j+1)
  floor : ∀ j, 1 ≤ j → j < p →
    2*(P.upper j + P.variation j)*P.floor j + ν ≤ P.floor (j+1)

variable {R e : ℝ} {P : Profile} {t : ℂ}

/-- One induction supplies the weighted polynomial, transport and interior
bounds at *every* row, including the endpoint. The same profile is legal
at every previously observed input and at the new target. -/
theorem Scanned.disks (scan : Scanned P z R ν p) (run : Trace c z ν n)
    (room : s+p ≤ n) (inside : ‖z s*z s‖ ≤ R) (target : ‖t‖ ≤ R)
    (input : ‖t-z s*z s‖ ≤ e) :
    ∀ j, 1 ≤ j → j ≤ p → Disk R (fun u => block c u j) (z j) (z (s+j)) t
      (P.variation j) (P.slope j) (P.floor j) e := by
  have ep := (norm_nonneg _).trans input
  have pos := scan.positive
  intro j
  induction j with
  | zero => omega
  | succ j ih =>
    intro _ last
    cases j with
    | zero =>
      have old := run.step 0 (by omega)
      simp only [run.start,zero_mul,zero_add] at old
      have new := run.step s (by omega)
      rw [add_comm (z s*z s)] at new
      have d := first_step old new input inside
      exact ⟨.up d.expression scan.first,d.interior.trans scan.first,
        d.transfer.trans (add_le_add (mul_le_mul_of_nonneg_right scan.slopeOne ep)
          scan.floorOne)⟩
    | succ j =>
      have prev := ih (by omega) (by omega)
      rw [← Nat.add_assoc s (j+1) 1]
      exact prev.advance target ep (scan.upper _ (by omega) last)
        (run.step _ (by omega)) (run.step _ (by omega))
        (scan.variation _ (by omega) last) (scan.slope _ (by omega) last)
        (scan.floor _ (by omega) last)

/-- A bound on the actual finite-state square plus its clipped representation
can be tested entirely at the observed center. -/
theorem observed_square {x u : ℂ} {r δ : ℝ} (fresh : ‖x-u‖ ≤ δ)
    (rounding : ‖t-x*x‖ ≤ r) (budget : ‖t‖ + (r+(2*‖x‖+δ)*δ) < R/2) :
    ‖u*u‖ ≤ R ∧ ‖t‖ ≤ R/2 ∧ ‖t-u*u‖ ≤ r+(2*‖x‖+δ)*δ := by
  have shift := squared_input fresh rounding
  have uu := norm_sub_le t (t-u*u)
  rw [sub_sub_cancel] at uu
  have hi := (norm_nonneg _).trans shift
  exact ⟨by linarith [norm_nonneg t],by linarith only [hi,budget],shift⟩

/-- Bound the growth using any factors, including the sharper per-row
ones. The transients can grow, contract and grow again. -/
def gain (a : ℕ → ℝ) (j : ℕ) : ℝ := ∏ k ∈ Finset.range (j-1), a (k+1)

def drift (a loss : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | 1 => loss 1
  | j+2 => a (j+1) * drift a loss (j+1) + loss (j+2)

/-- Decompose the scan exactly into initial radius times a product and
transported local losses. Subtracting the computed product is a
mathematical identity, not a floating-point operation in the implementation. -/
def Profile.factor (P : Profile) (j : ℕ) : ℝ := 2 * P.upper j + P.variation j

def Profile.loss (P : Profile) (R : ℝ) : ℕ → ℝ
  | 0 => 0
  | 1 => P.variation 1 - R
  | j+2 => P.variation (j+2) - P.factor (j+1)*P.variation (j+1)

theorem growth (P : Profile) (R : ℝ) (j : ℕ) (pos : 1 ≤ j) :
    P.variation j = gain P.factor j * R + drift P.factor (P.loss R) j := by
  induction j with
  | zero => omega
  | succ j ih =>
    cases j with
    | zero => simp [gain,drift,Profile.loss]
    | succ j =>
      have prev := ih (by omega)
      simp only [gain, Nat.add_sub_cancel] at prev ⊢
      rw [Finset.prod_range_succ, drift, Profile.loss]
      linarith only [congrArg (fun x => P.factor (j+1)*x) prev]

/-- Exact per-row limiting condition. It works even if the product is
zero, in which case only the floor matters. -/
theorem safe_iff (P : Profile) (R : ℝ) (margin : ℕ → ℝ) (p : ℕ) :
    (∀ j, 1 ≤ j → j < p → P.variation j < margin j) ↔
    (∀ j, 1 ≤ j → j < p → gain P.factor j * R <
      margin j - drift P.factor (P.loss R) j) := by
  apply forall_congr'
  intro j
  apply forall_congr'
  intro pos
  rw [growth P R j pos, lt_sub_iff_add_lt]

/-- The outward loss includes two local rounding allowances, even
at a near return whose input uncertainty is negligible. -/
theorem loss_floor (scan : Scanned P z R ν p) {j : ℕ} (pos : 1 ≤ j) (last : j ≤ p) :
    2*ν ≤ P.loss R j := by
  cases j with
  | zero => omega
  | succ j =>
    cases j with
    | zero => rw [Profile.loss]; linarith only [scan.first]
    | succ j =>
      rw [Profile.loss, Profile.factor]
      linarith only [scan.variation (j+1) (by omega) last]

/-- A sufficient test with factors fixed in advance. While the radius
stays below m, replacing D by m in the amplification factor is safe.
Here extra bounds the actual outward loss (including scalar roundoff).
This yields a parameter-only forecast after supplying the prefix upper
bounds, component margins and an arithmetic budget. -/
theorem enough_room {m extra : ℕ → ℝ} (scan : Scanned P z R ν p)
    (radius : 0 ≤ R) (noise : 0 ≤ ν) (loss : ∀ j, 1 ≤ j → j ≤ p → P.loss R j ≤ extra j)
    (fits : ∀ j, 1 ≤ j → j < p →
      let a := fun i => 2*P.upper i + m i
      gain a j * R + drift a extra j < m j) :
    ∀ j, 1 ≤ j → j < p → P.variation j < m j := by
  let a := fun i => 2*P.upper i+m i
  have bound : ∀ j, 1 ≤ j → j ≤ p → 0 ≤ P.variation j ∧
      P.variation j ≤ gain a j * R + drift a extra j := by
    intro j
    induction j with
    | zero => omega
    | succ j ih =>
      intro _ last
      cases j with
      | zero =>
        have l := loss 1 le_rfl last
        simp only [Profile.loss] at l
        simp [gain,drift]
        constructor <;> linarith only [l,scan.first,radius,noise]
      | succ j =>
        obtain ⟨pos,upper⟩ := ih (by omega) (by omega)
        have small := upper.trans_lt (fits (j+1) (by omega) last)
        have up := (norm_nonneg _).trans (scan.upper (j+1) (by omega) last)
        have mult : 0 ≤ 2*P.upper (j+1) + P.variation (j+1) := by positivity
        have cmp : P.factor (j+1)*P.variation (j+1) ≤
            a (j+1)*(gain a (j+1)*R + drift a extra (j+1)) := by
          apply mul_le_mul _ upper pos
          · unfold a; linarith only [up,pos,small]
          · exact add_le_add le_rfl small.le
        have l := loss (j+2) (by omega) last
        rw [Profile.loss] at l
        constructor
        · exact le_trans (by positivity) (scan.variation (j+1) (by omega) last)
        · simp only [gain, Nat.add_sub_cancel] at cmp ⊢
          rw [Finset.prod_range_succ, drift]
          linarith only [l,cmp]
  exact fun j pos last => (bound j pos last.le).2.trans_lt (fits j pos last)

/-- A radius-r return provides a radius-r² input at the first step.
The source offset and the prefix length are independent. -/
theorem Scanned.visit {r : ℝ} (scan : Scanned P z R ν p) (run : Trace c z ν n)
    (room : s+p ≤ n) (near : ‖z s‖ ≤ r) (inside : r^2 ≤ R) :
    ∀ j, 1 ≤ j → j ≤ p → ‖z (s+j)-z j‖ ≤ P.variation j := by
  have square : ‖z s*z s‖ ≤ R := by
    rw [norm_mul, ← pow_two]
    exact (pow_le_pow_left₀ (norm_nonneg _) near _).trans inside
  intro j pos last
  exact (scan.disks run room square square (e := 0) (by simp) j pos last).interior

/-- The same profile certifies all visits whenever a block ends back in
its input disk. The statement concerns the finite trace, not only a
mathematical attracting basin. An orbit may stop before any given visit. -/
theorem invariant_returns {r : ℝ} (scan : Scanned P z R ν p) (run : Trace c z ν n)
    (near : ‖z s‖ ≤ r) (inside : r^2 ≤ R) (trapped : ‖z p‖ + P.variation p ≤ r) :
    ∀ k, s+k*p ≤ n → ‖z (s+k*p)‖ ≤ r := by
  intro k
  induction k with
  | zero => simpa using fun _ : s ≤ n => near
  | succ k ih =>
    rw [Nat.succ_mul, ← Nat.add_assoc]
    intro room
    have diff := scan.visit run room (ih (by omega)) inside p scan.positive le_rfl
    have tri := norm_add_le (z p) (z (s+k*p+p)-z p)
    rw [add_sub_cancel] at tri
    exact tri.trans ((add_le_add le_rfl diff).trans trapped)

/-- Generalize from a single radius to many visits. A protected prefix
plus the center-band conditions imply eligibility of *all* copied
interiors, independent of the endpoint solver and its separate checks. -/
theorem interior_from_center {a : ℂ} {r : ℝ} {m : ℕ → ℝ} {w : ℕ → ℂ}
    {fmt : SampleConversion.Format} (run : Trace c z ν n) (room : s+p ≤ n)
    (past : 0 < s) (center : orbit a s = 0) (near : ‖c-a‖ ≤ d)
    (depth : min (displacement a d ν s)
      (‖exactDerivative a s‖ * d + nonlinear a d ν s) ≤ r)
    (inside : r^2 ≤ R) (scan : Scanned P z R ν p)
    (clear : ∀ j, 1 ≤ j → j < p → gain P.factor j * R <
      m j - drift P.factor (P.loss R) j)
    (reserved : ∀ j, 1 ≤ j → j < p →
      Reserved fmt (z j).re (m j) (w j).re ∧ Reserved fmt (z j).im (m j) (w j).im) :
    ∀ j, 1 ≤ j → j < p → Published fmt z (s+j) (w j) := by
  have small := (center_band run (by omega : s ≤ n) center near).2.trans
    ((min_le_min le_rfl (add_le_add (mul_le_mul_of_nonneg_left near (norm_nonneg _))
      le_rfl)).trans depth)
  have square : ‖z s*z s‖ ≤ R := by
    rw [norm_mul, ← pow_two]
    exact (pow_le_pow_left₀ (norm_nonneg _) small _).trans inside
  intro j pos last
  have disk := scan.disks run room square square (e := 0) (by simp) j pos last.le
  obtain ⟨x,y⟩ := reserved j pos last
  exact .interior (by omega) disk (((safe_iff ..).mpr clear) j pos last).le x y

/-- A converse test. If the lower side of the center band already exceeds
the permitted radius, this center cannot justify that particular jump.
A shorter or differently centered block may remain available. -/
theorem outside_disk {r : ℝ} (run : Trace c z ν n) (period : p ≤ n)
    (center : orbit a p = 0) (near : ‖c-a‖ ≤ d)
    (obstruction : r + nonlinear a d ν p < ‖exactDerivative a p‖ * ‖c-a‖) :
    r < ‖z p‖ := by
  linarith only [(center_band run period center near).1,obstruction]

/-- Holding the anchor error fixed, each additional k bits of return
depth buys exactly 2k bits in the squared-input term. This gain cannot
be applied to the independent noise and data terms. -/
theorem return_bits (u : ℂ) (k : ℕ) (near : ‖u‖ ≤ 1/(2:ℝ)^k) :
    ‖u*u‖ ≤ 1/(2:ℝ)^(2*k) := by
  rw [norm_mul, ← pow_two, Nat.mul_comm 2 k, pow_mul]
  simpa only [div_pow,one_pow] using pow_le_pow_left₀ (norm_nonneg _) near 2

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapGeometry


