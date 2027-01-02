module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapChain
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! # Sufficient conditions for sustained jumps

A useful return has to leave room for both its endpoint's inherited
uncertainty and the newly injected error. An invariant radius gives a
finite-horizon certificate for arbitrarily many blocks. Successive
blocks may use different observations and a different number of nodes. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapReuse
noncomputable section

open HierarchicalReturnMap InterpolatedReturnMap ReturnMapGeometry ReturnMapChain
open scoped Classical

/-- A = sensitivity to t, U = maximum magnitude of the stored input,
C = independent error (analytic, measured, rounding and floor).
The inherited error occurs *inside* the square. -/
def carry (A U C e : ℝ) : ℝ := C + A * ((2*U+e)*e)

theorem carry_mono {A U C e e' : ℝ} (a : 0 ≤ A) (u : 0 ≤ U) (lo : 0 ≤ e) (hi : e ≤ e') :
    carry A U C e ≤ carry A U C e' := by
  have := lo.trans hi
  unfold carry
  gcongr

/-- Completing the square locates the best possible invariant budget
for this uniform positive majorant. The condition is exact for the
majorant and can be pessimistic for an actual orbit with cancellation. -/
theorem square_balance (A U C e : ℝ) :
    4*A*(carry A U C e-e) =
      (2*A*e-(1-2*A*U))^2 + 4*A*C - (1-2*A*U)^2 := by
  unfold carry
  ring

theorem invariant_iff {A U C : ℝ} (a : 0 < A) (cost : 0 < C) :
    (∃ e : ℝ, 0 ≤ e ∧ carry A U C e ≤ e) ↔
      2*A*U < 1 ∧ 4*A*C ≤ (1-2*A*U)^2 := by
  constructor
  · rintro ⟨e,lo,ok⟩
    have stable : 2*A*U < 1 := by
      by_contra! h
      unfold carry at ok
      linarith only [mul_le_mul_of_nonneg_right h lo, cost, ok,
        mul_nonneg a.le (sq_nonneg e)]
    have bill := mul_nonpos_of_nonneg_of_nonpos (by positivity : 0 ≤ 4*A)
      (sub_nonpos.mpr ok)
    rw [square_balance] at bill
    exact ⟨stable,by linarith only [bill,sq_nonneg (2*A*e-(1-2*A*U))]⟩
  · rintro ⟨stable,budget⟩
    let e := (1-2*A*U)/(2*A)
    have eq : 2*A*e = 1-2*A*U := mul_div_cancel₀ _ (by positivity)
    refine ⟨e,div_nonneg (sub_nonneg.mpr stable.le) (by positivity),?_⟩
    have h := square_balance A U C e
    rw [eq,sub_self,zero_pow (by decide : 2 ≠ 0)] at h
    exact sub_nonpos.mp (nonpos_of_mul_nonpos_right (by linarith only [h,budget])
      (by positivity : 0 < 4*A))

/-- A finite chain can be useful even when no positive uniform invariant
exists. The sum pays a new independent error on each endpoint. -/
theorem finite_chain {A U B C : ℝ} {E : ℕ → ℝ} (n : ℕ)
    (a : 0 ≤ A) (u : 0 ≤ U) (b : 0 ≤ B)
    (bound : ∀ i < n, 0 ≤ E i ∧ E i ≤ B)
    (step : ∀ i < n, E (i+1) ≤ carry A U C (E i)) :
    let L := A * (2*U+B)
    E n ≤ L^n * E 0 + (∑ i ∈ Finset.range n, L^i) * C := by
  let L := A * (2*U+B)
  have pos : 0 ≤ L := by unfold L; positivity
  have chain : ∀ j ≤ n, E j ≤ L^j * E 0 + (∑ i ∈ Finset.range j, L^i) * C := by
    intro j
    induction j with
    | zero => simp
    | succ j ih =>
      intro hj
      obtain ⟨lo,hi⟩ := bound j hj
      have first : E (j+1) ≤ C+L*E j := by
        refine (step j hj).trans ?_
        unfold carry L
        rw [mul_assoc]
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_right (add_le_add le_rfl hi) lo) a)
      have h := mul_le_mul_of_nonneg_left (ih (by omega)) pos
      rw [Finset.sum_range_succ', pow_succ', pow_zero]
      simp only [pow_succ', ← Finset.mul_sum]
      linarith only [h,first]
  exact chain n le_rfl

/-- Shared facts from a single prefix scan. b bounds the true return,
e its retained error, ρ the rounding of a stored square, and d the
allowed new interpolation error. All fields are absolute magnitudes. -/
structure Family (fmt : SampleConversion.Format) (z w : ℕ → ℂ) (ν : ℝ) (p : ℕ) where
  profile : Profile
  R : ℝ
  positive : 0 < R
  scan : Scanned profile z R ν p
  m : ℕ → ℝ
  margins : ∀ j, 1 ≤ j → j < p → profile.variation j ≤ m j
  guards : ∀ j, 1 ≤ j → j < p → profile.upper j + profile.variation j ≤ 4
  protectedRows : ∀ j, 1 ≤ j → j < p →
    Reserved fmt (z j).re (m j) (w j).re ∧ Reserved fmt (z j).im (m j) (w j).im
  b : ℝ
  e : ℝ
  ρ : ℝ
  d : ℝ
  nonneg : 0 ≤ e
  slope : 0 ≤ profile.slope p
  trapped : ‖z p‖ + profile.variation p ≤ b
  entry : (b+e)^2 + 2*ρ + (2*(b+e)+e)*e < R/2
  inside : (b+e) + e ≤ 4
  stable : carry (profile.slope p) (b+e) (d + profile.slope p*ρ + profile.floor p) e ≤ e

variable {fmt : SampleConversion.Format} {c : ℂ} {z w center : ℕ → ℂ} {ν : ℝ}
    {s p k n batch ordinary skipped cuts : ℕ}

/-- The observations and arithmetic for one application of a family.
The target disk and the endpoint error are deliberately absent. Both
will follow by induction. A fit is useful only if its output gate passes. -/
structure Trial (fam : Family fmt z w ν p) (c : ℂ) (x y : ℂ) (s : ℕ) where
  copy : ∀ j, 1 ≤ j → j < p → w (s+j) = w j
  t : ℂ
  round : ‖t-x*x‖ ≤ fam.ρ
  nodes : Finset ℂ
  zero : 0 ∈ nodes
  inside : ∀ i ∈ nodes, ‖i‖ ≤ fam.R/2
  arithmetic : ℝ
  data : Accumulate (fun u => block c u p) nodes t (nodes.erase 0) y arithmetic
  added : ℝ
  analytic : arithmetic + fam.profile.variation p *
    ∏ j ∈ nodes, (2*‖t-j‖/fam.R) ≤ added
  cost : added ≤ fam.d
  budget : ℝ
  preserve : added < budget
  real : Bounded fmt y.re fam.e (w (s+p)).re
  imag : Bounded fmt y.im fam.e (w (s+p)).im

variable {fam : Family fmt z w ν p} {x y : ℂ}

theorem entry_bound (trial : Trial fam c x y s) (near : ‖z s‖ ≤ fam.b)
    (valid : ‖x-z s‖ ≤ fam.e) :
    ‖x‖ ≤ fam.b+fam.e ∧
    ‖trial.t‖ + (fam.ρ + (2*‖x‖+fam.e)*fam.e) < fam.R/2 := by
  have mag := norm_add_le (z s) (x-z s)
  rw [add_sub_cancel] at mag
  have size := mag.trans (add_le_add near valid)
  have sq := norm_add_le (trial.t-x*x) (x*x)
  rw [sub_add_cancel,norm_mul,← pow_two ‖x‖] at sq
  have shift := mul_le_mul_of_nonneg_right size fam.nonneg
  exact ⟨size,by linarith only [sq,trial.round,fam.entry,shift,
    pow_le_pow_left₀ (norm_nonneg _) size 2]⟩

/-- Constructor from budget and local observations. The source and
destination need no assumption of equal centers or equal projections. -/
def Trial.jump (trial : Trial fam c x y s) (past : p ≤ s)
    (near : ‖z s‖ ≤ fam.b) (valid : ‖x-z s‖ ≤ fam.e) :
    Jump fmt c z w ν ⟨s,x,fam.e⟩ ⟨s+p,y,fam.e⟩ p where
  next := rfl
  past := past
  profile := fam.profile
  R := fam.R
  positive := fam.positive
  scan := fam.scan
  margin := fam.m
  room := fam.margins
  reserved := by
    intro j lo hi
    dsimp only
    rw [trial.copy j lo hi]
    exact fam.protectedRows j lo hi
  t := trial.t
  round := fam.ρ
  square := trial.round
  small := (entry_bound trial near valid).2
  nodes := trial.nodes
  zero := trial.zero
  inside := trial.inside
  arithmetic := trial.arithmetic
  data := trial.data
  added := trial.added
  analytic := .ordinary trial.analytic
  budget := trial.budget
  preserve := trial.preserve
  total := by
    dsimp only
    have shift := mul_le_mul_of_nonneg_right (entry_bound trial near valid).1 fam.nonneg
    have stable := fam.stable
    unfold carry at stable
    linarith only [stable,trial.cost,mul_le_mul_of_nonneg_left shift fam.slope]
  real := trial.real
  imag := trial.imag

/-- A family of locally measured trials generates k successive jumps,
with neither k fresh prefixes nor a hidden assumption about the true
later orbit. The cut count charges the maximum double-buffer loss per
jump, even when no ordinary batch runs between successive endpoints. -/
theorem sustained (fam : Family fmt z w ν p) (src : Source c z ν n)
    (base : Walk fmt c z w ν batch ⟨s, center 0, fam.e⟩ ordinary skipped cuts)
    (near : ‖z s‖ ≤ fam.b) (past : p ≤ s) (length : 16*batch ≤ p)
    (room : s+k*p ≤ n)
    (trials : ∀ j < k, Trial fam c (center j) (center (j+1)) (s+j*p)) :
    Walk fmt c z w ν batch ⟨s+k*p, center k, fam.e⟩ ordinary
      (skipped+k*p) (cuts+k*(2*batch)) ∧ ‖z (s+k*p)‖ ≤ fam.b := by
  induction k with
  | zero => simpa using And.intro base near
  | succ k ih =>
    simp only [Nat.succ_mul k, ← Nat.add_assoc] at room ⊢
    obtain ⟨prior,small⟩ := ih (by omega) (fun j hj => trials j (Nat.lt_succ_of_lt hj))
    have valid : ‖center k - z (s+k*p)‖ ≤ fam.e :=
      (prior.certified src (by dsimp; omega)).2.1
    let trial := trials k (Nat.lt_succ_self k)
    let jump := trial.jump (by omega) small valid
    have safe : jump.inBounds :=
      ⟨(add_le_add (entry_bound trial small valid).1 le_rfl).trans fam.inside,fam.guards⟩
    have walk := prior.skip jump safe length (le_refl (2*batch))
    have full := (walk.certified src room).1
    obtain ⟨inside,half,err⟩ := observed_square valid trial.round
      (entry_bound trial small valid).2
    have last := fam.scan.disks full (s := s+k*p) le_rfl inside
      (half.trans (by linarith [fam.positive])) err p fam.scan.positive le_rfl
    have close := norm_add_le (z p) (z (s+k*p+p)-z p)
    rw [add_sub_cancel] at close
    exact ⟨walk,close.trans ((add_le_add le_rfl last.interior).trans fam.trapped)⟩

/-- A concrete implication for the GPU counter. If there were s ordinary
steps before k completed jumps of length p, the conservative bill is
s+2Bk+extra. This charges every cut, even between chained jumps.
No claim about the arithmetic cost of the CPU fit is implicit here. -/
theorem gpu_work {gpu extra : ℕ} (length : 16*batch ≤ p)
    (account : gpu ≤ s + k*(2*batch) + extra) :
    8*gpu ≤ 8*s + k*p + 8*extra := by
  have h := Nat.mul_le_mul_left k length
  have m := Nat.mul_le_mul_left 8 account
  linarith only [h,m]

/-- A one-time prefix of p rows and a chain of k like-length blocks.
The required number of GPU steps per logical step can be made smaller
than 1/q if both the repetition count and block length grow, with
linear overhead in the number of cuts. -/
theorem factor_saving {q gpu extra overhead : ℕ}
    (many : 2*q ≤ k) (long : 2*q*(2*batch+overhead) ≤ p)
    (cost : extra ≤ k*overhead)
    (account : gpu ≤ p + k*(2*batch) + extra) :
    q*gpu ≤ (k+1)*p := by
  have a := Nat.mul_le_mul_right p many
  have b := Nat.mul_le_mul_left k long
  have e := Nat.mul_le_mul_left (2*q) cost
  have total := Nat.mul_le_mul_left (2*q) account
  linarith only [a,b,e,total,Nat.zero_le p]

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapReuse

