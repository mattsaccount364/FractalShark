module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapNodes
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! # A finite sequence of near returns from one scanned prefix

A repeated visit need not map a disk into itself. Projecting its radius
one return at a time gives a finite horizon even when the radii grow.
Interior words can retain a smaller reserve at their new positions.
Neither fact supplies high-precision interpolation observations. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapPassages
noncomputable section

open HierarchicalReturnMap InterpolatedReturnMap ReturnMapGeometry

/-- Spare radius at the current occurrence of a word. It covers both
the component's error after one more displacement and the magnitude
used to scan a longer prefix. The source of the word can itself be a copy. -/
def Spare (fmt : SampleConversion.Format) (x m w : ℝ) : Prop :=
  ∀ y : ℝ, |x-y| ≤ m →
    |w-y| < spacing fmt y ∧
    |y| ≤ |w| + 2 * (2:ℝ)^(SampleConversion.exponent w-digits fmt)

variable {fmt : SampleConversion.Format} {x y w m b : ℝ}

/-- Both native prefix checks establish a transferable margin. The
positive reserve rules out publication by the exact-zero shortcut. -/
theorem spare_of_reserved (ready : Reserved fmt x m w) (pos : 0 < m) :
    Spare fmt x m w := by
  intro y moved
  refine ⟨ready.shift moved, ?_⟩
  cases ready with
  | @general g E current gate =>
    cases gate with
    | zero _ he _ => linarith only [current, pos, he, abs_nonneg (g-x)]
    | finite h =>
      have lower : (2:ℝ)^(h.safeExponent-1) ≤ |g| :=
        (zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2)
          (sub_le_sub_right h.small (1:ℤ))).trans h.lower
      have d := (abs_add_le (g-x) (x-y)).trans (add_le_add current moved)
      rw [sub_add_sub_cancel] at d
      exact InterpolatedReturnMap.upper lower h.distance d
  | @window g E origin current gate margin =>
    have unit : 0 < (2:ℝ)^(gate.e-digits fmt) := by positivity
    have tri := abs_add_le (origin-x) (x-y)
    rw [sub_add_sub_cancel] at tri
    have d := (abs_add_le (g-origin) (origin-y)).trans
      (add_le_add current (tri.trans (add_le_add le_rfl moved)))
    rw [sub_add_sub_cancel] at d
    have lower : (2:ℝ)^(gate.e-1) ≤ |g| := by
      have lowerTri := abs_add_le (w-g) g
      rw [sub_add_cancel] at lowerTri
      linarith only [lowerTri, gate.interior, prefix_distance gate, unit]
    apply InterpolatedReturnMap.upper lower _ d
    linarith only [prefix_distance gate, gate.small, margin, unit]

/-- A copy spends only its own displacement. The conclusion has the
same type as the premise, so the rule can be applied at arbitrary depth. -/
theorem Spare.move (src : Spare fmt x m w) (pay : |x-y| + b ≤ m) :
    Spare fmt y b w := by
  intro z d
  have tri := abs_add_le (x-y) (y-z)
  rw [sub_add_sub_cancel] at tri
  exact src z (tri.trans ((add_le_add le_rfl d).trans pay))

/-- A nonnegative residual reserve, including zero, suffices to deliver
the current component and to bound its magnitude for a future scan. -/
theorem Spare.publish (src : Spare fmt x m w) (balance : 0 ≤ m) :
    |w-x| < spacing fmt x ∧
    |x| ≤ |w| + 2 * (2:ℝ)^(SampleConversion.exponent w-digits fmt) :=
  src x (by simpa using balance)

variable {c : ℂ} {z : ℕ → ℂ} {P : Profile} {R ν r : ℝ} {n s p : ℕ}

/-- Reuse a word inside a checked return and keep the remaining margin
for the next enclosing block. Its endpoint is still checked independently. -/
theorem promote_interior {j : ℕ} {word : ℂ}
    (scan : Scanned P z R ν p) (run : Trace c z ν n)
    (room : s+p ≤ n) (near : ‖z s‖ ≤ r) (inside : r^2 ≤ R)
    (pos : 1 ≤ j) (interior : j < p)
    (real : Spare fmt (z j).re m word.re) (imag : Spare fmt (z j).im m word.im)
    (budget : P.variation j + b ≤ m) :
    Spare fmt (z (s+j)).re b word.re ∧ Spare fmt (z (s+j)).im b word.im := by
  have step := scan.visit run room near inside j pos interior.le
  rw [norm_sub_rev] at step
  exact ⟨real.move ((add_le_add_left (by simpa using (Complex.abs_re_le_norm _).trans step) b).trans
      budget),
    imag.move ((add_le_add_left (by simpa using (Complex.abs_im_le_norm _).trans step) b).trans
      budget)⟩

/-- A single upper gain sequence covers every starting square up to R.
The unit lower bound permits charging one local noise unit per row
before multiplication by the entire gain. The headroom is checked
only at interior indices. At the endpoint the displacement may be large. -/
structure Passage (z : ℕ → ℂ) (ν R : ℝ) (p : ℕ) (A margin : ℕ → ℝ) : Prop where
  positive : 0 < p
  unit : ∀ j, 1 ≤ j → j ≤ p → 1 ≤ A j
  factor : ∀ j, 1 ≤ j → j < p → 2 * (‖z j‖ + margin j) * A j ≤ A (j+1)
  fits : ∀ j, 1 ≤ j → j < p → A j * (R + 2 * p * ν) ≤ margin j

variable {A margin : ℕ → ℝ}

/-- A profile for the chosen squared entrance radius u. The two finite
trajectories contribute two local errors to displacement. The analytic
coordinate transport has just one finite trajectory. -/
def profile (z : ℕ → ℂ) (ν u : ℝ) (A : ℕ → ℝ) : Profile where
  upper j := ‖z j‖
  variation j := A j * (u + 2 * j * ν)
  slope := A
  floor j := A j * (j * ν)

theorem Passage.scan (table : Passage z ν R p A margin) (noise : 0 ≤ ν)
    {u : ℝ} (lo : 0 ≤ u) (hi : u ≤ R) :
    Scanned (profile z ν u A) z u ν p := by
  have first := table.unit 1 le_rfl table.positive
  have factors (j : ℕ) (hj : 1 ≤ j) (jp : j < p) :
      0 ≤ A j * (u + 2*j*ν) ∧ A j * (u + 2*j*ν) ≤ margin j ∧
      2 * (‖z j‖ + A j * (u + 2*j*ν)) * A j ≤ A (j+1) := by
    have aj : 0 ≤ A j := zero_le_one.trans (table.unit j hj jp.le)
    have jp' : (j:ℝ) ≤ p := by exact_mod_cast jp.le
    have fit := (mul_le_mul_of_nonneg_left
      (add_le_add hi (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left jp'
        (by norm_num : (0:ℝ) ≤ 2)) noise)) aj).trans (table.fits j hj jp)
    exact ⟨by positivity, fit, (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (add_le_add le_rfl fit) (by norm_num : (0:ℝ) ≤ 2)) aj).trans
      (table.factor j hj jp)⟩
  refine ⟨table.positive, ?_, first, ?_, fun _ _ _ => le_rfl, ?_, ?_, ?_⟩
  · simp only [profile, Nat.cast_one, mul_one]
    exact le_mul_of_one_le_left (by positivity) first
  · simp only [profile, Nat.cast_one, one_mul]
    exact le_mul_of_one_le_left noise first
  · intro j hj jp
    obtain ⟨_, _, factor⟩ := factors j hj jp
    have cost := mul_le_mul_of_nonneg_right factor (show 0 ≤ u + 2*j*ν by positivity)
    have add := mul_le_mul_of_nonneg_right (table.unit (j+1) (by omega) jp)
      (show 0 ≤ 2 * ν by positivity)
    simp only [profile, Nat.cast_add, Nat.cast_one]
    linarith only [cost, add, sq_nonneg (A j * (u + 2*j*ν))]
  · exact fun j hj jp => (factors j hj jp).2.2
  · intro j hj jp
    have cost := mul_le_mul_of_nonneg_right (factors j hj jp).2.2 (show 0 ≤ j*ν by positivity)
    have add := mul_le_mul_of_nonneg_right (table.unit (j+1) (by omega) jp) noise
    simp only [profile, Nat.cast_add, Nat.cast_one]
    linarith only [cost, add]

/-- At an eligible entrance the upper bound on the endpoint is
quadratic in the actual return radius, independently of the disk
used for the interior scan. -/
theorem Passage.return_bound (table : Passage z ν R p A margin)
    (run : Trace c z ν n) (room : s+p ≤ n) (small : ‖z s‖ ^ 2 ≤ R) :
    ‖z (s+p)‖ ≤ ‖z p‖ + A p * (2 * p * ν) + A p * ‖z s‖ ^ 2 := by
  have scan := table.scan run.nonneg (sq_nonneg _) small
  have d := scan.visit run room le_rfl le_rfl p table.positive le_rfl
  have t := norm_add_le (z (s+p) - z p) (z p)
  rw [sub_add_cancel] at t
  exact t.trans ((add_le_add d le_rfl).trans_eq (by simp only [profile]; ring))

/-- Lower bound in bits on the depth of the (i+1)st return. Index zero
is the measured end of the first passage. One bit pays for the sum of
two positive terms. A negative bound is legal but usually unhelpful. -/
def depth (start gain : ℤ) : ℕ → ℤ
  | 0 => start
  | i+1 => min start (2 * depth start gain i - gain) - 1

theorem depth_step (start gain : ℤ) (i : ℕ) :
    (2:ℝ)^(-start) + 2^gain * (2^(-depth start gain i))^2 ≤
      2^(-depth start gain (i+1)) := by
  let e := -min start (2 * depth start gain i - gain)
  have a : (2:ℝ)^(-start) ≤ 2^e :=
    zpow_le_zpow_right₀ (by norm_num) (neg_le_neg (min_le_left _ _))
  have b : (2:ℝ)^gain * (2^(-depth start gain i))^2 ≤ 2^e := by
    rw [pow_two, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0),
      ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
    exact zpow_le_zpow_right₀ (by norm_num) (by unfold e; omega)
  refine (add_le_add a b).trans_eq ?_
  rw [show -depth start gain (i+1) = e+1 by rw [depth]; unfold e; omega,
    zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), zpow_one]
  ring

/-- A decreasing finite list of entrance depths suffices. Neither a
period-p center nor a trapping disk is assumed. -/
theorem Passage.returns {start gain : ℤ} {last : ℕ}
    (table : Passage z ν R p A margin) (run : Trace c z ν n)
    (base : ‖z p‖ + A p * (2 * p * ν) ≤ (2:ℝ)^(-start))
    (growth : A p ≤ (2:ℝ)^gain)
    (admit : ∀ i < last, ((2:ℝ)^(-depth start gain i))^2 ≤ R) :
    ∀ k ≤ last, (k+1)*p ≤ n → ‖z ((k+1)*p)‖ ≤ (2:ℝ)^(-depth start gain k) := by
  have ap : 0 ≤ A p := zero_le_one.trans (table.unit p table.positive le_rfl)
  have noise := run.nonneg
  intro k
  induction k with
  | zero =>
    intro _ _
    rw [depth, zero_add, one_mul]
    exact (le_add_of_nonneg_right (by positivity)).trans base
  | succ k ih =>
    intro hk room
    rw [Nat.succ_mul (k+1)] at room ⊢
    have prev := ih (by omega) (by omega)
    have square := pow_le_pow_left₀ (norm_nonneg _) prev 2
    have step := table.return_bound run room (square.trans (admit k hk))
    exact step.trans ((add_le_add base (mul_le_mul growth square (sq_nonneg _)
      (by positivity))).trans (depth_step start gain k))

/-- A small sequence of entrance radii suffices for the whole interior
of every complete return. This is a geometric statement before the word
reserve and authorization to publish a continuation are checked. -/
theorem Passage.interiors {start gain : ℤ} {last : ℕ}
    (table : Passage z ν R p A margin) (run : Trace c z ν n)
    (base : ‖z p‖ + A p * (2 * p * ν) ≤ (2:ℝ)^(-start))
    (growth : A p ≤ (2:ℝ)^gain)
    (admit : ∀ i < last, ((2:ℝ)^(-depth start gain i))^2 ≤ R)
    (k : ℕ) (hk : k < last) (room : (k+1)*p+p ≤ n) :
    ∀ j, 1 ≤ j → j < p → ‖z ((k+1)*p+j) - z j‖ ≤ margin j := by
  have near := table.returns run base growth admit k hk.le (by omega)
  have posR := (sq_nonneg _).trans (admit k hk)
  have scan := table.scan run.nonneg posR le_rfl
  intro j one jp
  have aj : 0 ≤ A j := zero_le_one.trans (table.unit j one jp.le)
  have le : (j:ℝ) ≤ p := by exact_mod_cast jp.le
  exact (scan.visit run room near (admit k hk) j one jp.le).trans
    ((mul_le_mul_of_nonneg_left (add_le_add le_rfl (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left le (by norm_num : (0:ℝ) ≤ 2)) run.nonneg)) aj).trans
      (table.fits j one jp))

/-- Lift smaller returns seen on a zoom path into every complete
passage of the longer return. Each center has its own sensitivity and
travel allowance. No period is required to divide a larger one. -/
theorem Passage.nested_centers {start gain : ℤ} {last : ℕ}
    (table : Passage z ν R p A margin) (path centers : ℕ → ℂ)
    (length : ℕ → ℕ) (radius : ℕ → ℝ) (level : ℕ)
    (run : Trace (path level) z ν n)
    (periods : ∀ i ≤ level, 1 ≤ length i ∧ length i < p ∧ orbit (centers i) (length i) = 0)
    (budget : ∀ i ≤ level,
      let d := travel path i (level-i) + ‖path i - centers i‖
      min (displacement (centers i) d ν (length i))
        (‖exactDerivative (centers i) (length i)‖ * d +
          nonlinear (centers i) d ν (length i)) ≤ radius i)
    (base : ‖z p‖ + A p * (2 * p * ν) ≤ (2:ℝ)^(-start))
    (growth : A p ≤ (2:ℝ)^gain)
    (admit : ∀ i < last, ((2:ℝ)^(-depth start gain i))^2 ≤ R)
    (k : ℕ) (hk : k < last) (room : (k+1)*p+p ≤ n) :
    ∀ i ≤ level, ‖z ((k+1)*p+length i)‖ ≤ radius i + margin (length i) := by
  have initialVisits := several_returns path centers length radius level run (by
    intro i hi
    obtain ⟨_, lt, center⟩ := periods i hi
    exact ⟨by omega, center⟩) budget
  intro i hi
  obtain ⟨pos, lt, _⟩ := periods i hi
  have d := table.interiors run base growth admit k hk room (length i) pos lt
  have tri := norm_add_le (z (length i)) (z ((k+1)*p+length i) - z (length i))
  rw [add_sub_cancel] at tri
  exact tri.trans (add_le_add (initialVisits i hi) d)

/-- Analytic opportunity at the longer length. The target and the
fixed input squares are in a small cluster about zero. This estimate
uses the analytic map. Measurement, conditioning, finite transfer and
rounded evaluation still require their independent checks. -/
theorem Passage.cluster {xs : Finset ℂ} {t : ℂ} {b : ℕ}
    (table : Passage z ν R p A margin) (run : Trace c z ν n) (available : p ≤ n)
    (pos : 0 < R) (cluster : 4 * r * (2:ℝ)^b ≤ R)
    (inputs : ∀ i ∈ xs, ‖i‖ ≤ r) (used : xs.Nonempty) (target : ‖t‖ ≤ r) :
    ‖block c t p - interpolate xs (fun x => block c x p) t‖ ≤
      A p * (R + 2 * p * ν) / (2:ℝ)^(xs.card * b) := by
  have nr := (norm_nonneg _).trans target
  have size := (le_mul_of_one_le_right (show 0 ≤ 4 * r by positivity)
    (one_le_pow₀ (by norm_num : (1:ℝ) ≤ 2) (n := b))).trans cluster
  have scan := table.scan run.nonneg pos.le le_rfl
  have atZero : ‖z 0 * z 0‖ ≤ R := by simpa [run.start] using pos.le
  have disk := scan.disks run (s := 0) (t := z 0*z 0) (e := 0) (by omega)
    atZero atZero (by simp) p table.positive le_rfl
  have dist (i : ℂ) (hi : i ∈ xs) : 2 * ‖t-i‖ * (2:ℝ)^b ≤ R := by
    have d := (norm_sub_le t i).trans (add_le_add target (inputs i hi))
    exact (mul_le_mul_of_nonneg_right (by linarith only [d] : 2 * ‖t-i‖ ≤ 4*r)
      (by positivity)).trans cluster
  have approx := ReturnMapNodes.uniform_bits (s := xs) b pos (show ‖t‖ ≤ R by linarith only [nr,target,size])
    (fun i hi => by linarith only [inputs i hi, size, nr]) dist disk.expression
  rw [centered used _ _ (z p), ← sub_sub]
  exact approx

/-- If every interior stays outside the entrance disk even after
displacement, any two usable entrances are separated by at least p
steps. The earlier entrance must leave room for a full passage. -/
theorem Passage.spacing (table : Passage z ν R p A margin) (run : Trace c z ν n)
    (inside : r^2 ≤ R) (outside : ∀ j, 1 ≤ j → j < p → r + margin j < ‖z j‖)
    {i j : ℕ} (left : ‖z i‖ ≤ r) (right : ‖z j‖ ≤ r)
    (later : i < j) (room : i+p ≤ n) : i+p ≤ j := by
  by_contra! short
  have pos : 1 ≤ j-i := by omega
  have last : j-i < p := by omega
  have scan := table.scan run.nonneg (sq_nonneg r) inside
  have d := scan.visit run room left le_rfl (j-i) pos last.le
  rw [Nat.add_sub_of_le later.le,norm_sub_rev] at d
  have le : ((j-i:ℕ):ℝ) ≤ p := by exact_mod_cast last.le
  have aj : 0 ≤ A (j-i) := zero_le_one.trans (table.unit _ pos last.le)
  have near := d.trans ((mul_le_mul_of_nonneg_left (add_le_add inside
    (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left le
      (by norm_num : (0:ℝ) ≤ 2)) run.nonneg)) aj).trans (table.fits _ pos last))
  have tri := norm_add_le (z j) (z (j-i) - z j)
  rw [add_sub_cancel] at tri
  exact (not_lt.mpr (tri.trans (add_le_add right near))) (outside _ pos last)

/-- If each passage tracks the same interior to its stated accuracy,
every entrance before the current target lies on the passage grid.
The admissible radius here need not be the radius used for the scan:
interior exclusion depends on the actual displacement, not on the
maximum size of an input the selector would consider. -/
theorem visit_grid {k : ℕ} (positive : 0 < p)
    (copies : ∀ i < k, ∀ j, 1 ≤ j → j < p → ‖z (i*p+j) - z j‖ ≤ margin j)
    (away : ∀ j, 1 ≤ j → j < p → r + margin j < ‖z j‖)
    (before : s < k*p) (visit : ‖z s‖ ≤ r) :
    ∃ i < k, s = i*p := by
  have earlier := (Nat.div_lt_iff_lt_mul positive).mpr before
  have decompose : s/p*p + s%p = s := by
    rw [Nat.mul_comm, Nat.add_comm, Nat.mod_add_div]
  refine ⟨s/p, earlier, ?_⟩
  by_cases aligned : s%p = 0
  · omega
  have positiveOffset : 1 ≤ s%p := Nat.pos_of_ne_zero aligned
  have interior := Nat.mod_lt s positive
  have near := copies (s/p) earlier (s%p) positiveOffset interior
  rw [decompose, norm_sub_rev] at near
  have tri := norm_add_le (z s) (z (s%p) - z s)
  rw [add_sub_cancel] at tri
  exact False.elim ((not_lt.mpr (tri.trans (add_le_add visit near)))
    (away _ positiveOffset interior))

/-- Ordered distinct entrances consist of zero, k historical inputs,
and the target at k+1. The final application also needs room for p
steps. This limits the order of a new long map even with unlimited
retention. A repeated word by itself is never an extra observation. -/
theorem Passage.history_room (table : Passage z ν R p A margin) (run : Trace c z ν n)
    (inside : r^2 ≤ R) (outside : ∀ j, 1 ≤ j → j < p → r + margin j < ‖z j‖)
    (k : ℕ) (start : ℕ → ℕ) (visits : ∀ i ≤ k+1, ‖z (start i)‖ ≤ r)
    (ordered : ∀ i ≤ k, start i < start (i+1))
    (room : ∀ i ≤ k+1, start i+p ≤ n) : (k+2)*p ≤ n := by
  have sep (i : ℕ) (hi : i ≤ k+1) : i*p ≤ start i := by
    induction i with
    | zero => simp
    | succ i prev =>
      rw [Nat.succ_mul]
      exact (Nat.add_le_add_right (prev (by omega)) _).trans
        (table.spacing run inside outside (visits i (by omega)) (visits (i+1) hi)
          (ordered i (by omega)) (room i (by omega)))
  rw [Nat.succ_mul (k+1)]
  exact (Nat.add_le_add_right (sep (k+1) le_rfl) _).trans (room (k+1) le_rfl)

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapPassages
