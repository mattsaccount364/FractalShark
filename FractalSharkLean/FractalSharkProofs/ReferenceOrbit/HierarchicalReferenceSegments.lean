module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalDeviceColumns
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The CPU can train the pieces of a return map independently. Evaluation
is ordered. Each piece accepts a disk from the preceding piece, even when
the two pieces were fitted in parallel. Only the last Horner sum adds the
stored endpoint. A shifted first piece uses the measured displacement
after an ordinary prefix. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalReference

noncomputable section
open HierarchicalReturnMap ReturnMapChain

-- The single-variable reference fitter uses the 24-bit layout.
local instance : DeviceFit.Layout := .orbit

/-- Disks are in absolute complex units. The direction of subtraction
agrees with the storage and trajectory convention in Point.valid. -/
structure MapDisk where
  value : ℂ
  error : ℝ

def MapDisk.covers (d : MapDisk) (t : ℂ) : Prop := ‖d.value-t‖ ≤ d.error

theorem MapDisk.size {d : MapDisk} {t : ℂ} (h : d.covers t) :
    ‖t‖ ≤ ‖d.value‖ + d.error := by
  simpa using HybridReturnMap.sub_ball (le_refl ‖d.value‖) h

/-- Before the first square use the ball of the unsquared state.
Its multiplication roundoff belongs in the argument error only. -/
theorem square_size {a : Point} {z : ℕ → ℂ} (prev : a.valid z) :
    ‖(z a.index)^2‖ ≤ (‖a.value‖+a.error)^2 := by
  rw [norm_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (MapDisk.size (d := ⟨a.value,a.error⟩) prev) _

def deltaAt (z : ℕ → ℂ) (a : Point) (shift j : ℕ) : ℂ :=
  if shift + j = 0 then (z a.index)^2 else z (a.index+j) - z (shift+j)

/-- The first argument is a square, or the difference of two measured
states. The latter is allowed only when the old prefix is already stored.
No precision estimate can discharge the local rounding premise. -/
inductive MapEntry (z : ℕ → ℂ) (a : Point) (input : MapDisk) : ℕ → Prop where
  | square {localError : ℝ}
      (measured : ‖a.value^2-input.value‖ ≤ localError)
      (up : (2*‖a.value‖+a.error)*a.error+localError ≤ input.error) : MapEntry z a input 0
  | shifted {k : ℕ} {base : ℂ} {radius rounding : ℝ} (pos : 0 < k)
      (stored : History z k base radius) (sub : ‖input.value-(a.value-base)‖ ≤ rounding)
      (up : a.error+radius+rounding ≤ input.error) : MapEntry z a input k

theorem MapEntry.valid {z : ℕ → ℂ} {a : Point} {input : MapDisk} {k : ℕ}
    (entry : MapEntry z a input k) (prev : a.valid z) :
    input.covers (deltaAt z a k 0) := by
  cases entry with
  | square measured up =>
    have aux := square_window prev measured
      (show ‖(z a.index)^2-(z a.index)^2‖ ≤ (0 : ℝ)+0 by simp)
    simp only [MapDisk.covers,deltaAt,Nat.add_zero,ite_true]
    rw [norm_sub_rev]
    simp only [add_zero] at aux
    exact aux.trans up
  | @shifted k base radius rounding pos stored sub up =>
    simp only [MapDisk.covers,deltaAt,Nat.add_zero,ite_eq_right pos.ne']
    have err := HybridReturnMap.sub_ball prev (nested_disk stored)
    rw [show input.value - (z a.index-z k) =
      (a.value-z a.index-(base-z k))+(input.value-(a.value-base)) by ring]
    exact (CertifiedReturnMap.add_ball err sub).trans up

/-- Extra coefficient slots are zero until activation. Increasing the
degree therefore does not change the incoming value, including at t=0.
Discarded contributions from earlier rows stay in the error accumulators. -/
theorem zero_extend {m n : ℕ} {p : ℕ → ℂ} (t : ℂ) (grow : m ≤ n)
    (zero : ∀ i, m ≤ i → i < n → p i = 0) : eval m p t = eval n p t := by
  unfold eval
  congr 1
  refine Finset.sum_subset (Finset.range_mono grow) ?_
  intro i hi hh
  simp only [Finset.mem_range,not_lt] at hi hh
  simp [scaled,zero i hh hi]

/-- Exact coefficient formulas used by the descending loop. At each power
the lower coefficients still have their incoming values. Symmetric pairs
occur twice. The highest degree used by the implementation is four in t. -/
def coefficient (H : ℂ) (p : ℕ → ℂ) (i : ℕ) : ℂ :=
  2*H*p i + match i with
    | 1 => p 0*p 0
    | 2 => 2*(p 0*p 1)
    | 3 => 2*(p 0*p 2)+p 1*p 1
    | _ => 0

/-- The four column formulas mirror FitUpdate. In particular the
middle square is never doubled, and the two equal cross terms share
one convolution. The out-of-range branch is unreachable. -/
def deviceColumns (H : DeviceFit.Pair) (p : ℕ → DeviceFit.Pair) (i : ℕ) : DeviceFit.Columns :=
  let linear := H.product (p i)
  match i with
    | 1 => linear.twice.add ((p 0).product (p 0))
    | 2 => (linear.add ((p 0).product (p 1))).twice
    | 3 => (linear.add ((p 0).product (p 2))).twice.add ((p 1).product (p 1))
    | _ => linear.twice

theorem device_convolution (H : DeviceFit.Pair) (p : ℕ → DeviceFit.Pair) {i : ℕ} (limit : i < 4) :
    (deviceColumns H p i).exact (4+2*i) (coefficient H.value (fun j => (p j).value) i) := by
  have cases : i=0 ∨ i=1 ∨ i=2 ∨ i=3 := by omega
  have linear (j : ℕ) := DeviceFit.Columns.double (H.exact (p j))
  have cross (j : ℕ) := DeviceFit.Columns.double
    (DeviceFit.Columns.sum (H.exact (p j)) ((p 0).exact (p (j-1))))
  rcases cases with rfl | rfl | rfl | rfl <;> simp only [deviceColumns,coefficient]
  · rw [add_zero,mul_assoc]; exact linear 0
  · rw [mul_assoc]; exact DeviceFit.Columns.sum (linear 1) ((p 0).exact (p 0))
  · rw [mul_assoc,← mul_add]; exact cross 2
  · rw [← add_assoc,mul_assoc,← mul_add]
    exact DeviceFit.Columns.sum (n := 8) (m := 2) (cross 3) ((p 1).exact (p 1))

theorem coefficient_step {n : ℕ} (limit : n ≤ 4) (H t : ℂ) (p : ℕ → ℂ) :
    eval n (coefficient H p) t = 2*H*eval n p t + convolution n p t true*t*t := by
  have cases : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 := by omega
  rcases cases with rfl | rfl | rfl | rfl | rfl <;>
    norm_num [eval,coefficient,convolution,scaled,Finset.sum_filter,Finset.sum_range_succ] <;> ring

/-- The device forms symmetric pairs concurrently from the old bank.
The magnitude planner instead visits all ordered pairs. Both schedules
use the same coefficient, including the undoubled center square. -/
theorem device_pairs {i : ℕ} (limit : i < 4) (H : ℂ) (p : ℕ → ℂ) :
    coefficient H p i = 2*H*p i + ∑ k ∈ Finset.range i, p k*p (i-1-k) := by
  have cases : i=0 ∨ i=1 ∨ i=2 ∨ i=3 := by omega
  rcases cases with rfl | rfl | rfl | rfl <;>
    norm_num [coefficient,Finset.sum_range_succ] <;> ring

theorem device_change {i : ℕ} (H packed : ℂ) (p : ℕ → ℂ) :
    coefficient H p i - coefficient packed p i = 2*(H-packed)*p i := by
  unfold coefficient
  ring

theorem device_size {i : ℕ} (limit : i < 4) {H : ℂ} {p : ℕ → ℂ}
    {Z : ℝ} {M : ℕ → ℝ} (base : ‖H‖ ≤ Z) (magnitudes : ∀ j ≤ i, ‖p j‖ ≤ M j) :
    ‖coefficient H p i‖ ≤ (2*Z)*M i + ∑ k ∈ Finset.range i, M k*M (i-1-k) := by
  rw [device_pairs limit]
  apply (norm_add_le _ _).trans
  apply add_le_add
  · rw [norm_mul,norm_mul]
    refine mul_le_mul ?_ (magnitudes i le_rfl) (norm_nonneg _) ?_
    · norm_num
      linarith only [base]
    · linarith only [norm_nonneg H,base]
  · refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
    intro k hk
    have lt := Finset.mem_range.mp hk
    have first := magnitudes k lt.le
    rw [norm_mul]
    exact mul_le_mul first (magnitudes _ (by omega)) (norm_nonneg _)
      ((norm_nonneg _).trans first)

/-- A cross product may use a different precision from the accumulator.
A fully omitted term is charged at its entire magnitude. A doubled term
pays twice the error and any rounding during the doubling itself. -/
inductive CoefficientTrace : ℂ → ℂ → ℝ → Prop where
  | product {a b v : ℂ} {error : ℝ} (step : ‖a*b-v‖ ≤ error) :
      CoefficientTrace (a*b) v error
  | device {a v : ℂ} {g size unit : ℝ} (h : DeviceFit.Update a v g size unit) :
      CoefficientTrace a v (8*unit+(4*g)*size)
  | omitted {a b : ℂ} {x y : ℝ} (left : ‖a‖ ≤ x) (right : ‖b‖ ≤ y) :
      CoefficientTrace (a*b) 0 (x*y)
  | twice {a v w : ℂ} {error round : ℝ} (term : CoefficientTrace a v error)
      (sum : ‖2*v-w‖ ≤ round) : CoefficientTrace (2*a) w (2*error+round)
  | add {a b u v w : ℂ} {x y round : ℝ} (left : CoefficientTrace a u x)
      (right : CoefficientTrace b v y) (sum : ‖u+v-w‖ ≤ round) :
      CoefficientTrace (a+b) w (x+(y+round))

theorem CoefficientTrace.valid {a v : ℂ} {error : ℝ} (h : CoefficientTrace a v error) :
    ‖a-v‖ ≤ error := by
  induction h with
  | product step => exact step
  | device row => exact row.error
  | omitted left right =>
    rw [sub_zero]
    exact CertifiedReturnMap.mul_ball left right
  | @twice a v w _ _ _ sum ih =>
    rw [show 2*a-w = 2*(a-v)+(2*v-w) by ring]
    exact CertifiedReturnMap.add_ball (CertifiedReturnMap.twice ih) sum
  | @add a b u v w _ _ _ _ _ sum ih jh =>
    rw [show a+b-w = (a-u)+((b-v)+(u+v-w)) by ring]
    exact CertifiedReturnMap.add_ball ih (CertifiedReturnMap.add_ball jh sum)

/-- The result for one active power, in physical complex units.
Only the width, the host magnitude estimates, and the input clipping
bounds are supplied. The exact product, signed carry, and error of
the new coefficient follow from the device arithmetic. -/
theorem device_coefficient (H : ℂ) (packed : DeviceFit.Pair) (p : ℕ → DeviceFit.Pair)
    {i : ℕ} (limit : i < 4) {g : ℝ} (M : ℕ → ℝ) {Z : ℝ}
    (xs : |(H-packed.value).re| ≤ g) (ys : |(H-packed.value).im| ≤ g)
    (norm : ‖packed.value‖ ≤ Z) (prior : ∀ j ≤ i, ‖(p j).value‖ ≤ M j)
    (e : ℤ) (n : ℕ)
    (estimate : (2*Z)*M i + ∑ k ∈ Finset.range i, M k*M (i-1-k) ≤ (2:ℝ)^(e+1)) :
    let offset := DeviceFit.top e - (↑(n+1):ℤ)
    let grid := DeviceFit.base^offset
    let result := (deviceColumns packed p i).digits offset n
    CoefficientTrace (coefficient H (fun j => (p j).value) i) result (8*grid+(4*g)*M i) ∧
      ‖result‖ ≤ ((2*Z)*M i + ∑ k ∈ Finset.range i, M k*M (i-1-k)) + 8*grid := by
  have size := device_size (p := fun j => (p j).value) limit norm prior
  obtain ⟨fold⟩ := DeviceFit.Columns.fold (device_convolution packed p limit)
    (show 4+2*i ≤ 10 by omega) e n (size.trans estimate)
  exact ⟨.device ⟨H,packed.value,(p i).value,_,xs,ys,prior i le_rfl,device_change ..,fold⟩,
    fold.next size⟩

/-- One row of a fit. Indices start at zero, so index i multiplies
t^(i+1). The policy which chooses 'active' is intentionally unconstrained
apart from the range. The arithmetic must cover every product it omits at
the selected degree, even if the degree is increased on the next row. -/
structure FitRow (H : ℂ) (p next : ℕ → ℂ) (U slope ρ : ℝ) (prev active : ℕ) where
  limit : active ≤ 4
  e : ℕ → ℝ
  grow : prev ≤ active
  zero : ∀ i, prev ≤ i → i < active → p i = 0
  size : (∑ i ∈ Finset.range prev, weight p U i) ≤ slope
  round : ∀ i < active, ∃ x, CoefficientTrace (coefficient H p i) (next i) x ∧ x ≤ e i
  charge : (∑ i ∈ Finset.range active, e i*U^i) + dropped active p U*U ≤ ρ

variable {argument basis : ℂ} {p next : ℕ → ℂ} {U slope ρ : ℝ} {prev active : ℕ}

theorem FitRow.norm (row : FitRow basis p next U slope ρ prev active)
    (inside : ‖argument‖ ≤ U) : 0 ≤ slope ∧ ‖eval prev p argument‖ ≤ slope*‖argument‖ := by
  have hu := (norm_nonneg _).trans inside
  constructor
  · refine le_trans ?_ row.size
    exact Finset.sum_nonneg fun i _ => mul_nonneg (norm_nonneg _) (pow_nonneg hu i)
  · exact (size_bound prev p inside).trans
      (mul_le_mul_of_nonneg_right row.size (norm_nonneg _))

theorem FitRow.residual (row : FitRow basis p next U slope ρ prev active)
    (inside : ‖argument‖ ≤ U) :
    ‖(2*basis+eval prev p argument)*eval prev p argument - eval active next argument‖ ≤
      ρ*‖argument‖ := by
  rw [zero_extend argument row.grow row.zero]
  refine (advance_error inside (coefficient_step row.limit basis argument p)
    (e := row.e) ?_).trans (mul_le_mul_of_nonneg_right row.charge (norm_nonneg _))
  intro i hi
  obtain ⟨_,trace,up⟩ := row.round i hi
  exact trace.valid.trans up

/-- Scalar mpf_mul calls in Advance. Each linear product uses three.
A square costs two and a cross product paired with its transpose costs
three. This counts calls, independent of width and parallel scheduling. -/
def fitProducts (n : ℕ) : ℕ :=
  ∑ i ∈ Finset.range n, (3 + 3*((i+1)/2) - i%2)

theorem fitProducts_strict : StrictMono fitProducts := by
  apply strictMono_nat_of_lt_succ
  intro n
  unfold fitProducts
  rw [Finset.sum_range_succ]
  omega

theorem fitProducts_four :
    fitProducts 1 = 3 ∧ fitProducts 2 = 8 ∧ fitProducts 3 = 14 ∧ fitProducts 4 = 22 := by
  simp [fitProducts,Finset.sum_range_succ]

/-- The production counter groups pairs by degree. It counts the
real multiplications issued by one coefficient update, including squares. -/
theorem fitProducts_counter {n : ℕ} (pos : 0 < n) (limit : n ≤ 4) :
    fitProducts n = 3*n + 2*(n/2) + 3*(((n-1)*(n-1))/4) := by
  have cases : n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 := by omega
  rcases cases with rfl | rfl | rfl | rfl <;> simp [fitProducts,Finset.sum_range_succ]

/-- Each row charges the actual active degree, independently of
the threading policy. Eight traversals amortize even a full quartic
training pass by *number of scalar products*. Different operand widths,
squares, joining, bound arithmetic and data movement affect time. -/
theorem fitting_cost (degree : ℕ → ℕ) {rows skipped : ℕ}
    (valid : ∀ i < rows, degree i ≤ 4) (nonempty : 0 < rows)
    (used : 8*rows ≤ skipped) :
    (∑ i ∈ Finset.range rows, fitProducts (degree i)) < 3*skipped := by
  have limit : (∑ i ∈ Finset.range rows, fitProducts (degree i)) ≤
      ∑ _i ∈ Finset.range rows, fitProducts 4 :=
    Finset.sum_le_sum (fun i hi => fitProducts_strict.monotone (valid _ (Finset.mem_range.mp hi)))
  rw [fitProducts_four.2.2.2,Finset.sum_const,Finset.card_range,smul_eq_mul] at limit
  omega

/-- A CPU-only fitting schedule can also break even sooner by sharing
or activating the higher powers late. These counters exclude the seed,
which loads the parameter and does not execute three products. -/
theorem view35_work :
    22 * (54518 + 19707) = (1632950 : ℕ) ∧
    891846 + 3 * (147354-1) + 22920 = 3 * (452276-1 : ℕ) ∧
    36520 = fitProducts 4 * (1661-1) := by rw [fitProducts_four.2.2.2]; decide

/-- A fit is a tape of coefficient arrays and outward bounds over one
domain. In particular, two consecutive rows must share the same array.
No input or endpoint of a particular traversal occurs in this structure. -/
structure Training (domain : ℝ) where
  rows : ℕ
  s : ℕ → ℂ
  h : ℕ → ℂ
  coeff : ℕ → ℕ → ℂ
  z : ℕ → ℝ
  slope : ℕ → ℝ
  scaled : ℕ → ℝ
  floor : ℕ → ℝ
  ε : ℕ → ℝ
  σ : ℕ → ℝ
  ρ : ℕ → ℝ
  size : ∀ i < rows, ‖s i‖ ≤ z i
  terms : ℕ → ℕ
  row : ∀ i, i < rows → FitRow (h i) (coeff i) (coeff (i+1)) domain (slope i) (ρ i)
    (terms i) (terms (i+1))
  positive : ∀ i ≤ rows, 0 ≤ scaled i
  base : ∀ i < rows, ‖s i-h i‖ ≤ ε i
  scaledUp : ∀ i < rows, (2*(z i+floor i)+(2*slope i+scaled i)*domain)*scaled i +
      2*(ε i+floor i)*slope i+ρ i ≤ scaled (i+1)
  floorUp : ∀ i < rows, (2*z i+floor i)*floor i+σ i ≤ floor (i+1)

variable {t result : ℂ} {domain : ℝ}

def Training.atInput (fit : Training domain) (u : ℂ) (i : ℕ) : ℂ :=
  eval (fit.terms i) (fit.coeff i) u

/-- Instantiating a trained piece requires the entering difference and
a finite-width recurrence bound for this traversal of the old base. -/
structure Scan (t result : ℂ) (domain : ℝ) extends Training domain where
  d : ℕ → ℂ
  initial : ‖d 0-toTraining.atInput t 0‖ ≤ scaled 0 * ‖t‖ + floor 0
  noise : ∀ i < rows, ‖d (i+1)-(2*s i+d i)*d i‖ ≤ σ i
  last : d rows = result

theorem Scan.valid (h : Scan t result domain) (inside : ‖t‖ ≤ domain) :
    ∀ i ≤ h.rows, ‖h.d i-h.atInput t i‖ ≤ h.scaled i*‖t‖+h.floor i :=
  trained inside h.s h.h h.d (h.atInput t) h.z h.slope h.scaled h.floor h.ε h.σ h.ρ
    h.initial h.size (fun i hi => (h.row i hi).norm inside)
    (fun i hi => h.positive i hi.le) h.base h.noise
    (fun i hi => (h.row i hi).residual inside) h.scaledUp h.floorUp

theorem Scan.interior (h : Scan t result domain) (inside : ‖t‖ ≤ domain)
    {i : ℕ} (hi : i < h.rows) :
    ‖h.d i‖ ≤ (h.slope i+h.scaled i)*domain + h.floor i :=
  variation inside ((h.row _ hi).norm inside).1 (h.positive _ hi.le)
    ((h.row _ hi).norm inside).2 (h.valid inside i hi.le)

/-- A shorter map can adopt a piece of a longer one. The proof reuses
the very same coefficients, past states and row error bounds. Only the
input, new displacement and recurrence premise change. The new input
may be unrelated to the old one, but must lie in the fitted disk. -/
theorem Training.reuse (fit : Training domain) (u : ℂ) (d : ℕ → ℂ)
    (inside : ‖u‖ ≤ domain)
    (initial : ‖d 0-fit.atInput u 0‖ ≤ fit.scaled 0*‖u‖+fit.floor 0)
    (noise : ∀ i < fit.rows, ‖d (i+1)-(2*fit.s i+d i)*d i‖ ≤ fit.σ i) :
    (∀ i < fit.rows, ‖d i‖ ≤ (fit.slope i+fit.scaled i)*domain + fit.floor i) ∧
    ‖d fit.rows-fit.atInput u fit.rows‖ ≤ fit.scaled fit.rows*‖u‖+fit.floor fit.rows := by
  let run : Scan u (d fit.rows) domain := ⟨fit,d,initial,noise,rfl⟩
  exact ⟨fun _ hi => run.interior inside hi, run.valid inside _ le_rfl⟩

/-- The measured argument may be different from the ideal argument.
The runtime tracks a tighter input norm than the whole fitted domain. -/
structure Piece (t result : ℂ) (input output : MapDisk) (base : ℂ) (baseError : ℝ) where
  domain : ℝ
  size : ℝ
  measured : input.covers t → ‖t‖ ≤ size
  inside : size ≤ domain
  scan : Scan t result domain
  degree : ℕ
  ideal : ℕ → ℂ
  computed : ℕ → ℂ
  constant : ℕ → ℂ
  E : ℕ → ℝ
  localError : ℕ → ℝ
  head : ‖ideal 0-computed 0‖ ≤ E 0
  step : ∀ i < degree, ideal (i+1) = ideal i * t + constant i
  rounded : ∀ i < degree, ‖computed i*input.value+constant i-computed (i+1)‖ ≤ localError i
  up : ∀ i < degree, E i*size+‖computed i‖*input.error+localError i ≤ E (i+1)
  polynomial : ideal degree = base+scan.atInput t scan.rows
  emitted : computed degree = output.value
  charged : baseError+(E degree+(scan.scaled scan.rows*size+scan.floor scan.rows)) ≤ output.error

theorem Piece.valid {input output : MapDisk} {base actual : ℂ} {baseError : ℝ}
    (h : Piece t result input output base baseError) (prev : input.covers t)
    (stored : ‖base-actual‖ ≤ baseError) : output.covers (actual+result) := by
  have size := h.measured prev
  have fit := h.scan.valid (size.trans h.inside) h.scan.rows le_rfl
  rw [h.scan.last] at fit
  have dist : ‖t-input.value‖ ≤ input.error := by rw [norm_sub_rev]; exact prev
  have value := horner size dist h.ideal h.computed h.constant h.E h.localError h.degree
    h.head h.step h.rounded h.up _ le_rfl
  rw [h.polynomial,h.emitted] at value
  exact (endpoint stored fit value).trans ((add_le_add le_rfl
    (add_le_add le_rfl (add_le_add (mul_le_mul_of_nonneg_left size
      (h.scan.positive _ le_rfl)) le_rfl))).trans h.charged)

/-- Independent fits give a chain of dependent evaluations. A join
passes the difference directly. Only the last piece adds the base and
its uncertainty. The partition can be arbitrarily uneven. -/
inductive Pieces (d : ℕ → ℂ) (base : ℂ) (baseError : ℝ) :
    ℕ → MapDisk → ℕ → MapDisk → Prop where
  | last {i j : ℕ} {x y : MapDisk} (positive : i < j)
      (part : Piece (d i) (d j) x y base baseError) : Pieces d base baseError i x j y
  | join {i j k : ℕ} {x y z : MapDisk} (positive : i < j)
      (part : Piece (d i) (d j) x y 0 0)
      (rest : Pieces d base baseError j y k z) : Pieces d base baseError i x k z

theorem Pieces.valid {d : ℕ → ℂ} {base actual : ℂ} {baseError : ℝ}
    {i j : ℕ} {x y : MapDisk} (chain : Pieces d base baseError i x j y)
    (stored : ‖base-actual‖ ≤ baseError) (start : x.covers (d i)) :
    y.covers (actual+d j) := by
  induction chain with
  | last _ part => exact part.valid start stored
  | join _ part _ ih =>
    apply ih
    simpa using part.valid start (actual := 0) (by simp)

/-- For a protected prefix of length k the caller has already emitted
k ordinary rows. Only 'length' new rows remain. Earlier history may
itself consist of mapped rows. -/
structure Fit (z : ℕ → ℂ) (a b : Point) where
  shift : ℕ
  length : ℕ
  positive : 0 < length
  past : shift + length ≤ a.index
  next : b.index = a.index+length
  base : ℂ
  radius : ℝ
  stored : History z (shift+length) base radius
  input : MapDisk
  entry : MapEntry z a input shift
  evaluated : Pieces (deltaAt z a shift) base radius 0 input length ⟨b.value,b.error⟩

theorem Fit.sound {a b : Point} {z : ℕ → ℂ} (fit : Fit z a b) (prev : a.valid z) :
    b.valid z := by
  have bound := fit.evaluated.valid (nested_disk fit.stored) (fit.entry.valid prev)
  have positive : fit.shift+fit.length ≠ 0 := by have := fit.positive; omega
  rw [deltaAt,ite_eq_right positive] at bound
  simpa [Point.valid,MapDisk.covers,fit.next] using bound

/-- Segments partition the old rows into disjoint half-open intervals.
The first pass touches metadata only. Commuting the independent writes
justifies any training order. Joining the workers and keeping the mapped
storage fixed while they run are implementation obligations. -/
theorem segment_disjoint {i j k : ℕ} (left : i < k) (right : k ≤ j) : i ≠ j := by omega

theorem segment_writes {α : Type} (history : ℕ → α)
    (left right : ℕ → α → α) (k i : ℕ) :
    (if i < k then left i (if k ≤ i then right i (history i) else history i)
     else if k ≤ i then right i (history i) else history i) =
    (if k ≤ i then right i (if i < k then left i (history i) else history i)
     else if i < k then left i (history i) else history i) := by
  by_cases h : i < k
  · simp [h,not_le.mpr h]
  · simp [h]

/-- A shifted fit [k,p) lends its already trained [k,q) to a shorter
map starting at 1. Count training rows, excluding endpoint evaluation.
The old interval is charged once even when many traversals use it. -/
theorem shared_rows {k q r : ℕ} (start : 1 ≤ k) (cut : k < q) (shorter : q ≤ r) :
    (q-k)+(r-q) = r-k ∧ (r-k)+(q-1) = (r-k)+(k-1)+(q-k) ∧
    (r-k)+(k-1) < (r-k)+(q-1) := by omega

/-- View 35 regression at 4,928 bits. Six shifted traversals and two
shorter fits count eight endpoints. These are logical work identities
for the recorded schedule, not assertions about runtime or all inputs. -/
theorem view35_counts :
    6 * (52859 - 6720) + 26427 + 1661 = (304922 : ℕ) ∧
    147354 + 304914 + 8 = (452276 : ℕ) ∧
    3 * (304914 + 8) > 2 * (452276 : ℕ) ∧
    (52859-6720)+(6720-1)+(1661-1) = (54518 : ℕ) ∧
    26427-6720 = (19707 : ℕ) := by decide

end
end FractalSharkProofs.ReferenceOrbit.HierarchicalReference
