module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalReferenceArithmetic
public import FractalSharkProofs.MPIRLimbBounds
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Rejoining a finite trajectory after a small return. The witness
uses the unsigned bits of the product before adding the parameter.
Both signs use truncation toward zero. The two squares and the fused
operation need not have the same alignment or the same result. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalReference
noncomputable section
open ReturnMapChain

/-- The extracted chunk is neither all zeroes nor all ones. 'fine'
is the weight at the low end of the inspected window. The unit is
the selected MPIR alignment, or a finer common GPU alignment. -/
structure Cell (center error unit : ℝ) where
  fine : ℝ
  width : ℕ
  chunk : ℕ
  index : ℕ
  tail : ℝ
  low : 0 < chunk
  high : chunk + 1 < 2^width
  quantum : 0 < fine
  grid : unit = (↑(2^width : ℕ) : ℝ)*fine
  small : error < fine
  remainder : 0 ≤ tail ∧ tail < fine
  value : |center| = (index:ℝ)*unit + (chunk:ℝ)*fine + tail

variable {center E unit : ℝ}

/-- The bit test used by InsideCell. Reading a contiguous window of
the unsigned significand gives exactly the low 'width' bits of the
integer quotient at the finer scale. A mixed chunk supplies both
margins, even if the low chunk crosses a limb boundary. -/
theorem cell_of_bits {fine tail : ℝ} (width digits : ℕ) (pos : 0 < fine)
    (margin : E < fine) (rest : 0 ≤ tail ∧ tail < fine)
    (value : |center| = digits*fine + tail)
    (one : digits%(2^width) ≠ 0) (zero : digits%(2^width) ≠ (2^width)-1) :
    Nonempty (Cell center E (↑(2^width:ℕ)*fine)) := by
  have small := Nat.mod_lt digits (show 0 < 2^width from pow_pos (by decide) _)
  refine ⟨⟨fine,width,digits%2^width,digits/2^width,tail,by omega,by omega,
    pos,rfl,margin,rest,?_⟩⟩
  have parts := congrArg (Nat.cast : ℕ → ℝ) (Nat.mod_add_div digits (2^width))
  rw [Nat.cast_add,Nat.cast_mul] at parts
  rw [value,← parts]
  ring

theorem Cell.inside (w : Cell center E unit) {a : ℝ} (close : |a-center| ≤ E) :
    (a < 0 ↔ center < 0) ∧ ⌊|a|/unit⌋ = (w.index:ℤ) := by
  have pos : 0 < unit := by rw [w.grid]; have := w.quantum; positivity
  have left : w.fine ≤ w.chunk*w.fine :=
    le_mul_of_one_le_left w.quantum.le (by exact_mod_cast w.low)
  have count : (w.chunk:ℝ) + 2 ≤ ↑(2^w.width : ℕ) := by
    exact_mod_cast (show w.chunk + 2 ≤ 2 ^ w.width by have := w.high; omega)
  have right := mul_le_mul_of_nonneg_right count w.quantum.le
  rw [← w.grid] at right
  have start : 0 ≤ (w.index:ℝ)*unit := mul_nonneg (by positivity) pos.le
  have gap : E < |center| := by linarith only [w.small,start,w.value,left,w.remainder.1]
  have absClose := abs_le.mp ((abs_abs_sub_abs_le a center).trans close)
  constructor
  · rcases le_or_gt 0 center with h | h
    · rw [abs_of_nonneg h] at gap
      have : 0 < a := by linarith only [(abs_le.mp close).1,gap]
      exact iff_of_false this.not_gt h.not_gt
    · rw [abs_of_neg h] at gap
      exact iff_of_true (by linarith only [(abs_le.mp close).2,gap]) h
  · apply Int.floor_eq_iff.mpr
    rw [le_div_iff₀ pos,div_lt_iff₀ pos,Int.cast_natCast]
    constructor
    · linarith only [w.value,w.small,absClose.1,left,w.remainder.1]
    · linarith only [w.value,w.small,absClose.2,right,w.remainder.2]

theorem Cell.same (w : Cell center E unit) {a b : ℝ}
    (ha : |a-center| ≤ E) (hb : |b-center| ≤ E) :
    MPIR.truncate a unit = MPIR.truncate b unit := by
  obtain ⟨sa,fa⟩ := w.inside ha
  obtain ⟨sb,fb⟩ := w.inside hb
  simp only [MPIR.truncate,fa,fb,sa,sb]

/-- The open guard excludes every grid line. This stronger statement
also handles products of the opposite sign to the fused addend. -/
theorem Cell.clear (w : Cell center E unit) (n : ℤ) :
    E < |center - n*unit| := by
  by_contra! hit
  rw [abs_sub_comm] at hit
  have pos : 0 < unit := by rw [w.grid]; have := w.quantum; positivity
  have eq := (w.inside hit).2
  rw [abs_mul,abs_of_pos pos,mul_div_cancel_right₀ _ pos.ne',← Int.cast_abs,Int.floor_intCast] at eq
  have left : w.fine ≤ w.chunk*w.fine :=
    le_mul_of_one_le_left w.quantum.le (by exact_mod_cast w.low)
  have lower := (abs_le.mp ((abs_abs_sub_abs_le ((n:ℝ)*unit) center).trans hit)).1
  rw [abs_mul,abs_of_pos pos,← Int.cast_abs,eq,Int.cast_natCast] at lower
  linarith only [w.small,w.remainder.1,left,lower,w.value]

/-- A fixed aligned addend shifts both products by an integer number
of cells. Every integer threshold, including a binade edge, therefore
gives the same comparison on both signed sums. -/
theorem Cell.compare (w : Cell center E unit) {a b c : ℝ}
    (ha : |a-center| ≤ E) (hb : |b-center| ≤ E) (k : ℤ) (hc : c = k*unit) (n : ℤ) :
    (a+c < n*unit ↔ b+c < n*unit) ∧ (n*unit < a+c ↔ n*unit < b+c) := by
  have far := w.clear (n-k)
  rw [Int.cast_sub,sub_mul,← hc] at far
  rcases lt_abs.mp far with high | low
  · have above : n*unit < a+c := by linarith only [high,(abs_le.mp ha).1]
    have greater : n*unit < b+c := by linarith only [high,(abs_le.mp hb).1]
    exact ⟨iff_of_false above.not_gt greater.not_gt,iff_of_true above greater⟩
  · have below : a+c < n*unit := by linarith only [low,(abs_le.mp ha).2]
    have less : b+c < n*unit := by linarith only [low,(abs_le.mp hb).2]
    exact ⟨iff_of_true below less,iff_of_false below.not_gt less.not_gt⟩

theorem Cell.magnitude (w : Cell center E unit) {a b c : ℝ}
    (ha : |a-center| ≤ E) (hb : |b-center| ≤ E) (k : ℤ) (hc : c = k*unit) (n : ℤ) :
    (|a+c| < n*unit ↔ |b+c| < n*unit) := by
  have negative := (w.compare ha hb k hc (-n)).2
  rw [Int.cast_neg,neg_mul] at negative
  rw [abs_lt,abs_lt,negative,(w.compare ha hb k hc n).1]

/-- The two sums can be truncated at any common integer multiple
of the fine grid. Equality also holds when an unused storage suffix
has been dropped before the next product. -/
theorem Cell.coarsen (w : Cell center E unit) {a b c : ℝ}
    (ha : |a-center| ≤ E) (hb : |b-center| ≤ E) (k : ℤ) (hc : c = k*unit)
    (m : ℤ) (pos : 0 < m) :
    MPIR.truncate (a+c) (m*unit) = MPIR.truncate (b+c) (m*unit) := by
  have hu : 0 < unit := by rw [w.grid]; have := w.quantum; positivity
  have hp : 0 < (m:ℝ)*unit := by positivity
  have same (n : ℤ) : ⌊|a+c|/(m*unit)⌋ < n ↔ ⌊|b+c|/(m*unit)⌋ < n := by
    rw [Int.floor_lt, Int.floor_lt,div_lt_iff₀ hp,div_lt_iff₀ hp]
    simpa only [Int.cast_mul,mul_assoc] using w.magnitude ha hb k hc (n*m)
  have floor : ⌊|a+c|/(m*unit)⌋ = ⌊|b+c|/(m*unit)⌋ :=
    le_antisymm (le_of_not_gt (fun h => lt_irrefl _ ((same _).mpr h)))
      (le_of_not_gt (fun h => lt_irrefl _ ((same _).mp h)))
  have sign := (w.compare ha hb k hc 0).1
  simp only [Int.cast_zero,zero_mul] at sign
  simp only [MPIR.truncate,sign,floor]

/-- The parameter has exponent e and the active input has p bits.
Here unit is 2^(e-p-1) and pivot is 2^(e-1). A correction smaller
than pivot/4 can only move the sum into a neighboring binade. -/
def fusedUnit (pivot unit value : ℝ) : ℝ :=
  if |value| < pivot then unit else if |value| < 2*pivot then 2*unit else 4*unit

theorem gpu_range {pivot c a : ℝ} (lo : pivot ≤ |c|) (hi : |c| < 2*pivot)
    (small : |a| < pivot/4) : pivot/2 < |a+c| ∧ |a+c| < 4*pivot := by
  have lower := abs_sub (a+c) a
  rw [add_sub_cancel_left] at lower
  constructor <;> linarith only [lo,hi,small,lower,abs_add_le a c,abs_nonneg a]

theorem Cell.gpu (w : Cell center E unit) {a b c pivot : ℝ}
    (ha : |a-center| ≤ E) (hb : |b-center| ≤ E) (k : ℤ) (hc : c = k*unit)
    (m : ℤ) (boundary : pivot = m*unit) :
    MPIR.truncate (a+c) (fusedUnit pivot unit (a+c)) =
      MPIR.truncate (b+c) (fusedUnit pivot unit (b+c)) := by
  have below := w.magnitude ha hb k hc m
  have above := w.magnitude ha hb k hc (2*m)
  rw [← boundary] at below
  rw [Int.cast_mul,Int.cast_ofNat,mul_assoc,← boundary] at above
  simp only [fusedUnit,below,above]
  split
  · simpa using w.coarsen ha hb k hc 1 (by decide)
  · split
    · exact_mod_cast w.coarsen ha hb k hc 2 (by decide)
    · exact_mod_cast w.coarsen ha hb k hc 4 (by decide)

/-- At a separation of at least two MPIR limbs the parameter determines
the alignment. The subtraction branch retains one extra limb. There
is no cancellation scan into a lower leading limb. -/
def cpuCut (p : MPIR.Precision) (c : MPIR.Limbs) (a : ℝ) : ℤ :=
  c.top - p.limbs - (if (c.value < 0 ↔ a < 0) then 0 else 1)

theorem cpu_difference (p : MPIR.Precision) (c a : MPIR.Limbs)
    (small : |a.value| < MPIR.grid (c.top - 2)) :
    MPIR.retainedSum a c c.top (c.top - (p.limbs+1:ℕ)) =
    MPIR.truncate a.value (MPIR.grid (c.top - p.limbs - 1)) +
      MPIR.truncate c.value (MPIR.grid (c.top - p.limbs - 1)) := by
  have ha := MPIR.truncate_eq_zero (small.trans_le (MPIR.grid_mono (by omega : c.top-2 ≤ c.top)))
  have hb := MPIR.truncate_eq_zero (MPIR.abs_lt_top c)
  rw [show c.top - (p.limbs+1:ℕ) = c.top - p.limbs - 1 by omega]
  simp only [MPIR.retainedSum,MPIR.prefixSum,MPIR.tail,MPIR.leadingPart,ha,hb,sub_zero,zero_add]

theorem cpu_aligned (p : MPIR.Precision) (c : MPIR.Limbs) {a b : ℝ}
    (w : Cell center E (MPIR.grid (cpuCut p c center)))
    (ha : |a-center| ≤ E) (hb : |b-center| ≤ E) :
    MPIR.truncate a (MPIR.grid (cpuCut p c a)) + MPIR.truncate c.value (MPIR.grid (cpuCut p c a)) =
    MPIR.truncate b (MPIR.grid (cpuCut p c b)) + MPIR.truncate c.value (MPIR.grid (cpuCut p c b)) := by
  have cut {x : ℝ} (hx : |x-center| ≤ E) : cpuCut p c x = cpuCut p c center := by
    simp only [cpuCut,(w.inside hx).1]
  rw [cut ha,cut hb,w.same ha hb]

/-- Charge state transport, evaluation of the common square, arithmetic
of the backend and any alignment discard before comparing the cells. -/
theorem square_window {u z h v : ℂ} {r calculation localError align : ℝ}
    (disk : ‖u-z‖ ≤ r) (measured : ‖u^2-h‖ ≤ calculation)
    (arithmetic : ‖v-z^2‖ ≤ localError + align) :
    ‖v-h‖ ≤ (2*‖u‖+r)*r + (calculation + (localError + align)) := by
  have pos := (norm_nonneg _).trans disk
  have base : ‖z‖ ≤ ‖u‖ + r := by
    simpa using HybridReturnMap.sub_ball (le_refl ‖u‖) disk
  have delta : ‖z^2-u^2‖ ≤ (2*‖u‖+r)*r := by
    rw [sq_sub_sq,norm_mul,norm_sub_rev z]
    exact mul_le_mul (by linarith only [base,norm_add_le z u]) disk (norm_nonneg _) (by positivity)
  calc
    ‖v-h‖ = ‖(v-z^2)+((z^2-u^2)+(u^2-h))‖ := by ring_nf
    _ ≤ _ := by
      have sum := (norm_add_le (v-z^2) ((z^2-u^2)+(u^2-h))).trans
        (add_le_add arithmetic ((norm_add_le _ _).trans (add_le_add delta measured)))
      linarith only [sum]

/-- Stop an ordinary host step just before adding c by assigning a
zero addend with an exact zero-right branch. For a device input, account
for both the storage and active conversions before the exact fused sum. -/
inductive PreAdd (p : MPIR.Precision) : ℂ → ℂ → Prop where
  | serial {g out zero : State p} (z : zero.value = 0)
      (body : SingleThreaded.Step zero g out) : PreAdd p g.value out.value
  | pair {g out zero : State p} (z : zero.value = 0)
      (body : TwoStep zero g out) : PreAdd p g.value out.value
  | parallel {g out zero : State p} (z : zero.value = 0)
      (body : TeamStep zero g out) : PreAdd p g.value out.value
  | device {z : ℂ} {bucket active : GPU.OutputGrid}
      (hb : HybridReturnMap.Wide p.bits bucket z)
      (ha : HybridReturnMap.Wide p.bits active (bucket.store z)) :
      PreAdd p z ((active.store (bucket.store z))^2)

/-- The allowance for a tiny return shrinks with the square of its
scale. The additive parameter error of a full recurrence would instead
swamp the product. The same factor works for all five engines. -/
theorem PreAdd.error {p : MPIR.Precision} {x y : ℂ} {s : ℝ} (h : PreAdd p x y)
    (small : ‖x‖ ≤ s) : ‖y-x^2‖ ≤ 2^12*p.errorUnit*s^2 := by
  have host {g out zero : State p} {factor : ℝ} (z : zero.value = 0)
      (raw : norm1 (out.value - (g.value^2 + zero.value)) ≤
        p.errorUnit * (factor*norm1 g.value^2 + 2*norm1 zero.value))
      (factorSize : factor ≤ 32) (radius : ‖g.value‖ ≤ s) :
      ‖out.value - g.value^2‖ ≤ 2^12*p.errorUnit*s^2 := by
    have size : norm1 g.value ≤ 2*s := by
      rw [norm1,two_mul]
      exact add_le_add ((Complex.abs_re_le_norm _).trans radius)
        ((Complex.abs_im_le_norm _).trans radius)
    have up := pow_le_pow_left₀ (show 0 ≤ norm1 g.value from
      add_nonneg (abs_nonneg _) (abs_nonneg _)) size 2
    have bound := (mul_le_mul_of_nonneg_right factorSize (sq_nonneg (norm1 g.value))).trans
      (mul_le_mul_of_nonneg_left up (by norm_num))
    have no : norm1 (0:ℂ) = 0 := by simp [norm1]
    rw [z,add_zero,no,mul_zero,add_zero] at raw
    refine (Complex.norm_le_abs_re_add_abs_im _).trans (raw.trans ?_)
    rw [mul_comm _ p.errorUnit,mul_assoc]
    apply mul_le_mul_of_nonneg_left _ p.errorUnit_pos.le
    linarith only [bound,sq_nonneg s]
  cases h with
  | serial z body => exact host z (SingleThreaded.step_error body) le_rfl small
  | pair z body => exact host z (SingleThreaded.step_error body.serial) le_rfl small
  | parallel z body => exact host z (team_error body) (by norm_num) small
  | @device _ bucket active hb ha =>
    obtain ⟨size,round⟩ := HybridReturnMap.wide_store hb
    obtain ⟨size',round'⟩ := HybridReturnMap.wide_store ha
    rw [HybridReturnMap.unitAt_host] at round round'
    have clip := (norm_sub_le (active.store (bucket.store x) - bucket.store x)
      (x - bucket.store x))
    rw [sub_sub_sub_cancel_right,norm_sub_rev x] at clip
    have cost : ‖active.store (bucket.store x)-x‖ ≤ 4*p.errorUnit*s := by
      have d := mul_le_mul_of_nonneg_left (size.trans small)
        (show 0 ≤ 2*p.errorUnit from mul_nonneg (by norm_num) p.errorUnit_pos.le)
      linarith only [clip,round,round',d,mul_le_mul_of_nonneg_left small
        (show 0 ≤ 2*p.errorUnit from mul_nonneg (by norm_num) p.errorUnit_pos.le)]
    have plus := (norm_add_le (active.store (bucket.store x)) x).trans
      (add_le_add (size'.trans (size.trans small)) small)
    have nonneg := (norm_nonneg _).trans small
    rw [sq_sub_sq,norm_mul,mul_comm]
    refine (mul_le_mul cost plus (norm_nonneg _) (by have := p.errorUnit_pos; positivity)).trans ?_
    linarith only [mul_nonneg p.errorUnit_pos.le (sq_nonneg s)]

/-- The checked rejoin uses this radius for both inputs. A small
uncertainty on a packed GPU alignment is separate from the arithmetic. -/
theorem PreAdd.window {p : MPIR.Precision} {u x v h a : ℂ} {r s calculation align : ℝ}
    (before : PreAdd p x v) (disk : ‖u-x‖ ≤ r) (size : ‖u‖+r ≤ s)
    (measured : ‖u^2-h‖ ≤ calculation) (aligned : ‖a-v‖ ≤ align) :
    ‖a-h‖ ≤ (2*‖u‖+r)*r + (calculation+(2^12*p.errorUnit*s^2+align)) := by
  have small : ‖x‖ ≤ s := by
    have bound := (norm_sub_le u (u-x)).trans (add_le_add le_rfl disk)
    simpa using bound.trans size
  apply square_window disk measured
  rw [show a - x^2 = (v-x^2)+(a-v) by ring]
  exact (norm_add_le _ _).trans (add_le_add (before.error small) aligned)

/-- Each backend specifies how the pre-add pair becomes the next
active input. On the host the tiny product uses the far-add branch.
For fused GPU arithmetic the constant is aligned on the fine grid,
while the exact sum selects its own output binade. -/
inductive Finish (center E : ℝ) : ℝ → ℝ → ℝ → ℝ → Prop where
  | host {a b : ℝ} (p : MPIR.Precision) (c : MPIR.Limbs)
      (w : Cell center E (MPIR.grid (cpuCut p c center))) :
      Finish center E a b
        (MPIR.truncate a (MPIR.grid (cpuCut p c a)) + MPIR.truncate c.value (MPIR.grid (cpuCut p c a)))
        (MPIR.truncate b (MPIR.grid (cpuCut p c b)) + MPIR.truncate c.value (MPIR.grid (cpuCut p c b)))
  | device {a b unit c pivot : ℝ} (w : Cell center E unit) (k m : ℤ)
      (hc : c = k*unit) (boundary : pivot = m*unit) :
      Finish center E a b
        (MPIR.truncate (a+c) (fusedUnit pivot unit (a+c)))
        (MPIR.truncate (b+c) (fusedUnit pivot unit (b+c)))

theorem Finish.same {a b x y : ℝ} (h : Finish center E a b x y)
    (ha : |a-center| ≤ E) (hb : |b-center| ≤ E) : x = y := by
  cases h with
  | host p c cell => exact cpu_aligned p c cell ha hb
  | device cell k m hc boundary => exact cell.gpu ha hb k hc m boundary

/-- Both components must prove equality on the selected active grid.
No equality of unused storage digits is required or inferred. -/
structure Rejoin (actual reference : ℂ) where
  center : ℂ
  radius : ℝ
  left : ℂ
  right : ℂ
  capture : ‖left-center‖ ≤ radius
  target : ‖right-center‖ ≤ radius
  real : Finish center.re radius left.re right.re actual.re reference.re
  imag : Finish center.im radius left.im right.im actual.im reference.im

theorem Rejoin.equal {actual reference : ℂ} (r : Rejoin actual reference) :
    actual = reference := by
  apply Complex.ext
  · exact r.real.same (by simpa using (Complex.abs_re_le_norm _).trans r.capture)
      (by simpa using (Complex.abs_re_le_norm _).trans r.target)
  · exact r.imag.same (by simpa using (Complex.abs_im_le_norm _).trans r.capture)
      (by simpa using (Complex.abs_im_le_norm _).trans r.target)

end
end FractalSharkProofs.ReferenceOrbit.HierarchicalReference
