module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalMajorant
public import FractalSharkProofs.ReferenceOrbit.HierarchicalReturnMap
public import FractalSharkProofs.ReferenceOrbit.MPIRArithmetic
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! MPIR training of the Newton polynomial. The CPU executes the same
Gauss centers used in ReturnMapArithmetic.Multiply, but accounts for a
whole homogeneous diagonal together. The local charge covers all
rounding at the destination width, including pre-product clipping.
The inherited disk and the replay error are handled by Majorant.row_paid. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchical.HostFit
noncomputable section

open Polynomial Majorant

variable {ε x y z X Y u v p q r : ℝ} {w : MPIR.Precision} {a b c : MPIR.Limbs}

def Added (ε x y z : ℝ) := |x+y-z| ≤ 2*ε*(|x|+|y|)

def Multiplied (ε x y z : ℝ) :=
  |z| ≤ |x*y| ∧ |x*y-z| ≤ 3*ε*|x*y|

theorem plus (op : MPIR.Add w a b c) (grid : w.errorUnit ≤ ε) :
    Added ε a.value b.value c.value := by
  unfold Added
  rw [abs_sub_comm]
  exact (add_error_sum op).trans (by gcongr)

theorem minus (op : MPIR.Sub w a b c) (grid : w.errorUnit ≤ ε) :
    Added ε a.value (-b.value) c.value := by
  unfold Added
  rw [abs_neg, ← sub_eq_add_neg, abs_sub_comm]
  exact (sub_error_sum op).trans (by gcongr)

theorem times (op : MPIR.Mul w a b c) (grid : w.errorUnit ≤ ε) :
    Multiplied ε a.value b.value c.value := by
  obtain ⟨small,loss⟩ := MPIR.mul_bounds op
  refine ⟨small, ?_⟩
  rw [abs_sub_comm]
  exact loss.trans (by gcongr)

theorem grid {k : ℕ} (width : k ≤ w.bits) (positive : 64 ≤ k) :
    w.errorUnit ≤ (2:ℝ)^(-(k:ℤ)) ∧ (2:ℝ)^(-(k:ℤ)) ≤ 1/512 := by
  rw [MPIR.Precision.errorUnit_eq]
  constructor
  · exact zpow_le_zpow_right₀ (by norm_num) (by omega)
  · refine le_trans (zpow_le_zpow_right₀ (a := (2:ℝ)) (by norm_num)
      (show -(k:ℤ) ≤ -9 by omega)) ?_
    norm_num

private theorem pair (pos : 0 ≤ ε) (tiny : ε ≤ 1/512) (hx : |x| ≤ X)
    (hy : |y| ≤ X) (h : Added ε x y z) :
    |x+y-z| ≤ 4*ε*X ∧ |z| ≤ 3*X := by
  have bound := le_trans h (mul_le_mul_of_nonneg_left (add_le_add hx hy)
    (show 0 ≤ 2*ε by positivity))
  have zero := (abs_nonneg _).trans hx
  refine ⟨by linarith only [bound],?_⟩
  have range := (abs_add_le x y).trans (add_le_add hx hy)
  have close := abs_sub_le z (x+y) 0
  rw [sub_zero,sub_zero,abs_sub_comm z] at close
  linarith only [zero,close,bound,range,mul_le_mul_of_nonneg_right tiny zero]

/-- Each product in the three-product formula has one plain factor
and one rounded linear form. The shared product is charged twice. -/
private theorem mixed (pos : 0 ≤ ε) (tiny : ε ≤ 1/512)
    (plain : |u| ≤ X) (left : |x| ≤ Y) (right : |y| ≤ Y)
    (add : Added ε x y v) (mul : Multiplied ε u v p) :
    |u*(x+y)-p| ≤ 13*ε*(X*Y) ∧ |p| ≤ 3*(X*Y) := by
  obtain ⟨sum,size⟩ := pair pos tiny left right add
  have raw := mul_le_mul plain size (abs_nonneg _) ((abs_nonneg _).trans plain)
  rw [← abs_mul] at raw
  have err := mul_le_mul plain sum (abs_nonneg _) ((abs_nonneg _).trans plain)
  rw [← abs_mul,mul_sub] at err
  have final := mul.2.trans (mul_le_mul_of_nonneg_left raw (by positivity))
  refine ⟨(abs_sub_le _ (u*v) _).trans ?_,mul.1.trans ?_⟩
  · linarith only [err,final]
  · linarith only [raw]

variable {A B C : ℂ}

theorem gauss (pos : 0 ≤ ε) (tiny : ε ≤ 1/512)
    (cd : Added ε B.re B.im x) (shared : Multiplied ε A.re x p)
    (ab : Added ε A.re A.im y) (second : Multiplied ε B.im y q)
    (ba : Added ε A.im (-A.re) z) (third : Multiplied ε B.re z r)
    (realPart : Added ε p (-q) C.re) (imagPart : Added ε p r C.im) :
    ‖A*B-C‖ ≤ 96*ε*(‖A‖*‖B‖) := by
  have h := mixed pos tiny A.abs_re_le_norm B.abs_re_le_norm B.abs_im_le_norm cd shared
  have j := mixed pos tiny B.abs_im_le_norm A.abs_re_le_norm A.abs_im_le_norm ab second
  have k := mixed pos tiny B.abs_re_le_norm A.abs_im_le_norm
    (show |-A.re| ≤ ‖A‖ by simpa using A.abs_re_le_norm) ba third
  rw [mul_comm ‖B‖] at j
  rw [mul_comm ‖B‖,← sub_eq_add_neg] at k
  unfold Added at realPart imagPart
  rw [abs_neg,← sub_eq_add_neg] at realPart
  have er := realPart.trans (mul_le_mul_of_nonneg_left (add_le_add h.2 j.2) (by positivity))
  have ei := imagPart.trans (mul_le_mul_of_nonneg_left (add_le_add h.2 k.2) (by positivity))
  refine (HierarchicalReturnMap.gauss_product h.1 j.1 k.1 er ei).trans ?_
  linarith only [show 0 ≤ ε*(‖A‖*‖B‖) by positivity]

/-- A square uses the product of two rounded sums for the real
component and a single doubled cross product for the imaginary one. -/
theorem square (pos : 0 ≤ ε) (tiny : ε ≤ 1/512)
    (ab : Added ε A.re A.im x) (ba : Added ε A.re (-A.im) y)
    (realPart : Multiplied ε x y C.re) (cross : Multiplied ε A.re A.im p)
    (imagPart : Added ε p p C.im) :
    ‖A*A-C‖ ≤ 96*ε*(‖A‖*‖A‖) := by
  obtain ⟨dx,hx⟩ := pair pos tiny A.abs_re_le_norm A.abs_im_le_norm ab
  obtain ⟨dy,hy⟩ := pair pos tiny A.abs_re_le_norm
    (show |-A.im| ≤ ‖A‖ by simpa using A.abs_im_le_norm) ba
  rw [← sub_eq_add_neg] at dy
  have size := (abs_add_le A.re A.im).trans (add_le_add A.abs_re_le_norm A.abs_im_le_norm)
  have d := mul_le_mul size dy (abs_nonneg _) (by positivity)
  have e := mul_le_mul dx hy (abs_nonneg _) (by positivity)
  have f := mul_le_mul hx hy (abs_nonneg _) (by positivity)
  have g := mul_le_mul A.abs_re_le_norm A.abs_im_le_norm (abs_nonneg _) (by positivity)
  rw [← abs_mul,mul_sub] at d
  rw [← abs_mul,sub_mul] at e
  rw [← abs_mul] at f g
  have last := realPart.2.trans (mul_le_mul_of_nonneg_left f (by positivity))
  have realErr : |(A.re+A.im)*(A.re-A.im)-C.re| ≤ 47*ε*(‖A‖*‖A‖) := by
    refine (abs_sub_le _ ((A.re+A.im)*y) _).trans ?_
    refine (add_le_add d (abs_sub_le _ (x*y) _)).trans ?_
    linarith only [d,e,last]
  have other := cross.2.trans (mul_le_mul_of_nonneg_left g (by positivity))
  have sizeP := cross.1.trans g
  have doubled := le_trans imagPart (mul_le_mul_of_nonneg_left
    (add_le_add sizeP sizeP) (by positivity))
  refine (HierarchicalReturnMap.gauss_square realErr other doubled).trans ?_
  linarith only [show 0 ≤ ε*(‖A‖*‖A‖) by positivity]

theorem complex_sum (pos : 0 ≤ ε)
    (realPart : Added ε A.re B.re C.re) (imagPart : Added ε A.im B.im C.im) :
    ‖A+B-C‖ ≤ 4*ε*(‖A‖+‖B‖) := by
  have x := le_trans realPart (mul_le_mul_of_nonneg_left
    (add_le_add A.abs_re_le_norm B.abs_re_le_norm) (by positivity))
  have y := le_trans imagPart (mul_le_mul_of_nonneg_left
    (add_le_add A.abs_im_le_norm B.abs_im_le_norm) (by positivity))
  refine (Complex.norm_le_abs_re_add_abs_im _).trans ?_
  simp only [Complex.sub_re, Complex.sub_im, Complex.add_re, Complex.add_im]
  linarith only [x,y]

private theorem via (a b c : ℂ) : ‖a-c‖ ≤ ‖a-b‖ + ‖b-c‖ := by
  simpa using norm_add_le (a-b) (b-c)

/-- One exact contribution and its MPIR center. Pair symmetry may
repeat an already computed center without an independence assumption. -/
structure Summand (ε : ℝ) (exact stored : ℂ) (mass : ℝ) : Prop where
  size : ‖exact‖ ≤ mass
  loss : ‖exact-stored‖ ≤ 256*ε*mass

theorem bilinear (pos : 0 ≤ ε)
    (bound : ‖A*B-C‖ ≤ 96*ε*(‖A‖*‖B‖)) :
    Summand ε (A*B) C (‖A‖*‖B‖) := by
  refine ⟨le_of_eq (norm_mul _ _),bound.trans ?_⟩
  gcongr
  norm_num

theorem leading {f : ℂ} (pos : 0 ≤ ε) (tiny : ε ≤ 1/512)
    (twice : ‖A+A-f‖ ≤ 4*ε*(‖A‖+‖A‖))
    (bound : ‖f*B-C‖ ≤ 96*ε*(‖f‖*‖B‖)) :
    Summand ε (2*A*B) C (2*‖A‖*‖B‖) := by
  have factor : ‖f‖ ≤ 3*‖A‖ := by
    have t : ‖f‖ ≤ ‖f-(A+A)‖ + ‖A+A‖ := by
      simpa using via f (A+A) 0
    rw [norm_sub_rev] at t
    linarith only [norm_nonneg A,twice,t,norm_add_le A A,mul_le_mul_of_nonneg_right tiny (norm_nonneg A)]
  constructor
  · simp only [norm_mul]; norm_num
  · refine (via _ (f*B) _).trans ?_
    rw [← sub_mul, norm_mul,two_mul]
    have cross := mul_le_mul_of_nonneg_right twice (norm_nonneg B)
    have gain := mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_right factor (norm_nonneg B)) (show 0 ≤ 96*ε by positivity)
    linarith only [cross,bound,gain,show 0 ≤ ε*‖A‖*‖B‖ by positivity]

/-- The n terms on a slot, including a repeated symmetric product
for each extra addition. A direct assignment is a sum with exact zero. -/
inductive Fold (ε : ℝ) : ℕ → ℂ → ℂ → ℝ → Prop where
  | empty : Fold ε 0 0 0 0
  | append {n : ℕ} {X Y A B C : ℂ} {s t : ℝ} (prev : Fold ε n X Y s)
      (term : Summand ε A B t)
      (rounded : ‖Y+B-C‖ ≤ 4*ε*(‖Y‖+‖B‖)) :
      Fold ε (n+1) (X+A) C (s+t)

private theorem size_of_charge {s : ℝ} (size : ‖A‖ ≤ s)
    (err : ‖A-B‖ ≤ 512*ε*s) (tiny : ε ≤ 1/512) :
    ‖B‖ ≤ 2*s := by
  have h : ‖B‖ ≤ ‖B-A‖ + ‖A‖ := by
    simpa using via B A 0
  rw [norm_sub_rev] at h
  linarith only [size,err,h,mul_le_mul_of_nonneg_right tiny ((norm_nonneg _).trans size)]

theorem Fold.price {n : ℕ} {s : ℝ} (h : Fold ε n A B s)
    (pos : 0 ≤ ε) (tiny : ε ≤ 1/512) (cap : n ≤ 20) :
    ‖A‖ ≤ s ∧ ‖A-B‖ ≤ (256+8*(n:ℝ))*ε*s := by
  induction h with
  | empty => simp
  | @append n X Y U V W m t prev term rounded ih =>
    obtain ⟨sx,ex⟩ := ih (by omega)
    have hm := (norm_nonneg _).trans sx
    have ht := (norm_nonneg _).trans term.size
    have fixed : (n:ℝ) ≤ 20 := by exact_mod_cast (show n ≤ 20 by omega)
    have ys : ‖Y‖ ≤ 2*m := size_of_charge sx (ex.trans (by gcongr; linarith)) tiny
    have vs : ‖V‖ ≤ 2*t := size_of_charge term.size (term.loss.trans (by gcongr; norm_num)) tiny
    have extra := rounded.trans (mul_le_mul_of_nonneg_left (add_le_add ys vs) (by positivity))
    refine ⟨(norm_add_le _ _).trans (add_le_add sx term.size),?_⟩
    refine (via _ (Y+V) _).trans ?_
    rw [add_sub_add_comm]
    have delta := (norm_add_le _ _).trans (add_le_add ex term.loss)
    push_cast
    linarith only [delta,extra,show 0 ≤ (n:ℝ)*ε*t by positivity]

/-- The splits of the powers i and k-i include two empty-factor
pairs. Replacing those by the leading product and the optional
parameter impulse still gives at most 20 contributions. -/
theorem term_count {k i : ℕ} (slot : i ≤ k) (degree : k ≤ 7) :
    (i+1)*(k-i+1) ≤ 20 := by
  have bound : k-i+1 ≤ 8-i := by omega
  refine (Nat.mul_le_mul_left (i+1) bound).trans ?_
  have cases : i=0 ∨ i=1 ∨ i=2 ∨ i=3 ∨ i=4 ∨ i=5 ∨ i=6 ∨ i=7 := by omega
  rcases cases with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> decide

theorem diagonal {k : ℕ} (degree : k ≤ 7) (pos : 0 ≤ ε) (tiny : ε ≤ 1/512)
    {mass : ℝ} (base : 0 ≤ mass) (slots : Finset ℕ) (subset : slots ⊆ Finset.range (k+1))
    {exact stored : ℕ → ℂ}
    (work : ∀ i ∈ slots, ∃ n s, Fold ε n (exact i) (stored i) s ∧
      n ≤ (i+1)*(k-i+1) ∧ s ≤ mass) :
    Paid (∑ i ∈ slots, Polynomial.C (exact i-stored i)*Polynomial.X^i) (4096*ε*mass) := by
  have cell (i : ℕ) (hi : i ∈ slots) :
      Paid (Polynomial.C (exact i-stored i)*Polynomial.X^i) (512*ε*mass) := by
    obtain ⟨n,s,fold,len,sm⟩ := work i hi
    have low : i ≤ k := Nat.lt_succ_iff.mp (Finset.mem_range.mp (subset hi))
    have cap := len.trans (term_count low degree)
    obtain ⟨sz,err⟩ := fold.price pos tiny cap
    have nonneg := (norm_nonneg _).trans sz
    have limit : (n:ℝ) ≤ 20 := by exact_mod_cast cap
    refine (Paid.slot _ _).widen (err.trans ?_)
    gcongr
    linarith
  refine (Paid.sum slots (fun i => Polynomial.C (exact i-stored i)*Polynomial.X^i) (fun _ => 512*ε*mass) cell).widen ?_
  rw [Finset.sum_const,nsmul_eq_mul]
  have count : (slots.card:ℝ) ≤ 8 := by
    have b := Finset.card_le_card subset
    rw [Finset.card_range] at b
    exact_mod_cast (show slots.card ≤ 8 by omega)
  convert mul_le_mul_of_nonneg_right count (show 0 ≤ 512*ε*mass by positivity) using 1
  ring

/-- A single slot uses only part of the convolution. Counting absolute
values before collecting these terms protects against cancellation. -/
theorem absolute {d : Diagonal} {m : ℝ} (paid : Paid d m) (s : Finset ℕ) :
    ∑ i ∈ s, ‖d.coeff i‖ ≤ m := by
  induction paid with
  | slot a i =>
    simp only [coeff_C_mul_X_pow,apply_ite norm,norm_zero]
    rw [Finset.sum_ite_eq']
    split
    · exact le_rfl
    · exact norm_nonneg _
  | add _ _ l r =>
    refine le_trans ?_ (add_le_add l r)
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro i _
    rw [coeff_add]
    exact norm_add_le _ _
  | widen _ le ih => exact ih.trans le

/-- Include every ordered split once. Computing a symmetric pair
only once and adding its value twice obeys the same price. -/
def terms (n i : ℕ) (h : ℂ) (p : ℕ → Diagonal) (b : Diagonal) : ℝ :=
  2*‖h‖*‖(p (n+1)).coeff i‖ + ‖b.coeff i‖ +
    ∑ a ∈ Finset.range n, ∑ j ∈ Finset.range (i+1),
      ‖(p (a+1)).coeff j‖ * ‖(p (n-a)).coeff (i-j)‖

theorem terms_le (n i : ℕ) {h : ℂ} {p : ℕ → Diagonal} {b : Diagonal}
    {M : ℕ → ℝ} {size addend : ℝ}
    (bounds : ∀ j, 0 < j → j ≤ n+1 → Paid (p j) (M j))
    (base : ‖h‖ ≤ size) (offset : Paid b addend) :
    terms n i h p b ≤ 2*size*M (n+1) + addend + cost n M M := by
  have hsize := (norm_nonneg _).trans base
  have upper := (bounds (n+1) (by omega) le_rfl).cell i
  unfold terms cost
  refine add_le_add (add_le_add (by gcongr) (offset.cell _)) (Finset.sum_le_sum ?_)
  intro a ha
  rw [Finset.mem_range] at ha
  have l := absolute (bounds (a+1) (by omega) (by omega)) (Finset.range (i+1))
  have r := bounds (n-a) (by omega) (by omega)
  refine le_trans ?_ (mul_le_mul_of_nonneg_right l r.nonneg)
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (r.cell _) (norm_nonneg _)

/-- End of the MPIR coefficient row. The loop witness records the
actual monomials accumulated at each live slot, including the optional
parameter impulse. Only the terminal local charge differs from CUDA.
All inherited errors use the common row theorem. -/
theorem host_row (n : ℕ) {H h : ℂ} {exact stored : ℕ → Diagonal}
    {b value : Diagonal} {M E : ℕ → ℝ} {size replay addend : ℝ}
    (bounds : ∀ j, 0 < j → j ≤ n+1 → Paid (stored j) (M j))
    (errors : ∀ j, 0 < j → j ≤ n+1 → Paid (exact j-stored j) (E j))
    (hp : ‖h‖ ≤ size) (hz : ‖H‖ ≤ size+replay)
    (difference : ‖H-h‖ ≤ replay) (offset : Paid b addend)
    (pos : 0 ≤ ε) (tiny : ε ≤ 1/512) (degree : n+1 ≤ 7)
    (live : Finset ℕ) (subset : live ⊆ Finset.range (n+1+1))
    (formed : row n h stored b - value =
      ∑ i ∈ live, Polynomial.C ((row n h stored b).coeff i - value.coeff i)*Polynomial.X^i)
    (work : ∀ i ∈ live, ∃ count, Fold ε count ((row n h stored b).coeff i)
       (value.coeff i) (terms n i h stored b) ∧ count ≤ (i+1)*(n+1-i+1)) :
    let mass := 2*size*M (n+1) + addend + cost n M M
    let charge := 4096*ε*mass
    Paid value (mass + charge) ∧
    Paid (row n H exact b - value)
      (2*(size+replay)*E (n+1) + 2*replay*M (n+1) +
        cost n (fun i => 2*M i + E i) E + charge) := by
  have cap := terms_le n 0 bounds hp offset
  have nonneg : 0 ≤ terms n 0 h stored b := by unfold terms; positivity
  have charge : Paid (row n h stored b - value)
      (4096*ε*(2*size*M (n+1)+addend+cost n M M)) := by
    rw [formed]
    refine diagonal degree pos tiny (nonneg.trans cap) live subset ?_
    intro i hi
    obtain ⟨count,fold,limit⟩ := work i hi
    exact ⟨count,_,fold,limit,terms_le n i bounds hp offset⟩
  simpa only [add_zero] using row_paid n (clip := 0) bounds errors hp hz
    (by simpa using difference) offset charge

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchical.HostFit
