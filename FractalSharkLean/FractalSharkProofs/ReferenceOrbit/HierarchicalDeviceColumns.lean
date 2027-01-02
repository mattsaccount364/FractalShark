module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalDeviceFit
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Data.Int.Interval
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! A view of the device convolution in units of one output digit.
Both signs and independently placed low digits are allowed. The summation
interval is exactly the intersection used by FitProduct. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalReference.DeviceFit
noncomputable section

section Arithmetic
-- Keep the choice local just as in HierarchicalDeviceFit.lean. Both fitters
-- use this convolution, with different length and product budgets.
set_option linter.concreteInstances false
variable [cfg : Layout]

structure Digits where
  low : ℤ
  count : ℕ
  valueAt : ℤ → ℤ
  length : count ≤ capacityDigits
  size : ∀ i : ℤ, 0 ≤ i → i < count → |valueAt i| ≤ 3*radix

abbrev base : ℝ := (radix:ℝ)
theorem base_pos : 0 < base := by cases cfg <;> norm_num [base,radix]

def Digits.value (x : Digits) : ℝ :=
  ∑ i ∈ Finset.Ico (0:ℤ) x.count, (x.valueAt i:ℝ)*base^(x.low+i)

/-- Unaligned widths may produce an empty intersection, including
when a power was inactive on the previous row. -/
def overlap (x y : Digits) (d : ℤ) :=
  Finset.Ico (max 0 (d-(y.count-1:ℤ))) (min (x.count:ℤ) (d+1))

theorem overlap_iff (x y : Digits) (d i : ℤ) :
    i ∈ overlap x y d ↔ (i ∈ Finset.Ico (0:ℤ) x.count ∧
      d-i ∈ Finset.Ico (0:ℤ) y.count) := by
  simp only [overlap,Finset.mem_Ico]
  omega

def column (x y : Digits) (power : ℤ) : ℤ :=
  let d := power-x.low-y.low
  ∑ i ∈ overlap x y d, x.valueAt i*y.valueAt (d-i)

abbrev oneProduct := (capacityDigits:ℤ)*(3*radix)*(3*radix)

theorem column_bound (x y : Digits) (power : ℤ) : |column x y power| ≤ oneProduct := by
  let d := power-x.low-y.low
  have count : (overlap x y d).card ≤ capacityDigits := by
    rw [overlap,Int.card_Ico]
    have := x.length
    omega
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  have upper : (∑ i ∈ overlap x y d, |x.valueAt i*y.valueAt (d-i)|) ≤
      ∑ _i ∈ overlap x y d, (3*radix)*(3*radix) := by
    refine Finset.sum_le_sum fun i hi => ?_
    obtain ⟨hx,hy⟩ := (overlap_iff x y d i).mp hi
    rw [abs_mul]
    exact mul_le_mul (x.size i (Finset.mem_Ico.mp hx).1 (Finset.mem_Ico.mp hx).2)
      (y.size _ (Finset.mem_Ico.mp hy).1 (Finset.mem_Ico.mp hy).2)
      (abs_nonneg _) (by cases cfg <;> decide)
  apply upper.trans
  rw [Finset.sum_const,nsmul_eq_mul]
  cases cfg <;> norm_num [oneProduct,radix,capacityDigits] at count ⊢ <;> omega

/-- Summing a sufficiently large finite interval recovers the exact
signed result. The same two outer cuts may be used for several products. -/
def total (c : ℤ → ℤ) (l h : ℤ) : ℝ :=
  ∑ p ∈ Finset.Ico l h, (c p:ℝ)*base^p

def Represents (x : ℝ) (c : ℤ → ℤ) : Prop :=
  ∃ l h, ∀ a b, a ≤ l → h ≤ b → total c a b = x

theorem Represents.add {x y : ℝ} {c d : ℤ → ℤ} (u : Represents x c) (v : Represents y d) :
    Represents (x+y) (fun p => c p+d p) := by
  obtain ⟨l,h,u⟩ := u
  obtain ⟨l',h',v⟩ := v
  refine ⟨min l l',max h h',fun a b ha hb => ?_⟩
  simpa only [total,Int.cast_add,add_mul,Finset.sum_add_distrib] using
    congrArg₂ (· + ·) (u a b (by omega) (by omega)) (v a b (by omega) (by omega))

theorem Represents.neg {x : ℝ} {c : ℤ → ℤ} (u : Represents x c) :
    Represents (-x) (fun p => -c p) := by
  obtain ⟨l,h,u⟩ := u
  refine ⟨l,h,fun a b ha hb => ?_⟩
  simpa only [total,Int.cast_neg,neg_mul,Finset.sum_neg_distrib] using congrArg Neg.neg (u a b ha hb)

/-- Every input pair contributes once, at the sum of its two
digit exponents. Filtering on that exponent gives the kernel's loop
bounds, with no unsigned underflow at either end of a guard tile. -/
theorem column_value (x y : Digits) : Represents (x.value*y.value) (column x y) := by
  refine ⟨x.low+y.low,x.low+y.low+x.count+y.count,fun l h lo high => ?_⟩
  let pairs := Finset.Ico (0:ℤ) x.count ×ˢ Finset.Ico (0:ℤ) y.count
  let power := fun a : ℤ × ℤ => x.low+a.1+(y.low+a.2)
  let term := fun a : ℤ × ℤ => ((x.valueAt a.1:ℝ)*base^(x.low+a.1)) *
    ((y.valueAt a.2:ℝ)*base^(y.low+a.2))
  have covers : ∀ a ∈ pairs, power a ∈ Finset.Ico l h := by
    simp only [pairs,power,Finset.mem_product,Finset.mem_Ico]
    intro a ha
    omega
  have expand : x.value*y.value = ∑ a ∈ pairs, term a := by
    simp only [Digits.value,pairs,term,Finset.sum_product,Finset.sum_mul,Finset.mul_sum]
    exact Finset.sum_comm
  rw [expand,← Finset.sum_fiberwise_of_maps_to covers term]
  refine Finset.sum_congr rfl fun p _ => ?_
  unfold column
  dsimp only
  rw [Int.cast_sum,Finset.sum_mul]
  refine Finset.sum_bij (fun i _ => (i,p-x.low-y.low-i)) ?_ ?_ ?_ ?_
  · intro i hi
    simp only [Finset.mem_filter,pairs,Finset.mem_product,power]
    exact ⟨(overlap_iff ..).mp hi,by ring⟩
  · intro i _ j _ eq
    exact congrArg Prod.fst eq
  · rintro ⟨i,j⟩ hij
    simp only [pairs,Finset.mem_filter,Finset.mem_product,power] at hij
    have eq : p-x.low-y.low-i = j := by omega
    exact ⟨i,(overlap_iff ..).mpr ⟨hij.1.1,eq.symm ▸ hij.1.2⟩,by rw [eq]⟩
  · intro i _
    dsimp only [term]
    rw [Int.cast_mul,show base^p = base^(x.low+i)*base^(y.low+(p-x.low-y.low-i)) by
      rw [← zpow_add₀ base_pos.ne']
      congr 1
      ring]
    ring

/-- The linear contribution is doubled and each remaining contribution
is either a square or a duplicated cross product. Count real products,
duplicating a summand when the device adds a column to itself. -/
inductive Products : ℕ → ℝ → (ℤ → ℤ) → Prop where
  | mul (x y : Digits) : Products 1 (x.value*y.value) (column x y)
  | plus {n m : ℕ} {a b : ℝ} {c d : ℤ → ℤ} (l : Products n a c) (r : Products m b d) :
      Products (n+m) (a+b) (fun i => c i+d i)
  | neg {n : ℕ} {a : ℝ} {c : ℤ → ℤ} (h : Products n a c) :
      Products n (-a) (fun i => -c i)

theorem Products.sound {n : ℕ} {x : ℝ} {c : ℤ → ℤ} (s : Products n x c) :
    Represents x c ∧ ∀ i, |c i| ≤ n*oneProduct := by
  induction s with
  | mul a b => exact ⟨column_value a b,fun i => by simpa using column_bound a b i⟩
  | plus _ _ l r =>
    refine ⟨l.1.add r.1,fun i => ?_⟩
    rw [Nat.cast_add,add_mul]
    exact (abs_add_le _ _).trans (add_le_add (l.2 i) (r.2 i))
  | neg _ h => exact ⟨h.1.neg,fun i => by simpa using h.2 i⟩

theorem Products.safe {n : ℕ} {x : ℝ} {c : ℤ → ℤ} (s : Products n x c) (le : n ≤ productBudget)
    (i : ℤ) : |c i| < limit := by
  apply (s.sound.2 i).trans_lt
  cases cfg <;> norm_num [oneProduct,radix,capacityDigits,productBudget,limit] at le ⊢ <;> omega

/-- Split a full expansion at the two fixed guard positions. All
columns below power -2 form a finite fractional tail. All columns
above the window form a multiple of the centered output modulus. -/
theorem total_split (c : ℤ → ℤ) {l m h : ℤ} (a : l ≤ m) (b : m ≤ h) :
    total c l h = total c l m + total c m h := by
  have disjoint : Disjoint (Finset.Ico l m) (Finset.Ico m h) := by
    rw [Finset.disjoint_left]
    intro i hi hj
    exact (Finset.mem_Ico.mp hi).2.not_ge (Finset.mem_Ico.mp hj).1
  unfold total
  rw [← Finset.Ico_union_Ico_eq_Ico a b,Finset.sum_union disjoint]

theorem total_one (c : ℤ → ℤ) (m : ℤ) : total c m (m+1) = (c m:ℝ)*base^m := by
  have one : Finset.Ico m (m+1) = {m} := by ext; simp; omega
  rw [total,one,Finset.sum_singleton]

theorem total_words (c : ℤ → ℤ) (m : ℤ) (n : ℕ) :
    total c m (m+n) = (words (fun i => c (m+i)) n : ℝ)*base^m := by
  induction n with
  | zero => simp [total,words]
  | succ n ih =>
    rw [Nat.cast_succ,← add_assoc,total_split c (by omega : m ≤ m + (n:ℤ)) (by omega),
      total_one,ih,words_step,Int.cast_add,Int.cast_mul,Int.cast_pow,zpow_add₀ base_pos.ne',zpow_natCast]
    unfold base
    ring

theorem total_tail (c : ℤ → ℤ) (safe : ∀ i, |c i| < limit) (m : ℤ) (n : ℕ) :
    ∃ xs, (∀ x ∈ xs, |x| < limit) ∧ total c (m-n) m = tail xs*base^m := by
  induction n generalizing m with
  | zero => exact ⟨[],by simp,by simp [total,tail]⟩
  | succ n ih =>
    obtain ⟨xs,s,h⟩ := ih (m-1)
    refine ⟨c (m-1)::xs,?_,?_⟩
    · exact List.forall_mem_cons.mpr ⟨safe _,s⟩
    · rw [show m-(↑(n+1):ℤ) = m-1-n by omega,
        total_split c (by omega : m-1-(n:ℤ) ≤ m-1) (by omega),h]
      have last : total c (m-1) m = (c (m-1):ℝ)*base^(m-1) := by
        simpa using total_one c (m-1)
      rw [last,tail,zpow_sub₀ base_pos.ne',zpow_one]
      unfold base
      ring

/-- The exact product and column bounds now supply the complete
decomposition required by the carry proof, without assuming it as a
separate arithmetic contract. n+1 is the nonempty destination width. -/
theorem Products.decompose {k : ℕ} {x : ℝ} {c : ℤ → ℤ} (s : Products k x c) (le : k ≤ productBudget)
    (n : ℕ) (fits : |x| ≤ base^(n+1)/4) :
    ∃ w : Window x, w.c = (fun i : ℕ => c (-2+i)) ∧ w.n = n := by
  obtain ⟨l,h,expand⟩ := s.sound.1
  let lower := min l (-2)
  let upper := max h (n+1:ℤ)
  have eq := expand lower upper (min_le_left ..) (le_max_left ..)
  have low : lower ≤ -2 := min_le_right ..
  have high : (n+1:ℤ) ≤ upper := le_max_right ..
  obtain ⟨xs,small,start⟩ := total_tail c (s.safe le) (-2) ((-2-lower).toNat)
  rw [show (-2:ℤ)-↑(-2-lower).toNat = lower by omega] at start
  have middle := total_words c (-2) (n+1+2)
  rw [show (-2:ℤ)+↑(n+1+2) = (n+1:ℤ) by omega] at middle
  have stop := total_words c (n+1) (upper-(n+1)).toNat
  rw [show (n+1:ℤ)+↑(upper-(n+1)).toNat = upper by omega] at stop
  rw [total_split c low (by omega),start,total_split c (by omega) high,middle,stop] at eq
  let w : Window x := {
    n := n
    c := fun i => c (-2+i)
    lower := xs
    upper := words (fun i => c ((n:ℤ)+1+i)) (upper-(n+1)).toNat
    safe := fun i => s.safe le _
    small := small
    decomposition := by
      rw [← eq,show base^(-2:ℤ) = 1/base^2 by rw [zpow_neg]; simp,
        show base^((n:ℤ)+1) = base^(n+1) by rw [← Nat.cast_add_one,zpow_natCast]]
      unfold base
      ring
    fits := fits }
  exact ⟨w,rfl,rfl⟩

theorem Products.round {k : ℕ} {x : ℝ} {c : ℤ → ℤ} (s : Products k x c) (le : k ≤ productBudget)
    (n : ℕ) (fits : |x| ≤ base^(n+1)/4) :
    |x - (represented (fun i => c (-2+i)) n : ℝ)| ≤ 3 := by
  obtain ⟨w,h,e⟩ := s.decompose le n fits
  rw [← h,← e]
  exact w.error

/-- Normalize the exact columns to the selected output scale. The
device simply indexes them at the shifted power. -/
def Digits.shift (x : Digits) (offset : ℤ) : Digits := { x with low := x.low-offset }

theorem Digits.shift_value (x : Digits) (offset : ℤ) :
    (x.shift offset).value = x.value / base^offset := by
  rw [Digits.value,Digits.value,div_eq_mul_inv,Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [shift,show x.low-offset+i = x.low+i-offset by ring,zpow_sub₀ base_pos.ne',div_eq_mul_inv,mul_assoc]

theorem column_shift (x y : Digits) (offset : ℤ) :
    column (x.shift offset) y = fun i => column x y (offset+i) := by
  funext i
  simp only [column,overlap,Digits.shift,show i-(x.low-offset)-y.low = offset+i-x.low-y.low by ring]

theorem Products.shift {k : ℕ} {x : ℝ} {c : ℤ → ℤ} (s : Products k x c) (offset : ℤ) :
    Products k (x/base^offset) (fun p => c (offset+p)) := by
  induction s with
  | mul x y =>
    rw [← column_shift, mul_comm, mul_div_assoc, ← Digits.shift_value, mul_comm]
    exact .mul _ _
  | plus _ _ l r =>
    rw [add_div]
    exact l.plus r
  | neg _ h =>
    rw [neg_div]
    exact h.neg

structure Pair where
  re : Digits
  im : Digits

def Pair.value (a : Pair) : ℂ := ⟨a.re.value,a.im.value⟩

structure Columns where
  re : ℤ → ℤ
  im : ℤ → ℤ

def Pair.product (a b : Pair) : Columns where
  re p := column a.re b.re p + -column a.im b.im p
  im p := column a.re b.im p + column a.im b.re p

def Columns.add (a b : Columns) : Columns where
  re p := a.re p + b.re p
  im p := a.im p + b.im p

def Columns.twice (a : Columns) : Columns := a.add a

def Columns.exact (a : Columns) (n : ℕ) (x : ℂ) : Prop :=
  Products n x.re a.re ∧ Products n x.im a.im

theorem Pair.exact (a b : Pair) : (a.product b).exact 2 (a.value*b.value) := by
  simp only [Columns.exact,Pair.value,Complex.mul_re,Complex.mul_im,sub_eq_add_neg]
  exact ⟨(Products.mul _ _).plus (Products.mul _ _).neg,(Products.mul _ _).plus (Products.mul _ _)⟩

theorem Columns.sum {a b : Columns} {n m : ℕ} {x y : ℂ}
    (l : a.exact n x) (r : b.exact m y) : (a.add b).exact (n+m) (x+y) :=
  ⟨l.1.plus r.1,l.2.plus r.2⟩

theorem Columns.double {a : Columns} {n : ℕ} {x : ℂ}
    (h : a.exact n x) : a.twice.exact (n+n) (2*x) := by
  rw [two_mul]
  exact Columns.sum h h

def Columns.digits (a : Columns) (offset : ℤ) (n : ℕ) : ℂ :=
  ⟨(represented (fun i => a.re (offset+(-2+i))) n : ℝ)*base^offset,
   (represented (fun i => a.im (offset+(-2+i))) n : ℝ)*base^offset⟩

/-- Connect the actual complex columns, the exponent selected from
the magnitude bound, and the returned pair of signed digit windows.
The destination uses n+1 digits. The zero-grid case is Folded.zero. -/
theorem Columns.fold {a : Columns} {k : ℕ} {x : ℂ}
    (h : a.exact k x) (cost : k ≤ productBudget) (e : ℤ) (n : ℕ)
    (size : ‖x‖ ≤ (2:ℝ)^(e+1)) :
    let off := top e - (↑(n+1):ℤ)
    Nonempty (Folded x (a.digits off n) (base^off)) := by
  let off := top e - (↑(n+1):ℤ)
  have grid : base^off = (2:ℝ)^(digitBits*off) := by
    rw [zpow_mul]
    cases cfg <;> norm_num [base,radix,digitBits]
  have fits {r : ℝ} (small : |r| ≤ ‖x‖) : |r/base^off| ≤ base^(n+1)/4 := by
    rw [grid]
    exact grid_fits e _ (small.trans size)
  obtain ⟨wr,cr,nr⟩ := (h.1.shift off).decompose cost n (fits (Complex.abs_re_le_norm _))
  obtain ⟨wi,ci,ni⟩ := (h.2.shift off).decompose cost n (fits (Complex.abs_im_le_norm _))
  have pos := zpow_pos base_pos off
  refine ⟨.pair pos wr wi (div_mul_cancel₀ _ pos.ne').symm (div_mul_cancel₀ _ pos.ne').symm ?_ ?_⟩
  · rw [cr,nr]; rfl
  · rw [ci,ni]; rfl

end Arithmetic

/-- Independent tiles own disjoint output positions. Every nonempty
grid gets exactly enough whole warps at the batch peak, even when a
neighboring power or the previous value is inactive. -/
theorem writer {width peak i : ℕ} (nonempty : i < width) (enough : width ≤ peak)
    (fits : peak ≤ 240) :
    i/30 < (peak+29)/30 ∧ (peak+29)/30 ≤ 8 ∧
    ∀ t lane : ℕ, 2 ≤ lane → lane < 32 → 30*t+lane = i+2 →
      t = i/30 ∧ lane = i%30+2 := by
  refine ⟨by omega,by omega,?_⟩
  intro t lane a b h
  omega

/-- Each bank holds one base followed by four independent coefficient
slots. A prefetch cannot overlap the new coefficient write. A worker
entering the next row must first pass the block barrier. -/
def address (stride row slot digit : ℕ) := ((row%2)*5+slot)*stride + digit

theorem address_bounds {stride row slot digit : ℕ} (term : slot < 5) (d : digit < stride) :
    address stride row slot digit < 10*stride := by
  have between : row%2*5+slot < 10 := by omega
  unfold address
  exact (Nat.add_lt_add_left d _).trans_le (by
    rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ between)

theorem address_unique {stride row slot digit otherRow otherSlot otherDigit : ℕ}
    (a : slot < 5) (b : otherSlot < 5) (d : digit < stride) (e : otherDigit < stride)
    (same : address stride row slot digit = address stride otherRow otherSlot otherDigit) :
    row%2 = otherRow%2 ∧ slot = otherSlot ∧ digit = otherDigit := by
  unfold address at same
  have unique {i j : ℕ} (u : digit < stride) (v : otherDigit < stride)
      (h : i*stride+digit = j*stride+otherDigit) : i=j := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with lt | gt
    · have beyond := Nat.mul_le_mul_right stride lt
      rw [Nat.succ_mul] at beyond
      omega
    · have beyond := Nat.mul_le_mul_right stride gt
      rw [Nat.succ_mul] at beyond
      omega
  have id := unique d e same
  rw [id] at same
  omega

/-- The launch policy is separate from the numerical contract.
Applying the checks limits the transfer and address arithmetic. The
lower cutoff is a performance choice. The assembly and coefficient
theorems do not assume that it is optimal. -/
def batch (pieces rows stride : ℕ) : Prop :=
  16 ≤ pieces ∧ rows ≤ 65536 ∧ 0 < stride ∧ stride ≤ 240

theorem capacity {pieces rows stride : ℕ} (h : batch pieces rows stride)
    (nonempty : pieces ≤ rows) :
    rows*stride ≤ 15728640 ∧ pieces*(4*stride) ≤ 62914560 ∧
    (2*5*stride)*8 ≤ 19200 ∧ 32*(4*((stride+29)/30)) ≤ 1024 := by
  obtain ⟨_,bound,_,width⟩ := h
  refine ⟨Nat.mul_le_mul bound width,?_,by omega,by omega⟩
  exact Nat.mul_le_mul (nonempty.trans bound) (Nat.mul_le_mul_left _ width)

/-- Tiling a power by its actual peak width never uses more warps
than the former uniform assignment. Any strictly smaller tile count
saves one or more entire warps, including an inactive power. -/
def warps (digits : ℕ) := (digits+29)/30

theorem tiling {a b c d stride : ℕ} (linear : 0 < a) (ha : a ≤ stride) (hb : b ≤ stride)
    (hc : c ≤ stride) (hd : d ≤ stride) (bound : stride ≤ 240) :
    let used := warps a+warps b+warps c+warps d
    0 < used ∧ used*32 ≤ 1024 ∧ used ≤ 4*warps stride ∧
      (warps b < warps stride ∨ warps c < warps stride ∨ warps d < warps stride →
        used < 4*warps stride) := by
  dsimp only [warps]
  omega

/-- View 35 launches one block for each of the newly fitted pieces.
This example records the observed count inputs and the host cutoff,
not an estimate of elapsed time or a prediction of CUDA scheduling. -/
theorem view35_batches :
    batch 182 (52859-6720) 122 ∧ batch 27 (6720-1) 122 ∧
    ¬ batch 7 (1661-1) 122 ∧
    182 + 27 = (209:ℕ) ∧ (52859-6720) + (6720-1) = (52858:ℕ) := by
  unfold batch
  decide

end
end FractalSharkProofs.ReferenceOrbit.HierarchicalReference.DeviceFit
