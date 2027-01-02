module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Products
public import FractalSharkProofs.MPIR
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

/-! Exact unsigned products for sparse return-map interpolation. The transform
is the existing Goldilocks forward/center/inverse, with independent packed
magnitudes. Signs, exponents and retained limb counts belong to the host. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ReturnMapProducts

open GPU.Spectral GPU.FusedCarry GPU.Research.Products

/-- The width of a cell only affects packing and carry resolution. The
twiddle contract, number of occupied limbs and the MPIR rounding are fixed. -/
def Supported (s w : ℕ) : Prop := w = 16 ∨ w = 20 ∧ s ≤ 19

def digits (w u : ℕ) : ℕ := (64*u+w-1)/w

theorem packed_width {s w : ℕ} (shape : Supported s w) (u : ℕ) :
    64*u ≤ w * digits w u ∧ digits w u ≤ 4*u ∧
    (w = 20 → 16*u ≤ 5*digits w u) := by
  unfold digits
  rcases shape with h | ⟨h, _⟩ <;> subst w <;> omega

theorem allowed {s w : ℕ} (shape : Supported s w) (hi : s ≤ 25) :
    admissible w (2^s) = true := by
  apply decide_eq_true
  unfold GPU.Montgomery.prime
  rcases shape with rfl | ⟨rfl,small⟩
  · have bound : 2^s ≤ (2:ℕ)^25 := Nat.pow_le_pow_right (by decide) hi
    norm_num
    omega
  · have bound : 2^s ≤ (2:ℕ)^19 := Nat.pow_le_pow_right (by decide) small
    norm_num
    omega

/-- Pack the two retained MPIR significands, including leading zero padding.
The inverse requires no floating-point or approximate integer reconstruction. -/
def transformed (s w u v x y : ℕ) : ℤ :=
  let a := packDigits (2^w) (digits w u) x
  let b := packDigits (2^w) (digits w v) y
  decode (2^w) (recover s (convolution a b).length
    (fun k => center (forward s a k) (forward s b k)))

theorem full_product {s w u v x y : ℕ} (lo : 1 ≤ s) (hi : s ≤ 25) (shape : Supported s w)
    (fit : digits w u + digits w v ≤ 2^s) (hx : x < MPIR.radix^u) (hy : y < MPIR.radix^v) :
    transformed s w u v x y = (x:ℤ) * y := by
  have bounds (n z : ℕ) (h : z < MPIR.radix^n) : z < (2^w)^(digits w n) := by
    unfold MPIR.radix at h
    rw [← pow_mul] at h ⊢
    exact h.trans_le (Nat.pow_le_pow_right (by decide) (packed_width shape n).1)
  have positive := Nat.pow_pos (by decide : 0 < 2) (n := w)
  obtain ⟨vx,bx,lx⟩ := pack_spec positive (digits w u) x (bounds u x hx)
  obtain ⟨vy,by',ly⟩ := pack_spec positive (digits w v) y (bounds v y hy)
  have h := wide_product lo hi (allowed shape hi) _ _ bx by' (by rw [lx,ly]; omega)
  simp only [Nat.cast_pow,Nat.cast_ofNat] at vx vy
  exact h.trans (congrArg₂ (· * ·) vx vy)

/-- A gather needs just the current limb and, only for straddling digits,
the low part of the next one. Zero extending y covers the last digit. -/
theorem input_window (x y shift w : ℕ) (inside : shift < 64) :
    ((x + 2^64*y) / 2^shift) % 2^w =
    (if shift+w ≤ 64 then x/2^shift else x/2^shift + 2^(64-shift)*y) % 2^w := by
  have h : (2:ℕ)^64 = 2^shift * 2^(64-shift) := by
    rw [← pow_add,Nat.add_sub_of_le (by omega)]
  rw [h,mul_assoc,Nat.add_mul_div_left _ _ (by positivity : 0 < (2:ℕ)^shift)]
  split
  · next small =>
    have split : (2:ℕ)^(64-shift) = 2^w * 2^(64-shift-w) := by
      rw [← pow_add,show w+(64-shift-w) = 64-shift by omega]
    rw [split,mul_assoc,Nat.add_mul_mod_self_left]
  · rfl

/-- After aligning the two streams, each column sum is below 2B-1,
where B is the MPIR radix. Only the value B-1 propagates an incoming
carry. Every other column determines its outgoing carry independently. -/
theorem propagate {a b cin : ℕ} (lo : a < MPIR.radix) (hi : b < MPIR.radix)
    (input : cin ≤ 1) :
    (a+b+cin)/MPIR.radix ≤ 1 ∧ (a+b+cin)/MPIR.radix =
      if a+b+1 = MPIR.radix then cin else (a+b)/MPIR.radix := by
  unfold MPIR.radix at *
  split <;> omega

def carry (s : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | i+1 => (s i + carry s i)/MPIR.radix

/-- A worker starts just after an independent carry and writes through
the first independent column, inclusive. Two workers can read the same
input word, but no pair can write the same result word. -/
def owns (s : ℕ → ℕ) (j i : ℕ) : Prop :=
  j ≤ i ∧ (j = 0 ∨ s (j-1) + 1 ≠ MPIR.radix) ∧
    ∀ k, j ≤ k → k < i → s k + 1 = MPIR.radix

theorem assignment (s : ℕ → ℕ) (i : ℕ) : ∃! j, owns s j i := by
  induction i with
  | zero =>
    refine ⟨0, ⟨le_rfl,Or.inl rfl,by omega⟩, ?_⟩
    exact fun j h => Nat.eq_zero_of_le_zero h.1
  | succ i ih =>
    obtain ⟨j,hj,unique⟩ := ih
    by_cases h : s i + 1 = MPIR.radix
    · refine ⟨j, ⟨Nat.le_succ_of_le hj.1, hj.2.1, ?_⟩, ?_⟩
      · intro k jk ki
        rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ ki) with rfl | low
        · exact h
        · exact hj.2.2 k jk low
      · rintro k ⟨le,start,run⟩
        have smaller : k ≤ i := by
          by_contra! large
          have eq : k = i+1 := by omega
          simp [eq,h] at start
        exact unique k ⟨smaller,start,fun m km mi => run m km (by omega)⟩
    · refine ⟨i+1, ⟨le_rfl, Or.inr (by simpa using h), by omega⟩, ?_⟩
      rintro k ⟨le,_,run⟩
      by_contra ne
      exact h (run i (by omega) (Nat.lt_succ_self _))

/-- A ballot marks a lane exactly when the preceding column determines
its own carry, with a synthetic mark for column zero. The last set bit
at or before i is the owner of i. A ballot with no such bit leaves i
to an earlier warp. The statement is local to any warp start a. -/
def begins (s : ℕ → ℕ) (j : ℕ) : Prop :=
  j = 0 ∨ s (j-1) + 1 ≠ MPIR.radix

theorem ballot_owner {s : ℕ → ℕ} {a j i : ℕ} (localStart : a ≤ j) :
    owns s j i ↔ j ≤ i ∧ begins s j ∧
      ∀ k, a ≤ k → k ≤ i → begins s k → k ≤ j := by
  constructor
  · rintro ⟨le,start,run⟩
    refine ⟨le,start,?_⟩
    intro k _ lo first
    by_contra! later
    exact (first.resolve_left (by omega)) (run (k-1) (by omega) (by omega))
  · rintro ⟨le,start,last⟩
    refine ⟨le,start,?_⟩
    intro k jk ki
    by_contra clear
    have head : begins s (k+1) := Or.inr (by simpa using clear)
    have := last (k+1) (by omega) ki head
    omega

/-- A warp with last output at b may continue a run past that word
only from its last marked lane. Each subsequent group writes through
the first decisive column, inclusive. A later warp never repeats a
write, even for a run longer than a CUDA block. -/
theorem ballot_tail {s : ℕ → ℕ} {j b i : ℕ} (last : j ≤ b) (following : b < i) :
    owns s j i ↔ owns s j b ∧ ∀ k, b ≤ k → k < i → s k + 1 = MPIR.radix := by
  constructor
  · rintro ⟨_,start,run⟩
    exact ⟨⟨last,start,fun k jk kb => run k jk (kb.trans following)⟩,
      fun k bk ki => run k (last.trans bk) ki⟩
  · rintro ⟨⟨_,start,run⟩,tail⟩
    refine ⟨last.trans following.le,start,?_⟩
    intro k jk ki
    rcases lt_or_ge k b with kb | bk
    · exact run k jk kb
    · exact tail k bk ki

/-- Processing the next segment of a run takes ceiling division by
the warp width. This includes a possible final sentinel. -/
theorem ballot_segments (count : ℕ) :
    (count + 31)/32*32 ≥ count ∧ (count+31)/32*32 < count + 32 := by omega

/-- The initial carry of the worker owning i, obtained from the two
words in the preceding column, is the serial incoming carry at i. -/
theorem owner_carry (s : ℕ → ℕ) (bound : ∀ j, s j + 1 < 2*MPIR.radix)
    {j i : ℕ} (job : owns s j i) :
    carry s i = if j = 0 then 0 else s (j-1) / MPIR.radix := by
  have small (l : ℕ) : carry s l ≤ 1 := by
    induction l with
    | zero => simp [carry]
    | succ l ih =>
      have h := bound l
      rw [carry]
      unfold MPIR.radix at *
      omega
  induction i with
  | zero => have := job.1; simp [show j = 0 by omega, carry]
  | succ i ih =>
    have hi := small i
    have hs := bound i
    rw [carry]
    rcases Nat.eq_or_lt_of_le job.1 with rfl | h
    · have clear := job.2.1.resolve_left (Nat.succ_ne_zero _)
      simp only [Nat.add_sub_cancel, Nat.succ_ne_zero, ite_false] at clear ⊢
      unfold MPIR.radix at *
      omega
    · have full := job.2.2 i (by omega) (by omega)
      have prev : owns s j i := ⟨by omega,job.2.1,
        fun k a b => job.2.2 k a (by omega)⟩
      rw [← ih prev]
      unfold MPIR.radix at *
      omega

/-- Summing the normalized output words and one final carry recovers
the weighted input columns. A product below B^n has zero final carry. -/
theorem column_identity (s : ℕ → ℕ) (n : ℕ) :
    (∑ i ∈ Finset.range n, MPIR.radix^i * ((s i + carry s i)%MPIR.radix)) +
      MPIR.radix^n * carry s n =
      ∑ i ∈ Finset.range n, MPIR.radix^i * s i := by
  induction n with
  | zero => simp [carry]
  | succ i ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, ← ih, carry, pow_succ]
    have h := congrArg (MPIR.radix^i * ·) (Nat.mod_add_div (s i + carry s i) MPIR.radix)
    rw [Nat.add_assoc, Nat.mul_assoc, ← Nat.mul_add, h]
    ring

theorem no_overflow (s : ℕ → ℕ) (n : ℕ)
    (fit : (∑ i ∈ Finset.range n, MPIR.radix^i * s i) < MPIR.radix^n) :
    carry s n = 0 := by
  rw [← column_identity] at fit
  by_contra! h
  have ge := Nat.mul_le_mul_left (MPIR.radix^n) (Nat.one_le_iff_ne_zero.mpr h)
  rw [Nat.mul_one] at ge
  omega

/-- Copying a suffix long enough for one possible leading zero word
returns exactly the same retained magnitude as trimming the full product. -/
theorem retained_suffix (n extra precision : ℕ) (zero : extra ≤ 1) :
    n - (precision+2) ≤ n - extra - (precision+1) := by omega

/-- A transform with capacity 64*m words can stage both carry streams.
The input gather and output split reuse these slots in stream order. -/
theorem staging {s w u v m : ℕ} (shape : Supported s w)
    (fit : digits w u + digits w v ≤ 64*m) :
    2*(u+v) ≤ 2*m*20 := by
  unfold digits at fit
  rcases shape with rfl | ⟨rfl,_⟩ <;> omega

/-- Four normalized digits fit a limb. The fifth quantity is the carry
*before* adding the preceding block. It is stored separately and added
one limb higher by a single ordinary multi-limb addition. -/
theorem split_four (a b c d : ℕ) :
    let u := b + a / 65536
    let v := c + u / 65536
    let w := d + v / 65536
    let low := a%65536 + 65536*(u%65536 + 65536*(v%65536 + 65536*(w%65536)))
    low + MPIR.radix*(w / 65536) = a + 65536*(b + 65536*(c + 65536*d)) ∧
      low < MPIR.radix := by
  dsimp
  unfold MPIR.radix
  omega

/-- A transform of at most 2^25 points with nonnegative base-2^16
digits has coefficients below 2^57. A running carry below 2^42
preserves that carry invariant and cannot overflow an unsigned word. -/
theorem digit_carry {a carry : ℕ} (bound : a ≤ 2^25 * 65535^2) (small : carry < 2^42) :
    a + carry < 2^64 ∧ (a + carry) / 65536 < 2^42 := by omega

/-- Group base-2^20 coefficients by the 64-bit limb containing the
start of each digit. A group begins at bit 0,4,8,12 or 16. Only a group
at zero has a fourth coefficient. Groups partition all occupied digits. -/
theorem group20 (i : ℕ) :
    let a := digits 20 i
    let offset := 20*a-64*i
    20*a = 64*i+offset ∧
    (offset = 0 ∧ digits 20 (i+1) = a+4 ∨
      (offset = 4 ∨ offset = 8 ∨ offset = 12 ∨ offset = 16) ∧ digits 20 (i+1) = a+3) := by
  unfold digits
  dsimp
  omega

theorem split_full20 (a b c d : ℕ) :
    let u := b + a / 1048576
    let v := c + u / 1048576
    let w := d + v / 1048576
    let low := a%1048576 + 1048576*(u%1048576 + 1048576*(v%1048576 + 1048576*(w%16)))
    low + MPIR.radix*(w / 16) = a + 1048576*(b + 1048576*(c + 1048576*d)) ∧
      low < MPIR.radix := by
  dsimp
  unfold MPIR.radix
  omega

theorem split_short20 {off : ℕ} (atBit : off = 4 ∨ off = 8 ∨ off = 12 ∨ off = 16)
    (a b c : ℕ) :
    let u := b + a / 1048576
    let v := c + u / 1048576
    let q := 2^(24-off)
    let low := 2^off*(a%1048576 + 1048576*(u%1048576 + 1048576*(v%q)))
    low + MPIR.radix*(v/q) = 2^off*(a + 1048576*(b + 1048576*c)) ∧
      low < MPIR.radix := by
  dsimp
  unfold MPIR.radix
  rcases atBit with rfl | rfl | rfl | rfl <;> norm_num <;> omega

theorem digit_carry20 {a carry : ℕ} (bound : a ≤ 2^19 * 1048575^2) (small : carry < 2^40) :
    a + carry < 2^64 ∧ (a + carry) / 1048576 < 2^40 := by omega

/-- Splitting the coefficient groups is additive across the whole
significand. The high stream is offset by exactly one limb. -/
theorem merge {ι : Type} (groups : Finset ι) (i low high value : ι → ℕ)
    (correct : ∀ j ∈ groups, low j + MPIR.radix * high j = value j) :
    (∑ j ∈ groups, MPIR.radix ^ i j * low j) +
    (∑ j ∈ groups, MPIR.radix ^ (i j + 1) * high j) =
    ∑ j ∈ groups, MPIR.radix ^ i j * value j := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [← correct j hj, pow_succ]
  ring

/-- The two host streams cannot overflow the destination. The upper
product limb is either present or zero. There is no second leading
zero for normalized, nonempty inputs. -/
theorem normalize {u v x y : ℕ} (nu : 0 < u) (nv : 0 < v)
    (lx : MPIR.radix^(u-1) ≤ x) (ly : MPIR.radix^(v-1) ≤ y)
    (hx : x < MPIR.radix^u) (hy : y < MPIR.radix^v) :
    MPIR.radix^(u+v-2) ≤ x*y ∧ x*y < MPIR.radix^(u+v) := by
  rw [show u+v-2 = u-1+(v-1) by omega, pow_add, pow_add]
  exact ⟨Nat.mul_le_mul lx ly, Nat.mul_lt_mul_of_lt_of_lt hx hy⟩

/-- The signs and radix powers are carried by sx and sy. The host loads
the same clipped magnitudes and applies the same final truncation as
mpf_mul. Consequently the existing scalar MPIR error proof still applies. -/
theorem mpir_product {s w u v x y : ℕ} (lo : 1 ≤ s) (hi : s ≤ 25) (shape : Supported s w)
    (fit : digits w u + digits w v ≤ 2^s) (hx : x < MPIR.radix^u) (hy : y < MPIR.radix^v)
    {p : MPIR.Precision} {a b product r : MPIR.Limbs} {sx sy : ℝ}
    (left : MPIR.keep a p.limbs = sx * x)
    (right : MPIR.keep b p.limbs = sy * y)
    (exactValue : product.value = sx * sy * (transformed s w u v x y : ℝ))
    (chop : r.value = MPIR.keep product (p.limbs+1)) :
    MPIR.Mul p a b r := by
  refine ⟨product, ?_, chop⟩
  rw [exactValue,full_product lo hi shape fit hx hy,left,right,Int.cast_mul,Int.cast_natCast,
    Int.cast_natCast]
  ring

/-- The address of a compressed row is reconstructed by restoring
the stride and retaining the column. A butterfly spans r rows. The
second member lands exactly r*stride words higher. The phase used
by the kernel is precisely the residue below that span. -/
def physical (columns stride i : ℕ) := i / columns * stride + i % columns

theorem butterfly {columns stride column r pos : ℕ} (k : ℕ)
    (nonempty : 0 < columns) (inside : column + columns ≤ stride)
    (bound : pos < r*columns) :
    let span := r*stride
    let phase := column + physical columns stride pos
    let i := 2*k*(r*columns)+pos
    let left := column + physical columns stride i
    let right := column + physical columns stride (i+r*columns)
    right = left + span ∧ left % span = phase ∧ phase < span := by
  dsimp only
  have row : pos / columns < r :=
    (Nat.div_lt_iff_lt_mul nonempty).mpr bound
  have col := Nat.mod_lt pos nonempty
  have endRow := Nat.mul_le_mul_right stride (show pos / columns + 1 ≤ r by omega)
  have lt : column + physical columns stride pos < r*stride := by
    unfold physical
    rw [Nat.add_mul,one_mul] at endRow
    omega
  have add (q i : ℕ) : physical columns stride (i+q*columns) =
      physical columns stride i + q*stride := by
    unfold physical
    rw [Nat.add_mul_div_right i q nonempty, Nat.add_mul_mod_self_right]
    ring
  rw [add r, show 2*k*(r*columns) + pos = pos + (2*k*r)*columns by ring, add]
  refine ⟨by ring, ?_, lt⟩
  rw [← Nat.add_assoc, Nat.mul_assoc (2*k) r stride,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt lt]

/-- One writer per compressed row and column. Comparing the quotient
and remainder of a physical address recovers the original tile index. -/
theorem injective {columns stride : ℕ} (nonempty : 0 < columns) (fit : columns ≤ stride) :
    Function.Injective (physical columns stride) := by
  intro i j h
  have a (x : ℕ) : (physical columns stride x / stride,
      physical columns stride x % stride) = (x/columns,x%columns) := by
    have le := (Nat.mod_lt x nonempty).trans_le fit
    unfold physical
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (nonempty.trans_le fit),
      Nat.div_eq_of_lt le, zero_add, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt le]
  have t := a i
  rw [h, a] at t
  obtain ⟨q,r⟩ := Prod.mk.inj t
  have div := Nat.mod_add_div j columns
  rw [q,r,Nat.mod_add_div] at div
  exact div


/-- The local transform maps one lane to both halves of a butterfly.
The second coordinate selects which member. -/
def pairIndex (h lane b : ℕ) := 2*lane - lane%h + b*h

/-- The group number and offset of an output recover both the lane
and the member. In particular there are no competing writers between
consecutive synchronizations. -/
theorem pair_unique {h i j a b : ℕ} (pos : 0 < h) (la : a < 2) (lb : b < 2)
    (same : pairIndex h i a = pairIndex h j b) : i = j ∧ a = b := by
  have recover (x z : ℕ) :
      (pairIndex h x z / h, pairIndex h x z % h) = (2*(x/h)+z,x%h) := by
    have w := Nat.mod_add_div x h
    have e : pairIndex h x z = x%h + h*(2*(x/h)+z) := by
      unfold pairIndex
      rw [Nat.mul_add h, ← Nat.mul_assoc, Nat.mul_comm h 2, Nat.mul_assoc 2 h, Nat.mul_comm z h]
      omega
    rw [e, Nat.add_mul_div_left _ _ pos, Nat.div_eq_of_lt (Nat.mod_lt x pos), zero_add,
      Nat.add_mul_mod_self_left, Nat.mod_mod]
  have r := recover i a
  rw [same, recover] at r
  obtain ⟨q,t⟩ := Prod.mk.inj r
  have v := Nat.mod_add_div j h
  rw [t, show j / h = i / h by omega, Nat.mod_add_div] at v
  exact ⟨v, by omega⟩

/-- For the innermost six stages each group of 32 lanes touches only
its own contiguous 64-word interval. A warp barrier therefore connects
any two of those stages, including the multiply at the center. -/
theorem warp_pair {h : ℕ} (stage : h = 1 ∨ h = 2 ∨ h = 4 ∨ h = 8 ∨ h = 16 ∨ h = 32)
    (lane b : ℕ) (member : b < 2) : pairIndex h lane b / 64 = lane / 32 := by
  unfold pairIndex
  rcases stage with rfl|rfl|rfl|rfl|rfl|rfl <;> omega

/-- The final forward and first inverse butterfly both have unit
twiddle. Form the two pointwise products directly in the owning lane. -/
theorem center_pair {K : Type*} [CommRing K] (a b c d : K) :
    let x := (a+b)*(c+d)
    let y := ((a-b)*1)*((c-d)*1)
    (x+y*1,x-y*1) = ((a+b)*(c+d)+(a-b)*(c-d),(a+b)*(c+d)-(a-b)*(c-d)) := by
  simp

end FractalSharkProofs.ReferenceOrbit.ReturnMapProducts
