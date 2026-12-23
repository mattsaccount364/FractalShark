module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.OrbitAgreement
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Input alignment and constant injection in DirectConvolution.cuh.
'window' discards the inactive suffix *before* shifting. A physical funnel
read combines the low part of the current word with the high part of its
predecessor. The final accumulator adds two constant words in the even
signed column. No residual product shift by a large power of two is used. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnInput
open FusedCarry ParallelCarry OrbitAgreement

def valid (xs : List ℤ) := ∀ x ∈ xs, 0 ≤ x ∧ x < base

-- Digits are little endian. This is the division of the magnitude,
-- including the case where a truncated checkpoint window is empty.
theorem window (xs : List ℤ) (skip : ℕ) (ok : valid xs) :
    valid (xs.drop skip) ∧ value (xs.drop skip) = value xs / base^skip := by
  induction skip generalizing xs with
  | zero => simpa using ok
  | succ n ih =>
    cases xs with
    | nil => simp [valid,value]
    | cons x xs =>
      obtain ⟨xok,tail⟩ := List.forall_mem_cons.mp ok
      rw [List.drop_succ_cons,pow_succ',← Int.ediv_ediv_of_nonneg (by decide : 0 ≤ base),
        value,Int.add_mul_ediv_left _ _ (by decide : base ≠ 0),
        Int.ediv_eq_zero_of_lt xok.1 xok.2,zero_add]
      exact ih xs tail

-- r = 2^s, 0 ≤ s < 32. A high word contributes at most r-1.
-- The new low part is divisible by r, so the two fields cannot overlap.
theorem split {x r h : ℤ} (ok : 0 ≤ x ∧ x < base) (pos : 0 < r)
    (divides : r ∣ base) (prev : 0 ≤ h ∧ h < r) :
    (0 ≤ x*r/base ∧ x*r/base < r) ∧
    (0 ≤ x*r%base+h ∧ x*r%base+h < base) := by
  have nz : 0 < base := by decide
  have rem := Int.emod_lt_of_pos (x*r) nz
  have nonneg := Int.emod_nonneg (x*r) nz.ne'
  refine ⟨⟨Int.ediv_nonneg (mul_nonneg ok.1 pos.le) nz.le,
    (Int.ediv_lt_iff_lt_mul nz).mpr ?_⟩,add_nonneg nonneg prev.1,?_⟩
  · rw [mul_comm r base]
    exact mul_lt_mul_of_pos_right ok.2 pos
  · have dv : r ∣ base - (x*r%base) := by
      rw [Int.emod_def]
      exact dvd_sub divides (dvd_sub (dvd_mul_left _ _) (dvd_mul_of_dvd_left divides _))
    obtain ⟨k,eq⟩ := dv
    have kp : 0 < k := pos_of_mul_pos_right (eq ▸ sub_pos.mpr rem) pos.le
    have le := mul_le_mul_of_nonneg_left (show 1 ≤ k by omega) pos.le
    rw [mul_one] at le
    omega

-- For shift zero the high part is always zero and no extra position
-- may be read. Otherwise a final zero-extended read emits the high part.
def funnel (r : ℤ) : ℤ → List ℤ → List ℤ
  | h,[] => if r = 1 then [] else [h]
  | h,x::xs => (x*r%base+h) :: funnel r (x*r/base) xs

theorem shifted {r h : ℤ} {xs : List ℤ} (ok : valid xs) (pos : 0 < r)
    (divides : r ∣ base) (prev : 0 ≤ h ∧ h < r) :
    valid (funnel r h xs) ∧
    (funnel r h xs).length = xs.length + (if r = 1 then 0 else 1) ∧
    value (funnel r h xs) = value xs*r+h := by
  induction xs generalizing h with
  | nil =>
    by_cases hr : r = 1
    · simp [funnel,hr,valid,value,show h = 0 by omega]
    · have bound := Int.le_of_dvd (by decide : 0 < base) divides
      simp [funnel,hr,valid,value,prev.1,lt_of_lt_of_le prev.2 bound]
  | cons x xs ih =>
    obtain ⟨xok,tail⟩ := List.forall_mem_cons.mp ok
    obtain ⟨high,low⟩ := split xok pos divides prev
    obtain ⟨legal,len,total⟩ := ih tail high
    simp only [funnel,List.length_cons,value,len,total]
    refine ⟨List.forall_mem_cons.mpr ⟨low,legal⟩,by omega,?_⟩
    rw [Int.emod_def]
    ring

def capture (bits : ℕ) (sign : ℤ) (xs : List ℤ) :=
  List.replicate (bits/32) (0:ℤ) ++ scale sign (funnel (2^(bits%32)) 0 xs)

-- Both common alignment (at most 8 padding words) and separate alignment
-- (one residual shift) use exactly this capacity test. Multiplication
-- uses the captured width, not the width of the original checkpoint.
theorem captured {bits width : ℕ} {sign : ℤ} {xs : List ℤ}
    (ok : valid xs) (sgn : |sign| = 1) (fit : bits ≤ 32*(width-xs.length))
    (room : xs.length ≤ width) :
    input width (capture bits sign xs) ∧
    value (capture bits sign xs) = sign*value xs*2^bits := by
  have pos : (0:ℤ) < 2^(bits%32) := by positivity
  have dv : (2:ℤ)^(bits%32) ∣ base := pow_dvd_pow 2 (by omega : bits%32 ≤ 32)
  obtain ⟨legal,len,total⟩ := shifted ok pos dv ⟨le_rfl,pos⟩
  have bounded : TileStream.bounded (funnel (2^(bits%32)) 0 xs) (base-1) := by
    intro x hx
    obtain ⟨a,b⟩ := legal x hx
    rw [abs_of_nonneg a]
    omega
  refine ⟨⟨?_,?_⟩,?_⟩
  · simp only [capture,List.length_append,List.length_replicate,scale,List.length_map,len]
    split
    · omega
    · rename_i ne
      have : bits%32 ≠ 0 := fun e => ne (by rw [e,pow_zero])
      omega
  · have h := scaled (k := sign) bounded
    rw [sgn,one_mul] at h
    exact TileStream.pad _ (by decide : 0 ≤ base-1) h
  · rw [capture,value_shift,scale_value,total,add_zero,show base = 2^32 by decide,
      ← pow_mul]
    have factors : (2:ℤ)^(32*(bits/32)) * 2^(bits%32) = 2^bits := by
      rw [← pow_add,show 32*(bits/32)+bits%32 = bits by omega]
    rw [← factors]
    ring

-- Truncation happens before the funnel shift and the sign is attached
-- to the captured magnitude. This also covers an all-zero operand.
theorem active {skip bits width : ℕ} {sign : ℤ} {xs : List ℤ}
    (ok : valid xs) (sgn : |sign| = 1) (fit : bits ≤ 32*(width-(xs.length-skip)))
    (room : xs.length-skip ≤ width) :
    input width (capture bits sign (xs.drop skip)) ∧
    value (capture bits sign (xs.drop skip)) = sign*(value xs / base^skip)*2^bits := by
  obtain ⟨legal,total⟩ := window xs skip ok
  rw [← total]
  exact captured legal sgn (by simpa using fit) (by simpa using room)

-- A and B are signed raw products on separately shifted grids. With both
-- starts zero this is the common grid. Negation and doubling are applied
-- exactly once, before aligning the column origins.
def atWord (k : ℕ) (xs : List ℤ) := List.replicate k (0:ℤ) ++ xs

theorem separate {m : ℕ} {x y b d : List ℤ} (hx : input m x) (hy : input m y)
    (hb : input m b) (hd : input m d) {s t : ℤ} (hs : |s| ≤ 2) (ht : |t| ≤ 2)
    (i j : ℕ) :
    let terms := addLimbs (atWord i (scale s (mul x y))) (atWord j (scale t (mul b d)))
    Room m terms ∧ value terms =
      base^i*(s*(value x*value y)) + base^j*(t*(value b*value d)) := by
  have widen {a z : List ℤ} {k : ℤ} (ha : input m a) (hz : input m z) (hk : |k| ≤ 2) :
      TileStream.bounded (scale k (mul a z)) (2*(m:ℤ)*(base-1)^2) := by
    rw [mul_assoc]
    intro w hw
    exact (scaled (k := k) (direct_bound ha hz) w hw).trans
      (mul_le_mul_of_nonneg_right hk (by positivity))
  have pos : 0 ≤ 2*(m:ℤ)*(base-1)^2 := by positivity
  constructor
  · rw [Room,show 4*(m:ℤ)*(base-1)^2 = 2*m*(base-1)^2+2*m*(base-1)^2 by ring]
    exact TileStream.add pos pos (TileStream.pad i pos (widen hx hy hs))
      (TileStream.pad j pos (widen hb hd ht))
  · simp only [atWord,value_add,value_shift,scale_value,mul,ordinary,product]

-- Finish forms c = {low, high, 0} and adds or subtracts it from the
-- even 96-bit accumulator. Replace the following odd contribution by
-- zero in this stream only. No product column has been removed.
def together : List ℤ → List ℤ
  | [] => []
  | [x] => [x]
  | x::y::xs => (x+base*y)::0::together xs

theorem together_eq (xs : List ℤ) : value (together xs) = value xs := by
  induction xs using together.induct with
  | case1 => rfl
  | case2 x => rfl
  | case3 x y xs ih =>
    simp only [together,value,ih]
    ring

theorem together_bound {xs : List ℤ} (ok : TileStream.bounded xs (base-1)) :
    TileStream.bounded (together xs) (base^2-1) := by
  induction xs using together.induct with
  | case1 => simp [TileStream.bounded,together]
  | case2 x =>
    intro z hz
    have small := ok z hz
    exact small.trans (by decide : base-1 ≤ base^2-1)
  | case3 x y xs ih =>
    obtain ⟨hx,tail⟩ := List.forall_mem_cons.mp ok
    obtain ⟨hy,rest⟩ := List.forall_mem_cons.mp tail
    rw [together]
    refine List.forall_mem_cons.mpr ⟨?_,List.forall_mem_cons.mpr ⟨by decide,ih rest⟩⟩
    rw [abs_le] at hx hy ⊢
    unfold base at *
    omega

-- The room left by four products also covers a *64-bit* addend in
-- every even column. The 96-bit limit is strict even for a single word.
theorem withConstant {m : ℕ} {xs c : List ℤ} (pos : 0 < m) (size : m ≤ 2^20)
    (h : Room m xs) (hc : TileStream.bounded c (base-1)) :
    let ys := addLimbs xs (together c)
    TileStream.bounded ys (WideCarry.limit m) ∧ WideCarry.limit m < 2^95 ∧
    value ys = value xs + value c := by
  refine ⟨?_,signed96 size,by rw [value_add,together_eq]⟩
  intro z hz
  have nonneg : 0 ≤ 4*(m:ℤ)*(base-1)^2 := by positivity
  apply (TileStream.add nonneg (by decide : 0 ≤ base^2-1) h (together_bound hc) z hz).trans
  unfold WideCarry.limit base
  omega

-- Bridge to the segmented carry without postulating a range check on
-- the already assembled stream. An ordered partition is still required.
theorem finish {m : ℕ} {xs c : List ℤ} (pos : 0 < m) (size : m ≤ 2^20)
    (h : Room m xs) (hc : TileStream.bounded c (base-1)) (blocks : List (List ℤ))
    (cover : blocks.flatten =
      ColumnSegments.adjusted (ColumnFinish.pair (addLimbs xs (together c))) 0) :
    let result := ColumnSegments.resolve blocks 0
    ColumnSegments.join result.1
      (ColumnSegments.halo (ColumnFinish.pair (addLimbs xs (together c))) 0 + result.2) =
        value xs + value c := by
  obtain ⟨bound,_,total⟩ := withConstant pos size h hc
  exact (Carry.exact ⟨m,size,bound,blocks,cover⟩).trans total

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnInput
