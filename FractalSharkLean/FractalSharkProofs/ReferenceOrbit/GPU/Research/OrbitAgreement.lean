module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnSegments
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Qualification
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.NativeWord
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The cooperative Direct and NTT paths have different products and carry
representations. Compare them on a common aligned grid, before the native
normalizer. Signed digits include the operand sign, so the square proof
also covers negative coordinates. No assertion about CUDA scheduling or
about recovering the exact real orbit from a finite mantissa is needed. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.OrbitAgreement
open FusedCarry ParallelCarry Products Finset

-- An empty lane contributes zero. A zero-extended dot product is the
-- interval [max(0,k+1-|b|), min(k,|a|-1)] in HpShark::DirectConvolution::Convolve.
def dot (a b : List ℤ) (k : ℕ) :=
  ∑ i ∈ range (k+1), word a i * word b (k-i)

theorem outside {a b : List ℤ} {i k : ℕ} (h : a.length ≤ i ∨ b.length ≤ k-i) :
    word a i * word b (k-i) = 0 := by
  rcases h with h | h <;> simp [word, List.getElem?_eq_none h]

-- The span includes the four padding columns and is always even. Undo
-- interleaving explicitly so both coverage and uniqueness hold at the ends.
def column (m i : ℕ) := if i%2 = 0 then i/2 else 2*m+3-i/2
def rank (m k : ℕ) := if k < m+2 then 2*k else 2*(2*m+3-k)+1

theorem interleave (m i : ℕ) (inRange : i < 2*m+4) :
    column m i < 2*m+4 ∧ rank m (column m i) = i ∧
    rank m i < 2*m+4 ∧ column m (rank m i) = i := by
  unfold rank column
  split_ifs <;> omega

theorem lanes {i j k m : ℕ} (hi : i < m) (hj : j < m) (diagonal : i+j = k) :
    let first := k+1-m
    first ≤ i ∧ i ≤ min k (m-1) ∧
    (∀ lane turn : ℕ, lane < 32 → (first+lane+32*turn = i ↔
      lane = (i-first)%32 ∧ turn = (i-first)/32)) ∧
    (i < j ↔ 2*i < k) ∧ (i = j ↔ k%2 = 0 ∧ i = k/2) := by
  dsimp only
  refine ⟨by omega,by omega,fun _ _ _ => by omega,by omega,by omega⟩

theorem dot_eq (a b : List ℤ) (k : ℕ) : dot a b k = diagonal a b k := by
  induction a generalizing k with
  | nil => simp [dot,word,diagonal]
  | cons x xs ih =>
    have head : (if k < b.length then x * word b k else 0) = x * word b k := by
      split
      · rfl
      · rename_i h
        simp [word, List.getElem?_eq_none (Nat.le_of_not_lt h)]
    unfold dot
    rw [sum_range_succ']
    cases k with
    | zero => rw [diagonal, head]; simp [word]
    | succ k =>
      rw [diagonal,head,← ih]
      simp [dot, word, add_comm]

-- Each strict off-diagonal pair is accumulated once, then doubled.
-- A middle product exists precisely on even-numbered columns.
def half (a : List ℤ) (k : ℕ) :=
  ∑ i ∈ range (k+1), if 2*i < k then word a i * word a (k-i) else 0

def middle (a : List ℤ) (k : ℕ) :=
  if k%2 = 0 ∧ k/2 < a.length then word a (k/2) * word a (k/2) else 0

def square (a : List ℤ) (k : ℕ) := 2 * half a k + middle a k

theorem symmetry (a : List ℤ) (k : ℕ) : square a k = dot a a k := by
  have upper : half a k =
      ∑ i ∈ range (k+1), if k < 2*i then word a i * word a (k-i) else 0 := by
    unfold half
    rw [← sum_range_reflect]
    apply sum_congr rfl
    intro i hi
    have hi' := mem_range.mp hi
    rw [Nat.add_sub_cancel, show k-(k-i) = i by omega, mul_comm (word a (k-i))]
    split_ifs <;> first | rfl | omega
  have center : middle a k =
      ∑ i ∈ range (k+1), if 2*i = k then word a i * word a (k-i) else 0 := by
    rw [sum_eq_single (k/2)]
    · unfold middle
      by_cases h : 2*(k/2) = k
      · rw [ite_eq_left h, show k-k/2 = k/2 by omega]
        by_cases len : k/2 < a.length
        · rw [ite_eq_left ⟨by omega,len⟩]
        · rw [ite_eq_right (by tauto)]
          simp [word,List.getElem?_eq_none (Nat.le_of_not_lt len)]
      · rw [ite_eq_right h,ite_eq_right (by omega)]
    · intro i _ ne
      exact ite_eq_right (by omega)
    · intro h
      exact (h (mem_range.mpr (by omega))).elim
  rw [square,two_mul,center,upper]
  conv_lhs => lhs; lhs; rw [← upper,half]
  rw [← sum_add_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rcases lt_trichotomy (2*i) k with h | h | h <;> simp [h]
    <;> split_ifs <;> omega

def columns (a b : List ℤ) (f : ℕ → ℤ) :=
  (List.range (convolution a b).length).map f

theorem ordinary (a b : List ℤ) : columns a b (dot a b) = convolution a b := by
  apply List.ext_getElem
  · simp [columns]
  · intro i _ hi
    simp [columns, dot_eq, diagonal_eq, word, hi]

theorem symmetric (a : List ℤ) : columns a a (square a) = convolution a a := by
  rw [funext (symmetry a), ordinary]

theorem positional (a : List ℤ) : value a = decode base a := by
  induction a with
  | nil => rfl
  | cons x xs ih => rw [value,decode,ih]

theorem product (a b : List ℤ) : value (convolution a b) = value a * value b := by
  simp only [positional, product_value_radix]

-- Scaling shifts only the remainder within a 32-bit column. The quotient
-- appends zeroes at the low end, so a large offset need not enlarge a column.
def scale (factor : ℤ) (xs : List ℤ) := xs.map (factor * ·)

theorem scale_value (factor : ℤ) (xs : List ℤ) :
    value (scale factor xs) = factor * value xs := by
  induction xs with
  | nil => simp [scale,value]
  | cons x xs ih =>
    change value (factor*x :: scale factor xs) = _
    rw [value,ih,value]
    ring

noncomputable def align (offset : ℕ) (c : ℤ) (xs : List ℤ) :=
  addLimbs (List.replicate (offset/32) 0 ++ scale (2^(offset%32)) xs) (ParallelOrbit.linear c)

theorem align_value (offset : ℕ) (c : ℤ) (xs : List ℤ) :
    value (align offset c xs) = value xs * 2^offset + c := by
  rw [align, value_add, value_shift, scale_value, (ParallelOrbit.linear_spec c).1,
    show base = 2^32 by decide, ← pow_mul, ← mul_assoc, ← pow_add,
    show 32*(offset/32) + offset%32 = offset by omega, mul_comm]

-- Work that is actually covered by the segmented finish. The caller has
-- to discharge both the column range and the ordered halo partition.
structure Carry (xs : List ℤ) where
  limbs : ℕ
  size : limbs ≤ 2^20
  ok : TileStream.bounded xs (WideCarry.limit limbs)
  blocks : List (List ℤ)
  cover : blocks.flatten = ColumnSegments.adjusted (ColumnFinish.pair xs) 0

def Carry.out {xs : List ℤ} (c : Carry xs) : ℤ :=
  let result := ColumnSegments.resolve c.blocks 0
  ColumnSegments.join result.1 (ColumnSegments.halo (ColumnFinish.pair xs) 0 + result.2)

theorem Carry.exact {xs : List ℤ} (c : Carry xs) : c.out = value xs :=
  (ColumnSegments.publish c.size c.ok c.blocks c.cover).trans (ColumnFinish.exact_total c.size c.ok)

variable {w s m u : ℕ}

-- NTT words can be signed and packed at a different radix. The condition
-- is equality of the two represented integers on the common exponent grid.
structure Digits (w : ℕ) (src : Published.Source s m u) where
  xs : List ℤ
  same : value xs = decode (2^w) src.words

def mul (a b : List ℤ) := columns a b (dot a b)
def sqr (a : List ℤ) := columns a a (square a)

-- Bound every signed product column directly from the input digits.
-- m is the padded length (active words plus the eight alignment words).
-- Multiplying by a small sign or by two happens before the carry.
def input (m : ℕ) (xs : List ℤ) :=
  xs.length ≤ m ∧ TileStream.bounded xs (base-1)

theorem scaled {xs : List ℤ} {k b : ℤ} (h : TileStream.bounded xs b) :
    TileStream.bounded (scale k xs) (|k| * b) := by
  intro z hz
  obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hz
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (h x hx) (abs_nonneg k)

theorem convolution_bound {x y : List ℤ}
    (hx : TileStream.bounded x (base-1)) (hy : TileStream.bounded y (base-1)) :
    TileStream.bounded (convolution x y) (x.length*(base-1)^2) := by
  induction x with
  | nil => simp [convolution,TileStream.bounded]
  | cons a xs ih =>
    obtain ⟨ha,tail⟩ := List.forall_mem_cons.mp hx
    have lo : TileStream.bounded (y.map (a * ·)) ((base-1)^2) := by
      intro t ht
      rw [sq]
      exact (scaled (k := a) hy t ht).trans
        (mul_le_mul_of_nonneg_right ha (by decide : 0 ≤ base-1))
    have ge : 0 ≤ (xs.length:ℤ)*(base-1)^2 := by positivity
    have hi : TileStream.bounded (0 :: convolution xs y) (xs.length*(base-1)^2) :=
      List.forall_mem_cons.mpr ⟨by simpa using ge,ih tail⟩
    rw [convolution,List.length_cons,Nat.cast_add,Nat.cast_one,add_mul,one_mul,add_comm]
    exact TileStream.add (sq_nonneg _) ge lo hi

theorem direct_bound {m : ℕ} {x y : List ℤ} (hx : input m x) (hy : input m y) :
    TileStream.bounded (mul x y) (m*(base-1)^2) := by
  rw [mul,ordinary]
  exact fun t ht => (convolution_bound hx.2 hy.2 t ht).trans
    (mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hx.1) (sq_nonneg _))

def Room (m : ℕ) (xs : List ℤ) := TileStream.bounded xs (4*m*(base-1)^2)

theorem streams {m : ℕ} {x y b d : List ℤ} (hx : input m x) (hy : input m y)
    (hb : input m b) (hd : input m d) :
    Room m (addLimbs (sqr x) (scale (-1) (sqr y))) ∧
    Room m (scale 2 (mul x y)) ∧
    Room m (scale 2 (addLimbs (mul x b) (scale (-1) (mul y d)))) ∧
    Room m (scale 2 (addLimbs (mul x d) (mul y b))) := by
  let p := (m:ℤ)*(base-1)^2
  have pos : 0 ≤ p := by unfold p; positivity
  have minus {xs : List ℤ} (h : TileStream.bounded xs p) :
      TileStream.bounded (scale (-1) xs) p := by simpa using (scaled (k := -1) h)
  have dbl {xs : List ℤ} (h : TileStream.bounded xs (p+p)) :
      Room m (scale 2 xs) := by
    rw [Room,show 4*(m:ℤ)*(base-1)^2 = |(2:ℤ)| * (p+p) by
      rw [abs_of_pos (by decide : (0:ℤ) < 2)]; unfold p; ring]
    exact scaled h
  have same (a : List ℤ) : sqr a = mul a a := by rw [sqr,mul,symmetric,ordinary]
  rw [same,same]
  refine ⟨?_,dbl (fun t ht => (direct_bound hx hy t ht).trans (by change p ≤ p+p; omega)),
    dbl (TileStream.add pos pos (direct_bound hx hb) (minus (direct_bound hy hd))),
    dbl (TileStream.add pos pos (direct_bound hx hd) (direct_bound hy hb))⟩
  intro t ht
  apply (TileStream.add pos pos (direct_bound hx hx) (minus (direct_bound hy hy)) t ht).trans
  rw [show 4*(m:ℤ)*(base-1)^2 = 4*p by unfold p; ring]
  omega

-- Alignment of complete words is padding. Fractional offsets require
-- the separate alignment proof or a bound for the post-shift stream.
theorem room {m : ℕ} {xs : List ℤ} (h : Room m xs) (start : ℕ) (c : ℤ) :
    TileStream.bounded (align (32*start) c xs) (WideCarry.limit m) := by
  have constant : TileStream.bounded (ParallelOrbit.linear c) (base-1) := by
    intro x hx
    obtain ⟨i,hi,rfl⟩ := List.getElem_of_mem hx
    have small := (ParallelOrbit.linear_spec c).2 i
    simp only [word,List.getElem?_eq_getElem hi,Option.getD_some] at small
    unfold base
    rw [abs_le]
    omega
  simp only [align,Nat.mul_mod_right,pow_zero,scale,one_mul,List.map_id_fun']
  have pos : 0 ≤ 4*(m:ℤ)*(base-1)^2 := by positivity
  intro x hx
  apply (TileStream.add pos (by decide : 0 ≤ base-1) (TileStream.pad _ pos h) constant x hx).trans
  unfold WideCarry.limit base
  omega

theorem signed96 {m : ℕ} (h : m ≤ 2^20) : WideCarry.limit m < 2^95 := by
  unfold WideCarry.limit base
  omega

noncomputable section

structure Render (a : Published.Frame w s m u) where
  x : Digits w a.x
  y : Digits w a.y
  re : Carry (align a.offset a.cx (addLimbs (sqr x.xs) (scale (-1) (sqr y.xs))))
  im : Carry (align a.offset a.cy (scale 2 (mul x.xs y.xs)))

theorem render {a : Published.Frame w s m u} (t : Render a) (q : ParallelOrbit.Schedule) :
    (t.re.out,t.im.out) = a.execute q := by
  rw [Published.step, Published.Frame.ideal, t.re.exact, t.im.exact, align_value, align_value]
  simp only [mul,sqr,value_add,scale_value,ordinary,symmetric,product,t.x.same,t.y.same]
  congr 1 <;> ring

structure Slope (a : Published.Frame w s m u) (t : Render a)
    (b d : Published.Source s m u) (shift : ℕ) (one : ℤ) where
  dx : Digits w b
  dy : Digits w d
  re : Carry (align shift one (scale 2
    (addLimbs (mul t.x.xs dx.xs) (scale (-1) (mul t.y.xs dy.xs)))))
  im : Carry (align shift 0 (scale 2
    (addLimbs (mul t.x.xs dy.xs) (mul t.y.xs dx.xs))))

theorem newton {a : Published.Frame w s m u} {t : Render a}
    {b d : Published.Source s m u} {shift : ℕ} {one : ℤ}
    (z : Slope a t b d shift one) (q : ParallelOrbit.Schedule)
    (safe : 4*m*(u*u) ≤ (Montgomery.prime-1)/2) :
    ((t.re.out,t.im.out),(z.re.out,z.im.out)) =
      (a.execute q, Qualification.tangent a b d q shift one) := by
  rw [render t q,Qualification.derivative a b d q shift one safe,
    z.re.exact,z.im.exact,align_value,align_value]
  simp only [mul,value_add,scale_value,ordinary,product,t.x.same,t.y.same,z.dx.same,z.dy.same]
  congr 2 <;> ring

-- A step can publish just the orbit or the orbit with its first derivative.
-- The exponent is the signed unit exponent for the aligned integers.
-- The observer can include HDR curvature, escape tests and chunk state
-- provided it uses the same update on these normalized words.
structure Grid where
  bits : ℕ
  realUnit : ℤ
  imagUnit : ℤ

abbrev Pair := NativeWord.Word × NativeWord.Word

def Grid.pack (g : Grid) (x : ℤ × ℤ) : Pair :=
  (NativeWord.pack g.bits g.realUnit x.1, NativeWord.pack g.bits g.imagUnit x.2)

inductive Job (α : Type)
  | orbit {w s m u : ℕ} {a : Published.Frame w s m u}
      (t : Render a) (g : Grid) (store : Pair → α)
  | endpoint {w s m u : ℕ} {a : Published.Frame w s m u} {t : Render a}
      {b d : Published.Source s m u} {shift : ℕ} {one : ℤ}
      (z : Slope a t b d shift one) (safe : 4*m*(u*u) ≤ (Montgomery.prime-1)/2)
      (g h : Grid) (store : Pair → Pair → α)

variable {α β : Type}
def step (path : Option ParallelOrbit.Schedule) : Job α → α
  | .orbit (a := a) t g store =>
    store (g.pack (match path with
      | none => (t.re.out,t.im.out)
      | some q => a.execute q))
  | .endpoint (a := a) (t := t) (b := b) (d := d) (shift := shift) (one := one) z _ g h store =>
    let both := match path with
      | none => ((t.re.out,t.im.out),(z.re.out,z.im.out))
      | some q => (a.execute q,Qualification.tangent a b d q shift one)
    store (g.pack both.1) (h.pack both.2)

theorem packed (j : Job α) (p : Option ParallelOrbit.Schedule) : step p j = step none j := by
  cases p with
  | none => rfl
  | some q =>
    cases j with
    | orbit t g store => simp only [step,render t q]
    | endpoint z safe g h store =>
      exact congrArg (fun both : (ℤ × ℤ) × (ℤ × ℤ) => store (g.pack both.1) (h.pack both.2))
        (newton z q safe).symm

-- A missing job stops the stream before publication. A route can depend
-- on the current normalized state and change on any step, including a
-- checkpoint boundary. Equality includes every emitted sample.
def run (issue : α → Option (Job α)) (sample : α → β)
    (choose : α → Option ParallelOrbit.Schedule) : ℕ → α → List β × α
  | 0,x => ([],x)
  | n+1,x =>
    match issue x with
    | none => ([],x)
    | some j =>
      let y := step (choose x) j
      let rest := run issue sample choose n y
      (sample y :: rest.1,rest.2)

theorem trajectory (issue : α → Option (Job α)) (sample : α → β)
    (left right : α → Option ParallelOrbit.Schedule) (n : ℕ) (x : α) :
    run issue sample left n x = run issue sample right n x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    rw [run,run]
    cases h : issue x with
    | none => rfl
    | some j => simp only [packed j (left x),packed j (right x),ih]

end
end FractalSharkProofs.ReferenceOrbit.GPU.Research.OrbitAgreement
