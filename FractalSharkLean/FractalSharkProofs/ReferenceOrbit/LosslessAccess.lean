module

public import FractalSharkProofs.ReferenceOrbit.LosslessBlocks

/-! Word layout, arbitrary entry points and bounded replay. The directory indexes
physical blocks. No access to the tail of another block is needed. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.Lossless

variable {w : Nat}

/-- Bit zero describes the first transition, never the anchor. The last
word is zero-padded. Both masked predictors use this ordering. -/
def maskWord (bits : List Bool) (j : Nat) :=
  (BitVec.ofBoolListLE (bits.drop (64*j))).setWidth 64

theorem mask_read (bits : List Bool) (i : Nat) :
    (maskWord bits (i/64)).getLsbD (i%64) = bits.getD i false := by
  simp [maskWord, Nat.mod_lt i (by decide : 0 < 64),
    BitVec.getLsbD_ofBoolListLE, List.getD, List.getElem?_drop, Nat.div_add_mod]

theorem mask_count (op : Arithmetic w) (m : Method) (s : State w) (xs : List (Pair w)) :
    (encode op m s xs).mask.length = if m.masked then xs.length else 0 := by
  induction xs generalizing s with
  | nil => simp [encode,empty]
  | cons a xs ih =>
    simp only [encode, put]
    split
    · split <;> simp_all
    · rw [code_mask]
      simp_all

theorem header_fields (offset : BitVec 64) (raw half : Bool)
    (h : offset < 0x4000000000000000) :
    let flags := (bif raw then (0x8000000000000000 : BitVec 64) else 0) |||
      (bif half then (0x4000000000000000 : BitVec 64) else 0)
    let header := offset ||| flags
    header &&& 0x3fffffffffffffff = offset ∧
      header.getLsbD 63 = raw ∧ header.getLsbD 62 = half := by
  dsimp only
  have lt : offset.toNat < 2^62 := h
  have hi := (BitVec.toNat_lt_iff_getLsbD_eq_false 62 (by decide)).mp lt
  have rawBit : offset.getLsbD 63 = false := hi 1
  have halfBit : offset.getLsbD 62 = false := hi 0
  have low : offset &&& 0x3fffffffffffffff = offset := by
    apply BitVec.toNat_inj.mp
    rw [BitVec.toNat_and]
    change offset.toNat &&& (2^62-1) = offset.toNat
    rw [Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt lt]
  rw [BitVec.and_or_distrib_right,low]
  simp only [BitVec.getLsbD_or,rawBit,halfBit]
  cases raw <;> cases half <;> simp

theorem pair_lanes (x y : BitVec 32) :
    let word := x.setWidth 64 ||| (y.setWidth 64 <<< 32)
    word.setWidth 32 = x ∧ (word >>> 32).setWidth 32 = y := by
  dsimp only
  constructor <;> apply BitVec.eq_of_getLsbD_eq <;> intro i hi
  · simp [hi]
  · have below : 32+i < 64 := by omega
    simp [hi,below]

/-- The forward byte cursor never reaches the reversed literal words.
Offsets and literal lengths count 64-bit words, not sample pairs. -/
theorem no_overlap (forward literals : Nat) :
    forward ≤ 8*((forward+7)/8 + literals) - 8*literals ∧
    8*((forward+7)/8 + literals) - 8*literals < forward+8 := by omega

def finish (op : Arithmetic w) (m : Method) : State w → List (Pair w) → State w
  | s, [] => s
  | s, a::xs => finish op m (correct op m (predict op m s) a) xs

/-- Sequential access preserves the precise unread correction stream and
guard-bit state. A jump can stop before all remaining bytes are decoded. -/
theorem replay_prefix (op : Arithmetic w) (m : Method) (s : State w)
    (front rest : List (Pair w)) :
    decode op m front.length s (encode op m s (front ++ rest)) =
      some (front,encode op m (finish op m s front) rest) := by
  induction front generalizing s with
  | nil => rfl
  | cons x xs ih => simp [encode, decode, correction_exact, ih, finish]

def atBlock (op : Arithmetic w) (m : Method) (fmt : Option (Layout w))
    (i : Nat) : Block w → Option (Sample w)
  | .raw xs => xs[i]?
  | .packed a n data => do
    guard (i ≤ n)
    let (tail,_) ← decode op m i (start op m a) data
    ((a :: tail)[i]?).map (unfoldPoint fmt)

theorem atBlock_exact (op : Arithmetic w) (m : Method) (fmt : Option (Layout w))
    (valid : ValidFormat fmt) (worthwhile : Bool) (xs : List (Sample w)) (i : Nat) :
    atBlock op m fmt i (pack op m fmt worthwhile xs) = xs[i]? := by
  cases xs with
  | nil => rfl
  | cons a tail =>
    simp only [pack]
    split
    · rename_i h
      let f := foldPoint fmt
      have all := List.all_eq_true.mp (Bool.and_eq_true_iff.mp h).2
      by_cases hi : i ≤ tail.length
      · have step := replay_prefix op m (start op m (f a))
          ((tail.take i).map f) ((tail.drop i).map f)
        rw [List.length_map, List.length_take, Nat.min_eq_left hi,
          ← List.map_append, List.take_append_drop] at step
        change atBlock op m fmt i (.packed (f a) tail.length
          (encode op m (start op m (f a)) (tail.map f))) = _
        have elem : ((a :: tail.take i).map f)[i]? = ((a :: tail).map f)[i]? := by
          rw [List.getElem?_map, List.getElem?_map]
          cases i with
          | zero => rfl
          | succ j => simp
        have full : (a :: tail).map (unfoldPoint fmt ∘ f) = a :: tail := by
          exact (List.map_congr_left fun x hx => point_exact fmt x valid (all x hx)).trans
            (List.map_id _)
        simp only [atBlock,guard,hi,ite_true,pure,bind,Option.bind,step]
        rw [← List.map_cons, elem, ← List.getElem?_map, List.map_map,full]
      · have bound : (a::tail).length ≤ i := by simp; omega
        simp [atBlock,guard,hi,List.getElem?_eq_none bound]
    · rfl

/-- The directory can independently choose a normalization and literal
fallback for each block. The final block can have just one sample. -/
structure Codec (w : Nat) where
  op : Arithmetic w
  method : Method
  blockSize : Nat
  sizes : blockSize = 32 ∨ blockSize = 64 ∨ blockSize = 128
  format : Nat → Option (Layout w)
  valid : ∀ j, ValidFormat (format j)
  predictive : Nat → Bool

def Codec.store (c : Codec w) (xs : List (Sample w)) (j : Nat) :=
  pack c.op c.method (c.format j) (c.predictive j)
    ((xs.drop (c.blockSize * j)).take c.blockSize)

def Codec.read (c : Codec w) (blocks : Nat → Block w) (i : Nat) :=
  let j := i/c.blockSize
  atBlock c.op c.method (c.format j) (i%c.blockSize) (blocks j)

theorem bounded_replay (c : Codec w) (i : Nat) :
    i % c.blockSize ≤ 127 ∧ i % c.blockSize < c.blockSize := by
  have hs := c.sizes
  have hm := Nat.mod_lt i (by omega : 0 < c.blockSize)
  omega

theorem physical_exact (c : Codec w) (xs : List (Sample w)) (i : Nat) :
    c.read (c.store xs) i = xs[i]? := by
  simp only [Codec.read,Codec.store,atBlock_exact _ _ _ (c.valid _),List.getElem?_take,
    ite_eq_left (bounded_replay c i).2,List.getElem?_drop,Nat.div_add_mod]

end FractalSharkProofs.ReferenceOrbit.Lossless
