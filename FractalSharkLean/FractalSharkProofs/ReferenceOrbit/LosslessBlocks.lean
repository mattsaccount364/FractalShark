module

public import FractalSharkProofs.ReferenceOrbit.LosslessWords

/-! Fold and restore the original exponent words, then replay the byte stream
from an independently addressable anchor. Rounding is parameterized at the
primitive operation boundary. No accuracy assumption on the predictor is needed. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.Lossless

variable {w : Nat}

structure Sample (w : Nat) where
  xy : Pair w
  e : Pair 32
  deriving DecidableEq, Repr, Inhabited

/-- Width-dependent constants used by both HDR normalization conventions. -/
structure Layout (w : Nat) where
  fraction : Nat
  expMask : BitVec w
  range : BitVec 32
  bias : BitVec 32
  deriving Repr, Inhabited

def binary32 (half : Bool) : Layout 32 :=
  ⟨23, 0x7f800000, 254, bif half then 126 else 127⟩
def binary64 (half : Bool) : Layout 64 :=
  ⟨52, 0x7ff0000000000000, 2046, bif half then 1022 else 1023⟩

def zeroExp : BitVec 32 := 0xf0000000
def signMask (w : Nat) : BitVec w := (1 : BitVec w) <<< (w - 1)

def Layout.field (l : Layout w) (x : BitVec w) : BitVec 32 :=
  ((x &&& l.expMask) >>> l.fraction).setWidth 32
def Layout.move (l : Layout w) (x : BitVec w) (e : BitVec 32) :=
  (x &&& ~~~l.expMask) ||| (e.setWidth w <<< l.fraction)
def Layout.normal (l : Layout w) (x : BitVec w) (e : BitVec 32) : Bool :=
  bif x &&& ~~~signMask w == 0 then e == zeroExp
  else l.field x == l.bias && decide (0 < e + l.bias) && decide (e + l.bias ≤ l.range)
def Layout.fold (l : Layout w) (x : BitVec w) (e : BitVec 32) :=
  bif x &&& ~~~signMask w == 0 then x else l.move x (e+l.bias)
def Layout.expand (l : Layout w) (x : BitVec w) : BitVec w × BitVec 32 :=
  let zero := x &&& ~~~signMask w == 0
  (bif zero then x else l.move x l.bias, bif zero then zeroExp else l.field x - l.bias)

def Reversible (l : Layout w) : Prop :=
  ∀ x e, l.normal x e = true → l.expand (l.fold x e) = (x,e)

-- The two exponent fields differ only in the position and number
-- of bits. Verify these parameters for each native layout below.
private structure ExponentField (l : Layout w) (k : Nat) : Prop where
  size : l.fraction + k + 1 = w
  fits : k < 32
  limit : l.range.toNat < 2^k
  mask : l.expMask = ((BitVec.allOnes k).setWidth w <<< l.fraction)
  disjoint : ~~~signMask w &&& l.expMask = l.expMask

variable {l : Layout w} {k : Nat}

private theorem high_zero (a : BitVec 32) (fit : k < 32) (h : a.toNat < 2^k)
    {i : Nat} (le : k ≤ i) : a.getLsbD i = false := by
  have vanish := (BitVec.toNat_lt_iff_getLsbD_eq_false k fit).mp h (i-k)
  rwa [Nat.add_sub_of_le le] at vanish

private theorem move_bit (f : ExponentField l k) (x : BitVec w) (e : BitVec 32)
    (valid : e.toNat < 2^k) (i : Nat) (hi : i < w) :
    (l.move x e).getLsbD i = if l.fraction ≤ i ∧ i < l.fraction+k then
        e.getLsbD (i-l.fraction) else x.getLsbD i := by
  simp only [Layout.move,f.mask,BitVec.getLsbD_or,BitVec.getLsbD_and,BitVec.getLsbD_not,
    BitVec.getLsbD_shiftLeft,BitVec.getLsbD_setWidth,BitVec.getLsbD_allOnes,decide_eq_true hi,
    Bool.true_and]
  have sub : i-l.fraction < w := by omega
  by_cases low : i < l.fraction
  · simp [low,show ¬l.fraction ≤ i by omega]
  · by_cases inside : i < l.fraction+k
    · simp [sub,low,show i-l.fraction < k by omega,inside,Nat.le_of_not_gt low]
    · rw [high_zero e f.fits valid (show k ≤ i-l.fraction by omega)]
      simp [show ¬ i-l.fraction < k by omega,inside]

private theorem field_bit (f : ExponentField l k) (x : BitVec w) (i : Nat) (hi : i < 32) :
    (l.field x).getLsbD i = (decide (i < k) && x.getLsbD (l.fraction+i)) := by
  simp only [Layout.field,f.mask,BitVec.getLsbD_ushiftRight,BitVec.getLsbD_setWidth,
    BitVec.getLsbD_and,BitVec.getLsbD_shiftLeft,BitVec.getLsbD_allOnes,
    decide_eq_true hi,Bool.true_and]
  have size := f.size
  by_cases h : i < k
  · simp [h,show l.fraction+i < w by omega,show i < w by omega]
  · simp [h]

private theorem field_move (f : ExponentField l k) (x : BitVec w) (e : BitVec 32)
    (valid : e.toNat < 2^k) : l.field (l.move x e) = e := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [field_bit f _ _ hi]
  have size := f.size
  by_cases h : i < k
  · rw [move_bit f _ _ valid _ (by omega)]
    simp [h]
  · simp [h,high_zero e f.fits valid (Nat.le_of_not_gt h)]

private theorem restore_field (f : ExponentField l k) (x : BitVec w) (e : BitVec 32)
    (valid : e.toNat < 2^k) : l.move (l.move x e) (l.field x) = x := by
  have fieldRange : (l.field x).toNat < 2^k := by
    apply (BitVec.toNat_lt_iff_getLsbD_eq_false k f.fits).mpr
    intro j
    by_cases h : k+j < 32
    · rw [field_bit f _ _ h]
      simp [show ¬k+j < k by omega]
    · exact BitVec.getLsbD_of_ge _ _ (Nat.le_of_not_gt h)
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [move_bit f _ _ fieldRange _ hi,move_bit f _ _ valid _ hi]
  split
  · rename_i h
    have fits := f.fits
    rw [field_bit f _ _ (by omega),Nat.add_sub_of_le h.1]
    simp [show i-l.fraction < k by omega]
  · rfl

private theorem reversible_field (f : ExponentField l k) : Reversible l := by
  intro x e h
  by_cases hz : (x &&& ~~~signMask w == 0) = true
  · simp only [Layout.normal,hz,Bool.cond_true,beq_iff_eq] at h
    simp only [Layout.fold,Layout.expand,hz,Bool.cond_true,h]
  · have no : (x &&& ~~~signMask w == 0) = false := Bool.eq_false_iff.mpr hz
    simp only [Layout.normal,no,Bool.cond_false,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at h
    have bound := Nat.lt_of_le_of_lt (BitVec.le_def.mp h.2) f.limit
    have keep := field_move f x _ bound
    have nonzero : (l.move x (e+l.bias) &&& ~~~signMask w) ≠ 0 := by
      intro bad
      have maskZero : l.move x (e+l.bias) &&& l.expMask = 0 := by
        calc
          _ = l.move x (e+l.bias) &&& (~~~signMask w &&& l.expMask) := by rw [f.disjoint]
          _ = 0 := by
            rw [← BitVec.and_assoc,bad]
            simp
      simp [Layout.field,maskZero] at keep
      have positive := h.1.2
      rw [← keep] at positive
      exact (BitVec.lt_irrefl _) positive
    have pair := restore_field f x _ bound
    rw [h.1.1] at pair
    have nz : (l.move x (e+l.bias) &&& ~~~signMask w == 0) = false :=
      Bool.eq_false_iff.mpr (fun h => nonzero (eq_of_beq h))
    simp only [Layout.fold,Layout.expand,no,nz,Bool.cond_false,pair,keep,BitVec.add_sub_cancel]

theorem hdr32 (half : Bool) : Reversible (binary32 half) := by
  apply reversible_field (k := 8)
  cases half <;> constructor <;> decide +kernel

theorem hdr64 (half : Bool) : Reversible (binary64 half) := by
  apply reversible_field (k := 11)
  cases half <;> constructor <;> decide +kernel

/-- Plain words have no exponent side channel. Noncanonical zeros,
mixed normalizations and unrepresentable HDR exponents select literals. -/
def canPack (fmt : Option (Layout w)) (a : Sample w) : Bool :=
  match fmt with
  | none => a.e == ⟨0,0⟩
  | some l => l.normal a.xy.x a.e.x && l.normal a.xy.y a.e.y

def foldPoint (fmt : Option (Layout w)) (a : Sample w) : Pair w :=
  match fmt with
  | none => a.xy
  | some l => ⟨l.fold a.xy.x a.e.x, l.fold a.xy.y a.e.y⟩

def unfoldPoint (fmt : Option (Layout w)) (a : Pair w) : Sample w :=
  match fmt with
  | none => ⟨a,⟨0,0⟩⟩
  | some l =>
    let x := l.expand a.x
    let y := l.expand a.y
    ⟨⟨x.1,y.1⟩,⟨x.2,y.2⟩⟩

def ValidFormat (fmt : Option (Layout w)) : Prop :=
  match fmt with
  | none => True
  | some l => Reversible l

theorem point_exact (fmt : Option (Layout w)) (a : Sample w)
    (h : ValidFormat fmt) (ok : canPack fmt a) :
    unfoldPoint fmt (foldPoint fmt a) = a := by
  cases fmt with
  | none =>
    simp [canPack] at ok
    simp [foldPoint,unfoldPoint,← ok]
  | some l =>
    change Reversible l at h
    simp [canPack] at ok
    simp [foldPoint,unfoldPoint,h _ _ ok.1,h _ _ ok.2]

/-- Trusted scalar operations. An implementation must provide the same
round-to-nearest operations at encode and decode, including subnormal inputs.
The fixed center comes from the high precision reference, not the FMA center. -/
structure Arithmetic (w : Nat) where
  fma : BitVec w → BitVec w → BitVec w → BitVec w
  twice : BitVec w → BitVec w
  quantize : BitVec w → BitVec 64
  project : BitVec 64 → BitVec w
  greater : BitVec w → BitVec w → Bool
  center : Pair w
  fixedCenter : Pair 64

structure State (w : Nat) where
  xy : Pair w
  q : Pair 64
  deriving DecidableEq, Repr, Inhabited

def product (shift : Nat) (a b : BitVec 64) : BitVec 64 :=
  let p := (a.signExtend 128) * (b.signExtend 128)
  ((p >>> shift).setWidth 64) + ((p >>> (shift-1)).setWidth 64 &&& 1)

-- Extracting the middle 64 bits of a signed product cannot reach its
-- sign extension. The word split is independent of the carry rule.
private theorem middle (hi lo : BitVec 64) (s : Nat) (limit : s ≤ 64) :
    (hi <<< (64-s)) ||| (lo >>> s) = ((hi ++ lo) >>> s).setWidth 64 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i bound
  simp only [BitVec.getLsbD_or,BitVec.getLsbD_shiftLeft,BitVec.getLsbD_ushiftRight,
    BitVec.getLsbD_setWidth,BitVec.getLsbD_append,decide_eq_true bound,Bool.true_and]
  by_cases h : s+i < 64
  · have lt : i < 64-s := by omega
    simp [h,lt]
  · have ge : ¬i < 64-s := by omega
    have eq : i - (64-s) = s+i-64 := by omega
    rw [BitVec.getLsbD_of_ge lo _ (by omega)]
    simp [h,ge,eq]

private theorem lowShift (p : BitVec 128) (s : Nat) (limit : s ≤ 64) :
    (p.sshiftRight s).setWidth 64 = (p >>> s).setWidth 64 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i bound
  have below : s+i < 128 := by omega
  have small : ¬128 ≤ i := by omega
  simp only [BitVec.getLsbD_setWidth,BitVec.getLsbD_sshiftRight,BitVec.getLsbD_ushiftRight,
    ite_eq_left below,decide_eq_false small,Bool.not_false,Bool.true_and]

-- Adding half a quantum rounds the retained quotient by precisely one
-- when the highest discarded bit is set. Wrapping the 128-bit addition
-- cannot affect the low 64 retained bits when the shift is at most 64.
private theorem rounded (p lo s : Nat) (h : p % 2^64 = lo) (le : s+1 ≤ 64) :
    (p / 2^(s+1) + lo / 2^s % 2) % 2^64 =
    (p + 2^s) % 2^128 / 2^(s+1) % 2^64 := by
  have low : lo / 2^s % 2 = p / 2^s % 2 := by
    rw [← h, ← Nat.mod_mul_right_div_self, ← Nat.pow_succ,
        Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 le),Nat.pow_succ,
        Nat.mod_mul_right_div_self]
  have pow : 2^128 = 2^(s+1) * 2^(127-s) := by
    rw [← Nat.pow_add]
    congr 1
    omega
  rw [low,pow,Nat.mod_mul_right_div_self,
      Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (show 64 ≤ 127-s by omega))]
  congr 1
  rw [Nat.pow_succ,← Nat.div_div_eq_div_mul,← Nat.div_div_eq_div_mul,
      Nat.add_div_right _ (Nat.two_pow_pos _)]
  generalize p / 2^s = q
  omega

private theorem halfCarry (hi lo : BitVec 64) (s : Nat) (limit : s+1 ≤ 64) :
    ((hi <<< (64-(s+1))) ||| (lo >>> (s+1))) + ((lo >>> s) &&& (1 : BitVec 64)) =
      ((((hi ++ lo : BitVec 128) + ((1 : BitVec 128) <<< s)).sshiftRight (s+1)).setWidth 64) := by
  have lower : (hi ++ lo).toNat % 2^64 = lo.toNat := by
    rw [BitVec.toNat_append_eq_mul_add,Nat.mul_comm,Nat.mul_add_mod,Nat.mod_eq_of_lt lo.isLt]
  have bias : ((1 : BitVec 128) <<< s).toNat = 2^s := by
    rw [BitVec.toNat_shiftLeft,show (1 : BitVec 128).toNat = 1 from rfl,
      Nat.one_shiftLeft,Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide) (by omega))]
  rw [middle hi lo (s+1) limit,lowShift _ _ limit]
  apply BitVec.toNat_inj.mp
  simp only [BitVec.toNat_add,BitVec.toNat_setWidth,BitVec.toNat_and,BitVec.toNat_ushiftRight,
    Nat.shiftRight_eq_div_pow,Nat.mod_add_mod,show (1 : BitVec 64).toNat = 1 from rfl,
    Nat.and_one_is_mod,bias]
  exact rounded _ _ _ lower limit

/-- The cross-word shift has the same low 64 bits as signed rounding with
a positive half quantum. The carry into the high word is included. -/
theorem product_halves (hi lo : BitVec 64) :
    (((hi <<< 3) ||| (lo >>> 61)) + ((lo >>> 60) &&& (1 : BitVec 64)) =
      ((((hi ++ lo : BitVec 128) + ((1 : BitVec 128) <<< 60)).sshiftRight 61).setWidth 64)) ∧
    (((hi <<< 4) ||| (lo >>> 60)) + ((lo >>> 59) &&& (1 : BitVec 64)) =
      ((((hi ++ lo : BitVec 128) + ((1 : BitVec 128) <<< 59)).sshiftRight 60).setWidth 64)) := by
  exact ⟨halfCarry hi lo 60 (by decide),halfCarry hi lo 59 (by decide)⟩

def adjust (op : Arithmetic w) (q : BitVec 64) (predict actual : BitVec w) : BitVec 64 :=
  let mag := actual &&& ~~~signMask w
  let f := if w = 32 then 23 else 52
  let bias := if w = 32 then 127 else 1023
  let lower := (mag &&& ((1 <<< f)-1)) == 0 && decide ((predict &&& ~~~signMask w) < mag)
  let shift := (mag >>> f).toNat + 61 - (bias+f+1+lower.toNat)
  let center := op.quantize actual
  let off : BitVec 64 := (1 <<< shift) - 2
  if predict == actual then q
  else if (mag > (BitVec.ofNat w (bias+1) <<< f)) then 0
  else if shift ≤ 1 then center
  else if op.greater predict actual then center+off else center-off

def start (op : Arithmetic w) (m : Method) (a : Pair w) : State w :=
  ⟨a,if m = .fixedBitmap then ⟨op.quantize a.x,op.quantize a.y⟩ else ⟨0,0⟩⟩

def predict (op : Arithmetic w) (m : Method) (s : State w) : State w :=
  if m = .fixedBitmap then
    let x := s.q.x
    let y := s.q.y
    let a := product 61 (x+y) (x-y) + op.fixedCenter.x
    let b := product 60 x y + op.fixedCenter.y
    ⟨⟨op.project a, op.project b⟩,⟨a,b⟩⟩
  else
    let x := s.xy.x
    let y := s.xy.y
    ⟨⟨op.fma x x (op.fma (y ^^^ signMask w) y op.center.x),
       op.fma (op.twice x) y op.center.y⟩,s.q⟩

def correct (op : Arithmetic w) (m : Method) (p : State w) (a : Pair w) : State w :=
  if m = .fixedBitmap then
    ⟨a,⟨adjust op p.q.x p.xy.x a.x,adjust op p.q.y p.xy.y a.y⟩⟩
  else ⟨a,p.q⟩

/-- An omitted correction retains the predictor's guard bits. -/
theorem exact_hit (op : Arithmetic w) (m : Method) (p : State w) :
    correct op m p p.xy = p := by
  simp [correct,adjust]

def empty (w : Nat) : Stream w := ⟨[],[],[]⟩

def encode (op : Arithmetic w) (m : Method) : State w → List (Pair w) → Stream w
  | _, [] => empty w
  | s, a :: more =>
    let p := predict op m s
    put m p.xy a (encode op m (correct op m p a) more)

def decode (op : Arithmetic w) (m : Method) :
    Nat → State w → Stream w → Option (List (Pair w) × Stream w)
  | 0, _, data => some ([], data)
  | n+1, s, data => do
    let p := predict op m s
    let (a,rest) ← pop m p.xy data
    let (tail,unused) ← decode op m n (correct op m p a) rest
    return (a :: tail,unused)

theorem replay (op : Arithmetic w) (m : Method) (s : State w) (xs : List (Pair w)) :
    decode op m xs.length s (encode op m s xs) = some (xs,empty w) := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    simp [decode, encode, correction_exact, ih]

inductive Block (w : Nat) where
  | raw (words : List (Sample w))
  | packed (anchor : Pair w) (count : Nat) (data : Stream w)

def pack (op : Arithmetic w) (m : Method) (fmt : Option (Layout w))
    (worthwhile : Bool) (xs : List (Sample w)) : Block w :=
  match xs with
  | [] => .raw []
  | a :: tail =>
    if worthwhile && (a::tail).all (canPack fmt) then
      let anchor := foldPoint fmt a
      .packed anchor tail.length (encode op m (start op m anchor) (tail.map (foldPoint fmt)))
    else .raw (a::tail)

def unpack (op : Arithmetic w) (m : Method) (fmt : Option (Layout w)) :
    Block w → List (Sample w)
  | .raw xs => xs
  | .packed a n data =>
    match decode op m n (start op m a) data with
    | some (tail,_) => (a::tail).map (unfoldPoint fmt)
    | none => []

theorem block_exact (op : Arithmetic w) (m : Method) (fmt : Option (Layout w))
    (valid : ValidFormat fmt) (worthwhile : Bool) (xs : List (Sample w)) :
    unpack op m fmt (pack op m fmt worthwhile xs) = xs := by
  cases xs with
  | nil => rfl
  | cons a tail =>
    simp only [pack]
    split
    · rename_i h
      have ha := (Bool.and_eq_true_iff.mp h).2
      have all := List.all_eq_true.mp ha
      have step := replay op m (start op m (foldPoint fmt a)) (tail.map (foldPoint fmt))
      rw [List.length_map] at step
      simp only [unpack,step,List.map_cons,point_exact fmt a valid (all a (by simp)),
        List.map_map,List.cons.injEq,true_and]
      exact List.map_congr_left (fun x hx => point_exact fmt x valid (all x (by simp [hx]))) |>.trans
        (List.map_id tail)
    · rfl

end FractalSharkProofs.ReferenceOrbit.Lossless
