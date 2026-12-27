module

public import Std

/-! Bit-exact lossless orbit storage. A byte stream grows from the front,
and unrepresentable pairs are pushed onto a second stack at the back.
All additions below are word additions. In particular, subtraction across
the binary sign bit does not invoke a floating-point comparison. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.Lossless

inductive Method where
  | fma | fmaBitmap | fixed | wide
  deriving DecidableEq, Repr, Inhabited

def Method.masked (m : Method) : Bool := m == .fixed || m == .fmaBitmap

structure Pair (w : Nat) where
  x : BitVec w
  y : BitVec w
  deriving DecidableEq, Repr, Inhabited

abbrev Byte := BitVec 8
abbrev Nibble := BitVec 4
variable {w : Nat}

/-- The constructor distinguishes a wide escape from a pair of signed bytes.
The wire representation reserves both (-8,-8) and (-128,-128). -/
def widen : Byte := 0x88
def literal : Byte := 0x80

def small (d : Pair w) : Byte := (d.y.setWidth 4) ++ (d.x.setWidth 4)
def shortDelta (w : Nat) (b : Byte) : Pair w :=
  ⟨(b.extractLsb' 0 4).signExtend w, (b.extractLsb' 4 4).signExtend w⟩
def longDelta (w : Nat) (x y : Byte) : Pair w := ⟨x.signExtend w, y.signExtend w⟩
def delta (p a : Pair w) : Pair w := ⟨a.x - p.x, a.y - p.y⟩
def restore (p d : Pair w) : Pair w := ⟨d.x + p.x, d.y + p.y⟩

theorem restore_delta (p a : Pair w) : restore p (delta p a) = a := by
  simp [restore, delta, BitVec.sub_add_cancel]

/-- The host's unsigned bias test selects exactly the sign-extendible values. -/
theorem range32 (d : BitVec 32) :
    (d + 8 < 16 ↔ (d.setWidth 4).signExtend 32 = d) ∧
    (d + 128 < 256 ↔ (d.setWidth 8).signExtend 32 = d) := by
  have bound := d.isLt
  simp [BitVec.lt_def,BitVec.toNat_eq,BitVec.toNat_signExtend,
    BitVec.toNat_add,BitVec.msb_eq_decide,BitVec.toNat_setWidth]
  constructor <;> split <;> omega
theorem range64 (d : BitVec 64) :
    (d + 8 < 16 ↔ (d.setWidth 4).signExtend 64 = d) ∧
    (d + 128 < 256 ↔ (d.setWidth 8).signExtend 64 = d) := by
  have bound := d.isLt
  simp [BitVec.lt_def,BitVec.toNat_eq,BitVec.toNat_signExtend,
    BitVec.toNat_add,BitVec.msb_eq_decide,BitVec.toNat_setWidth]
  constructor <;> split <;> omega

theorem nibbleOrder (x y : Nibble) :
    ((y ++ x : Byte).extractLsb' 0 4 = x) ∧
    ((y ++ x : Byte).extractLsb' 4 4 = y) := by
  exact ⟨BitVec.extractLsb'_append_eq_right, BitVec.extractLsb'_append_eq_left⟩

structure Stream (w : Nat) where
  mask : List Bool
  bytes : List Byte
  back : List (Pair w)
  deriving DecidableEq, Repr, Inhabited

def putWide (p a : Pair w) (tail : Stream w) : Stream w :=
  let d := delta p a
  let x := d.x.setWidth 8
  let y := d.y.setWidth 8
  if longDelta w x y = d ∧ ¬ (x = literal ∧ y = literal) then
    {tail with bytes := x :: y :: tail.bytes}
  else
    {tail with bytes := literal :: literal :: tail.bytes, back := tail.back ++ [a]}

def popWide (p : Pair w) (s : Stream w) : Option (Pair w × Stream w) :=
  match s.bytes with
  | x :: y :: rest =>
    if x = literal ∧ y = literal then
      match s.back.reverse with
      | [] => none
      | a :: more => some (a, ⟨s.mask, rest, more.reverse⟩)
    else
      some (restore p (longDelta w x y), {s with bytes := rest})
  | _ => none

theorem wide_correct (p a : Pair w) (s : Stream w) :
    popWide p (putWide p a s) = some (a,s) := by
  unfold putWide
  dsimp only
  split
  · rename_i h
    simp [popWide,h.2,h.1,restore_delta]
  · simp [popWide]

def putCode (m : Method) (p a : Pair w) (s : Stream w) : Stream w :=
  if m = .wide then putWide p a s
  else
    let b := small (delta p a)
    if b ≠ widen ∧ shortDelta w b = delta p a then
      {s with bytes := b :: s.bytes}
    else
      let wide := putWide p a s
      {wide with bytes := widen :: wide.bytes}

def popCode (m : Method) (p : Pair w) (s : Stream w) : Option (Pair w × Stream w) :=
  if m = .wide then popWide p s
  else
    match s.bytes with
    | [] => none
    | b :: rest =>
      if b = widen then popWide p {s with bytes := rest}
      else some (restore p (shortDelta w b), {s with bytes := rest})

theorem code_correct (m : Method) (p a : Pair w) (s : Stream w) :
    popCode m p (putCode m p a s) = some (a,s) := by
  by_cases hw : m = .wide
  · simp [putCode,popCode,hw,wide_correct]
  simp only [putCode,ite_eq_right hw]
  split
  · rename_i h
    simp [popCode,hw,h.1,h.2,restore_delta]
  · simp [popCode,hw]
    exact wide_correct p a s

def put (m : Method) (p a : Pair w) (s : Stream w) : Stream w :=
  if m.masked then
    if p = a then {s with mask := false :: s.mask}
    else {putCode m p a s with mask := true :: s.mask}
  else putCode m p a s

def pop (m : Method) (p : Pair w) (s : Stream w) : Option (Pair w × Stream w) :=
  if m.masked then
    match s.mask with
    | [] => none
    | false :: bits => some (p,{s with mask := bits})
    | true :: bits => popCode m p {s with mask := bits}
  else popCode m p s

theorem code_mask (m : Method) (p a : Pair w) (s : Stream w) :
    (putCode m p a s).mask = s.mask := by
  unfold putCode putWide
  dsimp only
  repeat' first | rfl | split

theorem correction_exact (m : Method) (p a : Pair w) (s : Stream w) :
    pop m p (put m p a s) = some (a,s) := by
  by_cases hm : m.masked = true
  · by_cases h : p = a
    · simp [put,pop,hm,h]
    · have hr : {putCode m p a s with mask := s.mask} = putCode m p a s := by
        rw [← code_mask m p a s]
      simp [put,pop,hm,h,hr,code_correct]
  · simp [put,pop,hm,code_correct]

end FractalSharkProofs.ReferenceOrbit.Lossless
