module

public import FractalSharkProofs.ReferenceOrbit.LosslessArithmetic

/-! Decode the actual native word stream, including the mask, aligned byte
cursor and reversed exceptions. The proof decoder is used directly, with
independent integer arithmetic at the floating-point primitive boundary. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.Lossless.Native

structure Point where
  x : Nat
  y : Nat
  e : Nat
  deriving DecidableEq, Inhabited, Repr, BEq

def ensure (ok : Bool) (reason : String) : Except String Unit :=
  if ok then pure () else throw reason

def item {α : Type} (a : Array α) (i : Nat) : Except String α :=
  match a[i]? with
  | some x => pure x
  | none => throw s!"index {i} exceeds {a.size} elements"

structure Wire where
  method : Method
  direct : Bool
  blockSize : Nat
  physical : Nat
  cx : Nat
  cy : Nat
  fx : Nat
  fy : Nat
  words : Array Nat
  offsets : Array Nat
  spans : Array Nat

def Wire.pair (s : Wire) (w k : Nat) : Except String (Pair w) := do
  let a ← item s.words k
  let b ← if w = 32 then pure (a >>> 32) else item s.words (k+1)
  return ⟨BitVec.ofNat w a, BitVec.ofNat w b⟩

def Wire.byte (s : Wire) (j : Nat) : Except String Byte := do
  return BitVec.ofNat 8 ((← item s.words (j/8)) >>> (8*(j%8)))

def Wire.flags (s : Wire) (start n : Nat) : Except String (List Bool) := do
  if !s.method.masked then return []
  let mut flags := #[]
  for j in [:((s.blockSize+63)/64)] do
    let bits ← item s.words (start+j)
    for k in [:64] do
      let set := bits.testBit k
      if j*64+k < n then flags := flags.push set
      else ensure (!set) "mask has a bit beyond the last transition"
  return flags.toList

/-- Count the literals without making a prediction. Check the seam between
both growing streams before any reverse read. -/
def Wire.corrections (s : Wire) (w first stop n : Nat) : Except String (Stream w) := do
  let flags ← s.flags first n
  let codes := first + if s.method.masked then (s.blockSize+63)/64 else 0
  let mut cursor := 8*codes
  let mut literals := 0
  for j in [:n] do
    if s.method.masked && !flags.getD j false then continue
    let mut wide := s.method == .wide
    if !wide then
      wide := (← s.byte cursor) == widen
      cursor := cursor + 1
    if wide then
      let x ← s.byte cursor
      let y ← s.byte (cursor+1)
      if x == literal && y == literal then literals := literals + 1
      cursor := cursor + 2
  let tail := (cursor+7)/8
  let stride := w/32
  ensure (tail+stride*literals == stop) "correction and literal streams do not meet"
  let mut codesOut := #[]
  for j in [8*codes:cursor] do codesOut := codesOut.push (← s.byte j)
  for j in [cursor:8*tail] do ensure ((← s.byte j) == 0) "nonzero padding"
  let mut reverseWords := #[]
  for j in [:literals] do reverseWords := reverseWords.push (← s.pair w (tail+stride*j))
  return ⟨flags,codesOut.toList,reverseWords.toList⟩

variable {w : Nat}

def point (a : Sample w) (paired : Bool) : Point :=
  let cast := fun x : BitVec w => if paired then (split.split (x.setWidth 64)).toNat else x.toNat
  ⟨cast a.xy.x,cast a.xy.y,a.e.x.toNat + (a.e.y.toNat <<< 32)⟩

def offset (x : Nat) := x % 2^62

def Wire.expand (s : Wire) (w : Nat) (fmt : Bool → Option (Layout w)) (hdr paired : Bool) :
    Except String (Array Point) := do
  ensure (s.blockSize == 32 || s.blockSize == 64 || s.blockSize == 128) "invalid block size"
  let blocks := (s.physical+s.blockSize-1)/s.blockSize
  ensure (s.physical > 0 && s.offsets.size == blocks+1) "wrong block count"
  ensure (offset (← item s.offsets 0) == 0 && (← item s.offsets blocks) == s.words.size)
    "missing initial or final offset"
  let op := arithmetic (w := w) ⟨BitVec.ofNat w s.cx,BitVec.ofNat w s.cy⟩
    ⟨BitVec.ofNat 64 s.fx,BitVec.ofNat 64 s.fy⟩
  let mut result := #[]
  for j in [:blocks] do
    let entry ← item s.offsets j
    let first := offset entry
    let stop := offset (← item s.offsets (j+1))
    ensure (first < stop && stop ≤ s.words.size) "non-monotone block directory"
    let count := min s.blockSize (s.physical - j*s.blockSize)
    let stride := w/32
    let literalStride := stride + hdr.toNat
    let half := entry.testBit 62
    if entry.testBit 63 then
      ensure (!half && stop-first == literalStride*count) "invalid literal extent"
      for k in [:count] do
        let base := first + literalStride*k
        let e ← if hdr then item s.words (base+stride) else pure 0
        let a : Sample w := ⟨← s.pair w base,⟨BitVec.ofNat 32 e,BitVec.ofNat 32 (e >>> 32)⟩⟩
        result := result.push (point a paired)
    else
      ensure ((!half || hdr) && stop-first < literalStride*count) "malformed predictive block"
      let anchor ← s.pair w first
      let stream ← s.corrections w (first+stride) stop (count-1)
      let state := start op s.method anchor
      let some (rest,unused) := decode op s.method (count-1) state stream
        | throw s!"cannot replay block {j}"
      ensure (unused == empty w) "unconsumed correction"
      ensure (encode op s.method state rest == stream) "noncanonical residual or mask"
      for xy in anchor :: rest do
        let a := unfoldPoint (fmt half) xy
        ensure (canPack (fmt half) a && foldPoint (fmt half) a == xy) "noncanonical HDR pair"
        result := result.push (point a paired)
  return result

def Wire.verify (s : Wire) (width : Nat) (hdr paired : Bool) (expected : Array Point) :
    Except String Unit := do
  let dict ← if width = 32 then
      s.expand 32 (fun h => if hdr then some (binary32 h) else none) hdr paired
    else s.expand 64 (fun h => if hdr then some (binary64 h) else none) hdr paired
  ensure (dict.size == s.physical && dict.size ≤ expected.size) "invalid physical count"
  let n := s.spans.size/2
  ensure (2*n == s.spans.size && (!s.direct || n != 0)) "malformed spans"
  if n = 0 then ensure (dict.size == expected.size) "identity span size"
  let key := fun j => s.spans.getD (2*j) 0
  for j in [:n] do
    let a := key j
    let b := if j+1 == n then expected.size else key (j+1)
    let p ← item s.spans (2*j+1)
    ensure ((j != 0 || (a == 0 && p == 0)) && a < b && p + (b-a) ≤ dict.size)
      "invalid physical span"
  -- Check every logical read, using the same upper bound as the theorem.
  for i in [:expected.size] do
    let mut p := i
    if n != 0 then
      let k := upper key i 1 n - 1
      p := (← item s.spans (2*k+1)) + (i-key k)
    let actual ← item dict p
    let raw ← item expected i
    if actual != raw then throw s!"orbit word mismatch at {i} (physical {p}): {repr actual} vs {repr raw}"

end FractalSharkProofs.ReferenceOrbit.Lossless.Native
