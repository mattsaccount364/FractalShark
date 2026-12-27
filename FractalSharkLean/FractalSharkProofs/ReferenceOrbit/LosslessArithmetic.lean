module

public import FractalSharkProofs.ReferenceOrbit.LosslessRenderer

/-! Integer-only replay of the finite arithmetic used by predictive blocks
and paired publication. The native trace provides the already rounded center.
No native floating-point operation or host FMA is used by this checker. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.Lossless.Native

open FractalSharkProofs.ReferenceOrbit.Lossless

/-- Signed dyadic. A separate sign retains negative zero. -/
structure Dyadic where
  negative : Bool
  magnitude : Nat
  power : Int
  deriving Repr, Inhabited

def Dyadic.negate (x : Dyadic) : Dyadic := {x with negative := !x.negative}

def Dyadic.intAt (x : Dyadic) (p : Int) : Int :=
  let m : Int := x.magnitude <<< (x.power - p).toNat
  if x.negative then -m else m

def Dyadic.plus (x y : Dyadic) : Dyadic :=
  let p := min x.power y.power
  let n := x.intAt p + y.intAt p
  ⟨if n == 0 then x.negative && y.negative else decide (n < 0),n.natAbs,p⟩

def Dyadic.times (x y : Dyadic) : Dyadic :=
  ⟨x.negative != y.negative,x.magnitude*y.magnitude,x.power+y.power⟩

/-- Round the magnitude at grid 2^p to nearest, ties to even. -/
def Dyadic.nearest (x : Dyadic) (p : Int) : Nat :=
  if p ≤ x.power then x.magnitude <<< (x.power-p).toNat
  else
    let s := (p - x.power).toNat
    let whole := x.magnitude >>> s
    let half := (1:Nat) <<< (s-1)
    let tail := x.magnitude - (whole <<< s)
    if tail > half ∨ tail = half ∧ whole % 2 = 1 then whole+1 else whole

def fraction (w : Nat) := if w = 32 then 23 else 52
def bias (w : Nat) := if w = 32 then 127 else 1023
def infinity (w : Nat) : Nat := (2*bias w + 1) <<< fraction w

variable {w : Nat}

def unpackFloat (word : BitVec w) : Dyadic :=
  let f := fraction w
  let a := (word &&& ~~~signMask w).toNat
  let field := a >>> f
  let hidden := (1:Nat) <<< f
  ⟨word.msb,a % hidden + (if field = 0 then 0 else hidden),
    (max 1 field : Nat) - (bias w : Int) - f⟩

def packFloat (w : Nat) (x : Dyadic) : BitVec w :=
  let sign := if x.negative then signMask w else 0
  if x.magnitude = 0 then sign
  else
    let e := max (1 - (bias w : Int)) (x.power + x.magnitude.log2)
    let significand := x.nearest (e - fraction w)
    -- Include the hidden bit by biasing the exponent one bin low.
    -- A carry out of the significand then increments the field naturally.
    let field := (e + bias w - 1).toNat <<< fraction w
    sign ||| BitVec.ofNat w (min (infinity w) (field + significand))

def addFloat (a b : BitVec w) :=
  packFloat w ((unpackFloat a).plus (unpackFloat b))

def subFloat (a b : BitVec w) :=
  packFloat w ((unpackFloat a).plus (unpackFloat b).negate)

def fused (a b c : BitVec w) :=
  packFloat w (((unpackFloat a).times (unpackFloat b)).plus (unpackFloat c))

def quantize (a : BitVec w) : BitVec 64 :=
  let x := unpackFloat a
  let q := x.nearest (-61)
  if (a &&& ~~~signMask w).toNat > (bias w + 1) <<< fraction w then 0
  else if x.negative then -BitVec.ofNat 64 q else BitVec.ofNat 64 q

def project (w : Nat) (a : BitVec 64) :=
  packFloat w ⟨a.msb,a.toInt.natAbs,-61⟩

def greater (a b : BitVec w) : Bool :=
  let d := (unpackFloat a).plus (unpackFloat b).negate
  !d.negative && d.magnitude != 0

def arithmetic (center : Pair w) (fixedCenter : Pair 64) : Arithmetic w :=
  ⟨fused,fun a => addFloat a a,quantize,project w,greater,center,fixedCenter⟩

def split : SplitOps :=
  ⟨fun a => packFloat 32 (unpackFloat a),fun a => packFloat 64 (unpackFloat a),
    subFloat,addFloat,subFloat⟩

variable {i : Nat}

/-- All sizes accepted by the native writer. The normalization is
selected per block. A false predictive decision always permits literals.
These specializations supply the layout proofs and arithmetic themselves. -/
structure Encoding (w : Nat) where
  center : Pair w
  fixedCenter : Pair 64
  method : Method
  size : Nat
  allowed : size = 32 ∨ size = 64 ∨ size = 128
  hdr : Bool
  half : Nat → Bool
  predictive : Nat → Bool

def codec32 (e : Encoding 32) : Codec 32 where
  op := arithmetic e.center e.fixedCenter
  method := e.method
  blockSize := e.size
  sizes := e.allowed
  format j := if e.hdr then some (binary32 (e.half j)) else none
  valid := by
    intro j
    split
    · exact hdr32 _
    · trivial
  predictive := e.predictive

def codec64 (e : Encoding 64) : Codec 64 where
  op := arithmetic e.center e.fixedCenter
  method := e.method
  blockSize := e.size
  sizes := e.allowed
  format j := if e.hdr then some (binary64 (e.half j)) else none
  valid := by
    intro j
    split
    · exact hdr64 _
    · trivial
  predictive := e.predictive

/-- Native float and HDR float preserve their component words exactly. -/
theorem rendered32 (r : Renderer 32 i) (cfg : Settings i) (e : Encoding 32) (u : Upload)
    (guess : Strategy (Sample 32)) (storage : Storage 32 i) (xs : List (Sample 32))
    (width : Counter i) :
    compressed {r with sample := id} cfg (codec32 e) u guess storage xs =
      raw {r with sample := id} cfg xs :=
  rendered_words_exact _ _ _ _ _ _ _ width

/-- Paired kernels use exactly the same split as the independent word
replay. Construction still consumes the binary64 source before this split. -/
def deliver64 (r : Renderer 64 i) (paired : Bool) :=
  {r with sample := if paired then split.publish else id}

theorem rendered64 (r : Renderer 64 i) (cfg : Settings i) (e : Encoding 64) (u : Upload)
    (paired : Bool) (guess : Strategy (Sample 64)) (storage : Storage 64 i)
    (xs : List (Sample 64)) (width : Counter i) :
    compressed (deliver64 r paired) cfg (codec64 e) u guess storage xs =
      raw (deliver64 r paired) cfg xs :=
  rendered_words_exact _ _ _ _ _ _ _ width

end FractalSharkProofs.ReferenceOrbit.Lossless.Native
