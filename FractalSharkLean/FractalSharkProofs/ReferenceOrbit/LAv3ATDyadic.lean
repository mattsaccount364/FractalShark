module

public import FractalSharkProofs.ReferenceOrbit.LAv3ATCases
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat

/-! Integer oracle independent of DirectPrecision.Format. Signs live in
the serialized words, including zero. The fixed unit used for conversion
is the smallest binary64 subnormal. The separately stored HDR exponent
never participates in an IEEE exponent-range check. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ATDyadic
open GPU.Research.DoubleFloat ATCases

def signed (negative : Bool) (n : Nat) : Int := if negative then -(n:Int) else n

/-- Round the absolute numerator on a positive integer grid. -/
def even (n d : Nat) : Nat :=
  let q := n / d
  let t := 2*(n%d)
  if d < t || (t == d && q%2 == 1) then q+1 else q

def roundShift (x : Int) (bits : Nat) : Int :=
  signed (x < 0) (even x.natAbs (1 <<< bits))

def precision (width : Nat) (x : Int) : Int :=
  let shift := x.natAbs.log2 + 1 - width
  roundShift x shift <<< shift

def decode (raw : Nat) : Option Int := do
  let e := (raw >>> 52) % 2048
  guard (raw < 2^64 && e < 2047)
  let m := raw % 2^52
  return signed (raw ≥ 2^63) (if e == 0 then m else (2^52 + m) <<< (e-1))

def rational (n : Int) : ℚ := (n:ℚ)/2^1074

-- Every nonzero binary32 (including its subnormals) is a normal
-- binary64. Reject any illicit low bits rather than silently chopping.
def widen (x : Int) (negativeZero : Bool) : Option Nat := do
  let sign := if x < 0 || (x == 0 && negativeZero) then 2^63 else 0
  if x == 0 then return sign
  let k := x.natAbs.log2
  guard (925 ≤ k && k ≤ 1201)
  let m := x.natAbs >>> (k-52)
  let raw := sign + (k-51)*2^52 + m%2^52
  guard (decode raw == some x && x.natAbs % (1 <<< max 925 (k-23)) == 0)
  return raw

/-- Round to binary32, including gradual underflow. All binary32 lattice
points in this integer representation are multiples of 2^(1074-149). -/
def singleWord (x : Int) : Option Int := do
  let k := max 925 (x.natAbs.log2 - 23)
  let n := roundShift x k <<< k
  guard (n.natAbs < 2^1202)
  return n

-- The residual subtraction and recovered correction are exact by
-- ATGrid.subtraction and ATGrid.renormalize. Only three rounds remain.
def predict (raw : Nat) : Option Component := do
  let x ← decode raw
  let a ← singleWord x
  let b ← singleWord (x-a)
  let h ← singleWord (a+b)
  let l := a+b-h
  -- -0 casts to -0, then -0 + (+0) gives +0. A strictly negative
  -- tiny input instead gives two negative zeros at the first sum.
  return ⟨raw,← widen h (x < 0),← widen l false⟩

def unpack (c : Component) : Option Pair := do
  return ⟨rational (← decode c.high),rational (← decode c.low)⟩

def ulp (raw : Nat) : Nat := 1 <<< (((raw >>> 52) % 2048)-1)

def signedUlps (c : Component) : Option Int := do
  let delta := (← decode c.high) + (← decode c.low) - (← decode c.source)
  let u : Int := ulp c.source
  guard (delta % u == 0)
  return delta/u

/-- Only for finite source words. Compare the integer prediction with
the rational trace and check that a repeated copy has the same value. -/
def crossCheck (raw : Nat) : Bool := Id.run do
  let some z := decode raw | return false
  let x := rational z
  let result := convert x
  match predict raw with
  | none => return result.isNone
  | some c =>
    let some p := unpack c | return false
    let some delta := signedUlps c | return false
    let floor := 1 <<< (1074-150)
    return result == some p && sum2 false p.hi p.lo == some p &&
      delta.natAbs * ulp raw ≤ max floor (8*ulp raw)

/-- A metadata record must match both serialized words and survive
the two copy semantics. The FTZ check here is specific to these inputs. -/
def agrees (c : Component) : Bool := Id.run do
  let some p := unpack c | return false
  return predict c.source == some c && crossCheck c.source && sum2 true p.hi p.lo == some p

end FractalSharkProofs.ReferenceOrbit.ATDyadic
