module

public import FractalSharkProofs.DirectPrecision.ReturnMap
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Model

/-! A numerical workload generator for the View 5 decimal fixture in
HpSharkFloatTestLib/Tests.cpp. Integer fixed point makes long sweeps practical.
These traces measure the reference recurrence and exponent gaps. They do not
emulate MPIR, CUDA rounding, or compressed output. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.View

open PrecisionEstimate

def center : Parameter :=
  ⟨-5.4820574807047570845821256754673302937669927462288245382444483459499599968089529129972505947379718e-1,
   -5.7757083890360384280510898220185055867555172845825531715837895289573690983215542361901805676878083e-1⟩
def radius : ℚ := 4.01444147896341553391537310767676870110653199358192656e-45
def period := 16045

structure Point where
  x : ℤ
  y : ℤ
  deriving BEq, Repr, Inhabited

def scale (bits : ℕ) : ℤ := 2^bits
def encode (bits : ℕ) (z : Parameter) : Point :=
  ⟨⌊z.x * scale bits⌋, ⌊z.y * scale bits⌋⟩
def decode (bits : ℕ) (z : Point) : Parameter :=
  ⟨z.x / (scale bits : ℚ), z.y / (scale bits : ℚ)⟩
def zero : Point := ⟨0,0⟩
def size (z : Point) := max z.x.natAbs z.y.natAbs
def gap (z : Point) := ((z.x.natAbs.log2 : ℤ) - z.y.natAbs.log2).natAbs
def square (z : Point) := z.x*z.x + z.y*z.y

def update (bits : ℕ) (c z : Point) : Point :=
  ⟨((z.x*z.x - z.y*z.y) >>> bits) + c.x, ((2*z.x*z.y) >>> bits) + c.y⟩

-- Optionally quantize both operands to the derivative grid before multiplying.
def narrow (shift : ℕ) (z : Point) : Point := ⟨z.x >>> shift, z.y >>> shift⟩
def deriv (bits : ℕ) (z d : Point) : Point :=
  ⟨((2*(z.x*d.x - z.y*d.y)) >>> bits) + scale bits, (2*(z.x*d.y + z.y*d.x)) >>> bits⟩

structure Trace where
  samples : ℕ := 0
  steps : ℕ := 0
  nearAt : ℕ := 0
  escapeAt : ℕ := 0
  extraDigits : ℕ := 0
  extraWords : ℕ := 0
  maxGap : ℕ := 0
  nonzeroGaps : ℕ := 0
  deriving Repr

/-- Start after the origin. Test the shadow derivative and escape before
committing a step. A capped trace still performs the last requested update. -/
def render (bits limit : ℕ) : Trace := Id.run do
  let c := encode bits center
  let threshold : ℤ := ⌊2 * radius * scale bits⌋
  let mut z := c
  let mut d : Point := ⟨scale bits,0⟩
  let mut t : Trace := {}
  for i in [:limit] do
    t := {t with samples := i+1}
    if (size z : ℤ)*scale bits < threshold * (size d : ℤ) then
      return {t with nearAt := i+1}
    if square ⟨z.x+c.x,z.y+c.y⟩ > 256 * scale bits ^ 2 then
      return {t with escapeAt := i+1}
    let g := gap z
    -- Both components of c are in (-1,-1/2). The product starts at
    -- 2*(minExponent+1-P), where P is the working mantissa width.
    -- A linear term can extend the carry window even for equal exponents.
    let low := min z.x.natAbs.log2 z.y.natAbs.log2
    let linear := rounds (2*(bits-(low+1))) 32
    t := {t with
      steps := i+1
      extraDigits := t.extraDigits + rounds g 16
      extraWords := t.extraWords + max linear (rounds g 16)
      maxGap := max t.maxGap g
      nonzeroGaps := t.nonzeroGaps + (if g > 0 then 1 else 0)}
    d := deriv bits z d
    z := update bits c z
  return t

def endpoint (bits dBits : ℕ) (c : Point) (refresh : Bool) : Point × Point := Id.run do
  let mut z := zero
  let mut d := zero
  for _ in [:period] do
    if refresh then d := deriv dBits (narrow (bits-dBits) z) d
    z := update bits c z
  return (z,d)

def correction (dBits : ℕ) (z d : Point) : Point :=
  ⟨(scale dBits*(z.x*d.x+z.y*d.y)) / square d,
   (scale dBits*(z.y*d.x-z.x*d.y)) / square d⟩

structure Result where
  candidate : Point
  fresh : ℕ
  frozen : ℕ
  -- log2 of maximum component in fixed point units, zero mapped to 0
  history : List ℕ
  deriving Repr

/-- No success decision on a small update alone. The independent disk test
must accept the returned candidate. The cap also bounds failed trials. -/
def solve (bits dBits goal reuse : ℕ) : Option Result := Id.run do
  if bits < dBits || bits < goal+8 || reuse == 0 then return none
  let mut c := encode bits center
  let mut d := zero
  let mut fresh := 0
  let mut history := []
  for i in [:16] do
    let refresh := i % reuse == 0
    let (z,dNew) := endpoint bits dBits c refresh
    if refresh then
      d := dNew
      fresh := fresh+1
    if d == zero then return none
    let δ := correction dBits z d
    history := history ++ [(size δ).log2]
    c := ⟨c.x-δ.x,c.y-δ.y⟩
    if size δ < 2^(bits-goal-8) then return some ⟨c,fresh,i+1-fresh,history⟩
  return none

end FractalSharkProofs.ReferenceOrbit.GPU.Research.View
