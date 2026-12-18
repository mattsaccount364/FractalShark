module

public import FractalSharkProofs.ReferenceOrbit.LAv3ATTable

/-! Exact score intervals and a one-sided projection witness. The
executable comparisons keep construction, storage and final algebra
separate. All errors here are in coefficient space. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ATReplay
open ATDyadic

-- Accumulate guaranteed radial loss. Work at 120 fractional bits
-- so rounding down once per factor loses less than 2^-106 in total.
def weightUnit : Nat := 1 <<< 120
def lossBound (o : Orbit) : Except String Nat := do
  let mut sum := 0
  for i in [1:steps] do
    let z := o.zs[i]!
    let raw := (z.map (chop 53)).sq
    let lower := z.sq.sqrt - o.maxRadius
    unless raw != 0 && (lower+o.maxRadius)^2 ≤ z.sq && raw ≤ lower^2 do
      throw s!"cannot establish loss at {i}"
    let t := (lower^2-raw)*weightUnit/raw
    unless (weightUnit+t)*raw ≤ weightUnit*lower^2 do throw "bad loss bound"
    sum := sum+t
  return sum

-- Round down the conservative witness S/(2*(1+S)) in parts per
-- quadrillion. Recheck the strict sufficient test after rounding.
def lossPPQ (s : Nat) : Except String Nat := do
  let k := s*10^15 / (2*(weightUnit+s))
  unless k < 10^15 && weightUnit*10^30 < (weightUnit+s)*(10^15-k)^2 do
    throw "radial loss test"
  return k

-- Compute the exact component residual without another rounding.
-- A residual here uses units of 2^(-2*grid).
def exactMul (a b : Z) : Z :=
  ⟨a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x,a.exactGrid && b.exactGrid⟩
def lift (p : Z) : Z := p.map (· <<< grid)
def residual (a b out : Z) : Nat := ((exactMul a b).sub (lift out)).mag

/-- An enclosure of the exact field, in the same units as the replay. -/
structure Box where
  c : Z
  radius : Nat
  deriving Inhabited

-- Both controls exclude binade transitions, with explicit significand
-- widths for each coordinate (including trailing bits equal to zero).
def box (name : String) : Option Box := do
  let c ← ATCases.controls.find? (fun t => t.key == name && t.width == 96)
  let ok (x e : Int) := 2^95 < x.natAbs && x.natAbs < 2^96 && 0 < (grid:Int)+e
  guard (ok c.re c.reShift && ok c.im c.imShift)
  let s := (grid + max c.reShift c.imShift - 1 : Int).toNat
  return ⟨controlZ c,1 <<< s⟩

-- Recover A from the 96-bit enclosure of h = 1/A. Bound |h*a-1|
-- by its real and imaginary residuals plus the input box. Theorem
-- CriticalOrder.inverse then gives |A-a| ≤ 2*error*|a|. Use the
-- one-norm of a to avoid rounding a square root.
def reference (guess : Z) : Option (Array Box) := do
  let p ← box "RefC"
  let q ← box "CCoeff"
  let h ← box "InvZCoeff"
  let ax := guess.x.natAbs + guess.y.natAbs
  let err := 2*(residual guess h.c one + ax*h.radius)
  guard (2*err ≤ scale^2)
  let r := (2*err*ax + scale^2-1) / scale^2
  return #[⟨guess,r⟩,p,q,h]

-- Bound the score on both sides, including denominator uncertainty.
-- A lower bound alone is allowed when testing the wide controls.
def interval (b : Box) (y : Z) : String :=
  let gap := (b.c.sub y).mag
  let low := (b.c.mag - b.radius) / (gap+b.radius)
  let k := low.log2
  if low == 0 then "unresolved"
  else if b.c.mag + b.radius < ((gap-b.radius) <<< (k+1)) then toString k
  else s!"≥{k}"

def report (ref : Array Box) (f : Frame) :=
  String.intercalate " " (ref.zipWith interval f.parts).toList

-- Every candidate here has ordinary mantissas. Confirm this before
-- using the exponent-invariant pair sum, including its small tail.
def storePair (f : Frame) : Option Frame := do
  let cast (x : Int) :=
    let hi := precision 24 x
    hi + precision 24 (x-hi)
  for z in f.parts do
    guard z.exactGrid
    let e := z.mag.log2
    for x in [z.x,z.y] do
      let tail := x-precision 24 x
      guard (x != 0 && e ≤ x.natAbs.log2+126 && (tail == 0 || e ≤ tail.natAbs.log2+126))
  return f.map cast

-- Check all other derived fields without assuming threshold selection.
-- The two minimum operations in CreateAT can only be checked here for
-- consistency with their observed limiting branches.
def scalar (x : Int) : Z := point x 0
def derived (p : Arithmetic) (f : Frame) : Array Z :=
  let norm (z : Z) :=
    let rn := precision p.width
    fromProduct (rn (rn (z.x*z.x) + rn (z.y*z.y))) 0 z.exactGrid
  let limit : Z := scalar (1 <<< (grid+32))
  let d := f.coeff.mag
  let k := 2*grid+32 - d.log2 - p.width
  let cutoff := scalar (even (1 <<< (2*grid+32-k)) d <<< k)
  #[cutoff,limit,f.ref,f.a,f.coeff,f.inv,p.mul (p.mul f.coeff f.coeff) f.inv,
    p.mul f.coeff f.inv,norm f.coeff,norm f.ref,limit]

def allFields (p : Arithmetic) (f : Frame) : Bool := Id.run do
  let target := derived p f
  if target.size != ATCases.view28.size then return false
  for field in ATCases.view28, z in target do
    if !z.exactGrid then return false
    for c in field.parts, coord in [z.x,z.y] do
      let some x := decode c.source | return false
      let k := (1074-grid : Int)-field.exponent
      if k < 0 || coord <<< k.toNat != x then return false
  return true

end FractalSharkProofs.ReferenceOrbit.ATReplay
