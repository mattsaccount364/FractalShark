import FractalSharkProofs.ReferenceOrbit.GPU.Research.Renderer
import FractalSharkProofs.ReferenceOrbit.GPU.Research.ReplayMargin

/-! lake env lean --run StudyFormats.lean [length]
    Each sample is rounded independently for storage. Direct orbits instead
    feed their *own* rounded output into the next update. At the common
    decimal center the coordinates start after the pixel map. The CPU
    finite-mantissa model assumes exact HDR scale changes and no dropped
    terms. It enters at z₁=c with a zero counter. GPU starts at z₀=0.
    Report the orbit index and the returned unit-stride count separately.
    Native norm sums assume separate products without FMA contraction. -/

open FractalSharkProofs.ReferenceOrbit
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open FractalSharkProofs.DirectPrecision
open PrecisionEstimate (Parameter)
open DoubleFloat (single double Pair)
namespace StudyFormats

local instance : Inhabited Parameter := ⟨⟨0,0⟩⟩
local instance : Inhabited ReplayMargin.Sample := ⟨⟨default,false⟩⟩

def bin (x : ℚ) : ℤ :=
  let e := (x.num.natAbs.log2:ℤ) - x.den.log2
  if |x| < pow2 e then e-1 else e

def transfer (x : ℚ) (hdr : Bool) : Option (ℚ × ℚ × ℚ) := do
  let k := if hdr && x != 0 then pow2 (bin x) else 1
  let d ← double.checked (x/k)
  let a ← single.checked d
  let b ← DoubleFloat.convert (x/k)
  return (k*a,k*DoubleFloat.value b,k*d)

structure Direct where
  point : Parameter
  first : Nat := 0
  escape : Nat := 0
  worst : ℚ := 0
  deriving Inhabited

def roundParam (f : Format) (p : Parameter) : Parameter := ⟨f.round p.x,f.round p.y⟩

def device (f : Format) (c z : Parameter) : Parameter :=
  let rd := Renderer.down f
  ⟨rd (z.x*z.x+rd (-z.y*z.y+c.x)),rd (2*z.x*z.y+c.y)⟩

def liftPair (p : Parameter) : Option (Pair × Pair) := do
  return (← DoubleFloat.convert p.x,← DoubleFloat.convert p.y)

def pairValue (p : Pair × Pair) : Parameter := ⟨DoubleFloat.value p.1,DoubleFloat.value p.2⟩

def pairStep (f : Bool) (c z : Pair × Pair) : Option (Pair × Pair) := do
  let xx ← DoubleFloat.square f z.1
  let yy ← DoubleFloat.square f z.2
  let xy ← DoubleFloat.mul f z.1 z.2
  let twice := DoubleFloat.Pair.mk (← DoubleFloat.times f xy.hi 2) (← DoubleFloat.times f xy.lo 2)
  return (← DoubleFloat.add f (← DoubleFloat.sub f xx yy) c.1,← DoubleFloat.add f twice c.2)

-- Test the candidate directly. A rejected point needs no further recurrence.
def pairInside (f : Bool) (z : Pair × Pair) : Option Bool := do
  let norm ← DoubleFloat.add f (← DoubleFloat.square f z.1) (← DoubleFloat.square f z.2)
  return decide (DoubleFloat.value norm < 4)

def record (s : Direct) (next ideal : Parameter) (inside : Bool) (i : Nat) : Direct :=
  if !inside then {s with escape := i} else
  let e := Attribution.upper (ReturnMap.sub next ideal)
  ⟨next, if s.first == 0 && e > 1/2^16 then i else s.first,0,max e s.worst⟩

def run (n : Nat) : IO Unit := do
  let c := View.center
  let some pc := liftPair c | throw (IO.userError "input")
  let mut pairs : Array (Pair × Pair) := Array.replicate 2 (⟨0,0⟩,⟨0,0⟩)
  let mut states : Array Direct := Array.replicate 6 {point := ⟨0,0⟩}
  let mut w := Attribution.origin
  let mut worst : Array ℚ := Array.replicate 6 0
  let mut same : Array Nat := #[0,0]
  let mut exceed : Array Nat := #[0,0]
  for k in [:n] do
    w := Attribution.advance ⟨512⟩ c w
    for j in [:2] do
      for x in [w.z.x,w.z.y] do
        let some (a,b,d) := transfer x (j == 1) | throw (IO.userError "conversion")
        if b == d then same := same.set! j (same[j]!+1)
        if |b-x| > |d-x|+2*w.e then exceed := exceed.set! j (exceed[j]!+1)
        for (t,y) in [(0,a),(1,b),(2,d)] do
          let l := j*3+t
          worst := worst.set! l (max worst[l]! (|x-y|+w.e))
    for j in [:6] do
      let s := states[j]!
      if s.escape != 0 then continue
      if j < 4 then
        let f := if j % 2 == 0 then single else double
        let p := roundParam f c
        let z := s.point
        let some y := if j < 2 then f.step p z else some (device f p z)
          | throw (IO.userError "overflow")
        states := states.set! j (record s y w.z (f.round (f.round (y.x*y.x) + f.round (y.y*y.y)) < 4) (k+1))
      else
        let some xy := pairStep (j == 5) pc pairs[j-4]! | throw (IO.userError "pair")
        let some inside := pairInside (j == 5) xy | throw (IO.userError "pair norm")
        pairs := pairs.set! (j-4) xy
        states := states.set! j (record s (pairValue xy) w.z inside (k+1))
  IO.println s!"View5 samples={n} witness radius bin={bin w.e}"
  for j in [:2] do
    IO.println s!"HDR={j} absolute error upper-bound bins [32,2x32,64]={((worst.extract (3*j) (3*j+3)).map bin)} samePairDouble={same[j]!}/{2*n} definitelyWorsePair={exceed[j]!}"
  for (name,j) in ["CPU_HDR32_mantissa","CPU64","GPU32rd","GPU64rd","GPU2x32","GPU2x32ftz"].zipIdx do
    let s := states[j]!
    let observed := if s.escape == 0 then "no exit observed" else
      s!"exitIndex={s.escape} publishedCount={s.escape-1}"
    IO.println s!"{name} firstL1Above2^-16={s.first} {observed} largestL1Bin={bin s.worst}"
-- Isolate the effect of storage on feedback by projecting both the
-- reference and each new delta to one of three HDR formats. Between
-- stores arithmetic is exact. In the two-step LA control only the
-- first step retains delta squared, so the neglected term is known.
def storeHDR (kind : Nat) (p : Parameter) : Option Parameter := do
  let project := fun x => do
    let (a,b,d) ← transfer x true
    return if kind == 0 then a else if kind == 1 then b else d
  return ⟨← project p.x,← project p.y⟩

def perturbation (n : Nat) : IO Unit := do
  let dc : Parameter := ⟨View.radius/4,-View.radius/8⟩
  let pixel := ReturnMap.add View.center dc
  let mut reference := Attribution.origin
  let mut exactPixel := Attribution.origin
  let mut states : Array Parameter := Array.replicate 6 ⟨0,0⟩
  let mut first : Array Nat := Array.replicate 6 0
  let mut worst : Array ℚ := Array.replicate 6 0
  let mut differing : Array Nat := Array.replicate 2 0
  for i in [:n] do
    let z := reference.z
    reference := Attribution.advance ⟨512⟩ View.center reference
    exactPixel := Attribution.advance ⟨512⟩ pixel exactPixel
    let ideal := ReturnMap.sub exactPixel.z reference.z
    -- Each component is bounded by the Euclidean witness radius.
    -- Use twice the sum of the radii for the L1 discrepancy.
    let err := 2*(exactPixel.e+reference.e)
    let mut errors : Array ℚ := #[]
    for j in [:6] do
      let save := storeHDR (j%3)
      let some a := save z | throw (IO.userError "reference")
      let some b := save dc | throw (IO.userError "pixel offset")
      let old := states[j]!
      let linear := ReturnMap.add a a
      let factor := if j ≥ 3 && i%2 == 1 then linear else ReturnMap.add linear old
      let raw := ReturnMap.add (ReturnMap.mul old factor) b
      let some next := save raw | throw (IO.userError "delta")
      states := states.set! j next
      let e := Attribution.upper (ReturnMap.sub ideal next)
      errors := errors.push e
      if first[j]! == 0 && e > err + (Attribution.upper ideal+err)/2^16 then
        first := first.set! j (i+1)
      worst := worst.set! j (max worst[j]! (e+err))
    for j in [:2] do
      if errors[3*j+1]! > errors[3*j+2]!+2*err then
        differing := differing.set! j (differing[j]!+1)
  IO.println s!"View5 n={n} projected HDR [32,2x32,64] PT then two-step LA firstRelativeAbove2^-16={first} peakL1BoundBins={worst.map bin} definitelyWorsePair={differing}"

-- Make the comparison to an exact critical orbit independent of a
-- particular backend. Missing interior steps and changed flags are
-- negative tests. An uncertain decision never counts as agreement.
def certify (r : ReplayMargin.Rule) (c : Parameter) (limit : ℕ)
    (events : Array ReplayMargin.Sample) : IO Bool := do
  if events.isEmpty then throw (IO.userError "no attempts")
  let read := fun xs => ReplayMargin.replay ⟨384⟩ r c xs limit 0 ⟨0,0⟩ 0
  let some (n,escaped) := read events.toList | return false
  unless n+escaped.toNat == events.size && escaped == events.back!.escaped do
    throw (IO.userError "wrong count projection")
  let head := events[0]!
  if (read ({head with escaped := !head.escaped} :: events.toList.drop 1)).isSome ||
      (read events.toList.dropLast).isSome then throw (IO.userError "corrupt evidence accepted")
  return true

def certificates : IO Unit := do
  let cases : List Parameter := [⟨0,0⟩,⟨-1,0⟩,⟨1/2,1/32⟩,⟨5/4,1/4⟩,⟨-3,1/8⟩,
    ⟨-3/4,1/8⟩,⟨2,0⟩,⟨16,0⟩,View.center]
  let limit := 32
  for (label,j) in ["CPU32","CPU64","GPU32rd","GPU64rd","GPU2x32","GPU2x32ftz",
      "PT32","PT2x32","PT64","LA32","LA2x32","LA64"].zipIdx do
    let rule := if j < 2 then ReplayMargin.Rule.cpu else if j < 6 then .gpu else .perturb
    let mut ok := 0
    for c in cases do
      let f := if j%2 == 0 then single else double
      let some pc := liftPair c | throw (IO.userError "conversion")
      let mut pair := (DoubleFloat.Pair.mk 0 0,DoubleFloat.Pair.mk 0 0)
      let mut z : Parameter := ⟨0,0⟩
      let mut δ := z
      let mut ref := z
      let mut events := #[]
      let offset : Parameter := ⟨1/2^20,-1/2^22⟩
      let anchor := ReturnMap.sub c offset
      for i in [:limit] do
        let mut escaped := false
        if j < 4 then
          let some next := if j < 2 then f.step (roundParam f c) z else some (device f (roundParam f c) z)
            | throw (IO.userError "nonfinite direct")
          z := next
          let sq := f.round (f.round (z.x*z.x)+f.round (z.y*z.y))
          escaped := decide (4 ≤ sq)
        else if j < 6 then
          let some next := pairStep (j == 5) pc pair | throw (IO.userError "pair update")
          pair := next
          z := pairValue next
          let some inside := pairInside (j == 5) pair | throw (IO.userError "pair test")
          escaped := !inside
        else
          let save := storeHDR (j%3)
          let some a := save ref | throw (IO.userError "reference")
          let some b := save offset | throw (IO.userError "offset")
          let twice := ReturnMap.two a
          let factor := if j ≥ 9 && i%2 == 1 then twice else ReturnMap.add twice δ
          let some next := save (ReturnMap.add (ReturnMap.mul δ factor) b) | throw (IO.userError "PT")
          δ := next
          ref := ReturnMap.Grid.quantize ⟨384⟩ (ReturnMap.add (ReturnMap.mul ref ref) anchor)
          let some after := save ref | throw (IO.userError "new reference")
          let some out := save (ReturnMap.add after δ) | throw (IO.userError "reconstruct")
          z := out
          escaped := ReturnMap.normSq z ≥ 4
        events := events.push (ReplayMargin.Sample.mk z escaped)
        if escaped then break
      if ← certify rule c limit events then ok := ok+1
      else IO.println s!"{label} undecided c=({c.x},{c.y})"
    if ok != cases.length then throw (IO.userError s!"inconclusive controls {label}")
    IO.println s!"{label} certified={ok} inconclusive={cases.length-ok} corrupted records rejected"

end StudyFormats

def main (args : List String) : IO Unit := do
  if args == ["--certificates"] then return ← StudyFormats.certificates
  let some n := (args.headD "16045").toNat? | throw (IO.userError "length")
  if n == 0 || n > View.period then throw (IO.userError "outside View 5")
  if args.drop 1 == ["--perturb"] then StudyFormats.perturbation n
  else StudyFormats.run n
