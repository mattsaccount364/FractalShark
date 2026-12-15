import FractalSharkProofs.ReferenceOrbit.GPU.Research.Renderer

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

def pairStep (f : Bool) (c z : Pair × Pair) : Option (Bool × Pair × Pair) := do
  let xx ← DoubleFloat.square f z.1
  let yy ← DoubleFloat.square f z.2
  let xy ← DoubleFloat.mul f z.1 z.2
  let twice := DoubleFloat.Pair.mk (← DoubleFloat.times f xy.hi 2) (← DoubleFloat.times f xy.lo 2)
  return ((← DoubleFloat.plus f xx.hi yy.hi) < 4,
    ← DoubleFloat.add f (← DoubleFloat.sub f xx yy) c.1,← DoubleFloat.add f twice c.2)

def record (s : Direct) (next ideal : Parameter) (inside : Bool) (i : Nat) : Direct :=
  if !inside then {s with escape := i-1} else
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
        let magnitude := f.round (f.round (z.x*z.x) + f.round (z.y*z.y))
        let inside := if j < 2 then decide (magnitude ≤ 4) else decide (magnitude < 4)
        let some y := if j < 2 then f.step p z else some (device f p z)
          | throw (IO.userError "overflow")
        states := states.set! j (record s y w.z inside (k+1))
      else
        let some (inside,xy) := pairStep (j == 5) pc pairs[j-4]! | throw (IO.userError "pair")
        pairs := pairs.set! (j-4) xy
        states := states.set! j (record s (pairValue xy) w.z inside (k+1))
  IO.println s!"View5 samples={n} witness radius bin={bin w.e}"
  for j in [:2] do
    IO.println s!"HDR={j} absolute error upper-bound bins [32,2x32,64]={((worst.extract (3*j) (3*j+3)).map bin)} samePairDouble={same[j]!}/{2*n} definitelyWorsePair={exceed[j]!}"
  for (name,j) in ["CPU_HDR32_mantissa","CPU64","GPU32rd","GPU64rd","GPU2x32","GPU2x32ftz"].zipIdx do
    let s := states[j]!
    let observed := if s.escape == 0 then "no exit observed" else
      s!"exitIndex={s.escape} publishedCount={if j < 2 then s.escape-1 else s.escape}"
    IO.println s!"{name} firstL1Above2^-16={s.first} {observed} largestL1Bin={bin s.worst}"
end StudyFormats

def main (args : List String) : IO Unit := do
  let some n := (args.headD "16045").toNat? | throw (IO.userError "length")
  if n == 0 || n > View.period then throw (IO.userError "outside View 5")
  StudyFormats.run n
