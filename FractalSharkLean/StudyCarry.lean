import FractalSharkProofs.ReferenceOrbit.GPU.Research.RadixWindow
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Carry

/-! Measure dependence on an unknown predecessor using actual signed
coefficient gathers on integer View 5 samples. No array of native carries
is assumed. Every gather is checked against the unsplit integer update. -/
open FractalSharkProofs.ReferenceOrbit.GPU
open Research FusedCarry

namespace CarryStudy

def encode (x : Int) (w : Nat) (signed : Bool) :=
  let ds := Products.packDigits (2^w) ((x.natAbs.log2+w)/w) x.natAbs
  let a := if signed then RadixWindow.recode (2^(w-1)) 0 ds else ds
  if x < 0 then a.map (-·) else a

structure Stats where
  words : Nat := 0
  tested : Nat := 0
  ambiguous : Nat := 0
  two : Nat := 0
  worst : Nat := 0
  endRuns : Nat := 0
  interior : Nat := 0
  ambiguousInterior : Nat := 0
  twoInterior : Nat := 0
  groups : Nat := 0
  retryOne : Nat := 0
  retryTwo : Nat := 0
  deriving Repr, Inhabited

-- Count the shortest suffix whose endpoint carries coincide at each
-- boundary. Track interior dependence separately from the all-zero
-- padding and terminal sign extension after the last nonzero word.
def sample (s : Stats) (w : Nat) (stream : List Int) (c value : Int) : IO Stats := do
  let limbs := addLimbs (Research.Packing.limbs w 0 stream) (encode c 32 false)
  if FusedCarry.value limbs != value then throw (IO.userError "coefficient reconstruction")
  let mut a := s
  let mut run := 0
  let mut prev := Transfer.identity
  let mut last := 0
  let mut pos := 0
  let mut flags := #[]
  for x in limbs do
    if x.natAbs > 7*4294967295 then throw (IO.userError "carry bound")
    let localMap := limbTransfer x
    let one := localMap.apply (-8) != localMap.apply 7
    let pair := prev.compose localMap
    let two := pair.apply (-8) != pair.apply 7
    flags := flags.push (one,two)
    if one then run := run+1 else run := 0
    if x != 0 then last := pos+1
    a := {a with
      words := a.words+1, ambiguous := a.ambiguous+one.toNat,
      tested := a.tested+(pos > 0 : Bool).toNat, two := a.two+(two && pos > 0).toNat,
      worst := max a.worst run}
    pos := pos+1
    prev := localMap
  -- Remove only the trailing zero run. A zero *inside* the active
  -- stream may transmit ambiguity. Group boundaries are relative to
  -- the start of the gather and never cross real/imaginary streams.
  let mut first := false
  let mut second := false
  for i in [:last] do
    let (one,two) := flags[i]!
    first := first || one
    second := second || (two && i > 0)
    a := {a with
      interior := a.interior+1,
      ambiguousInterior := a.ambiguousInterior+one.toNat,
      twoInterior := a.twoInterior+(two && i > 0).toNat}
    if i%32 == 31 || i+1 == last then
      a := {a with
        groups := a.groups+1, retryOne := a.retryOne+first.toNat,
        retryTwo := a.retryTwo+second.toNat}
      first := false
      second := false
  return {a with endRuns := a.endRuns+(pos-last)}

def trial (p w stride : Nat) (signed : Bool) : IO Unit := do
  let c := View.encode p View.center
  let mut z := View.zero
  let mut d := View.zero
  let mut state : Stats := {}
  let mut slope : Stats := {}
  let mut used := 0
  for i in [:View.period] do
    if i%stride == 0 || i+1 == View.period then
      let pack := fun a => encode a w signed
      let x := pack z.x
      let y := pack z.y
      let u := pack d.x
      let v := pack d.y
      let xx := addLimbs (convolution x x) ((convolution y y).map (-·))
      let xy := (convolution x y).map (2*·)
      let dr := Pipeline.slope x y u v (-1)
      let di := Pipeline.slope x y v u 1
      let cr := c.x <<< p
      let ci := c.y <<< p
      let unit := (1:Int) <<< (2*p)
      state ← sample state w xx cr (z.x*z.x-z.y*z.y+cr)
      state ← sample state w xy ci (2*z.x*z.y+ci)
      slope ← sample slope w dr unit (2*(z.x*d.x-z.y*d.y)+unit)
      slope ← sample slope w di 0 (2*(z.x*d.y+z.y*d.x))
      used := used+1
    d := View.deriv p z d
    z := View.update p c z
  IO.println s!"bits={p} radix={w} signed={signed} stride={stride} evaluated={used} orbit={repr state} derivative={repr slope}"
  (← IO.getStdout).flush

end CarryStudy

def main (args : List String) : IO Unit := do
  if args != [] && args != ["--wide"] then throw (IO.userError "expected [--wide]")
  -- Compare the two proposed render widths against the identical source
  -- orbit and slope samples. Eligibility at device widths is separate.
  let modes := if args.isEmpty then [(16,false),(24,true)] else [(24,false),(25,true)]
  for (p,stride) in [(256,1),(512,17),(8192,251)] do
    for (w,signed) in modes do
      CarryStudy.trial p w stride signed
