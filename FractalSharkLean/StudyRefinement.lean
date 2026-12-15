import FractalSharkProofs.ReferenceOrbit.GPU.Research.Proposals

/-! lake env lean --run StudyRefinement.lean 8094
    Optional --rates <directory> <scan-ms> reads ordinary seven-repeat
    runner summaries pass-7-{129,142,256,262}.log and pass-4-129.log.
    The candidates share neither derivatives nor the baseline trajectory.
    Everyone pays the same independent scan. The fixed-point proposals
    are design experiments, not traces of a GPU floating-point kernel. -/

open FractalSharkProofs.ReferenceOrbit
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open PrecisionEstimate (Parameter)

open FractalSharkProofs.ReferenceOrbit.GPU.Research.Proposals

-- The current minimum effective limb count is charged even for tiny
-- intermediate grids. Extra words account for the derivative integer part.
-- The gap is a scenario. A spilling pass or a failed final correction
-- requires an additional charge before comparing elapsed times.
def price (passes : List (Nat × Bool)) (gap overheadBits : Nat) := Id.run do
  let mut butterflies := 0
  let mut centers := 0
  let mut words := 0
  let mut sync := 0
  let mut active := []
  for (bits,fresh) in passes do
    let n := max 129 (rounds (bits+overheadBits) 32)
    let b := Portfolio.bill .classic fresh n gap
    active := n::active
    butterflies := butterflies+b.butterflies
    centers := centers+b.centers
    words := words+b.words
    sync := sync+b.calls
  return (active.reverse,butterflies,centers,words,sync)

-- Use measured pass shapes, not a butterfly-to-time exchange rate.
-- One min/median/max envelope per batch. Rates cannot establish that the
-- real changing parameter will take the same path or have the same cost.
structure Rate where
  low : Nat
  median : Nat
  high : Nat
  deriving Repr, Inhabited

def rates (path : System.FilePath) : IO Rate := do
  let mut times := #[]
  let text ← IO.FS.readFile path
  if !(text.contains "All tests passed!") then throw (IO.userError "unsuccessful timing run")
  for line in text.splitOn "\n" do
    if let [i,"0","0",ms] := line.trimAscii.toString.splitOn "\t" then
      if let some k := i.toNat? then
        let some cost := ms.toNat? | throw (IO.userError "missing GPU time")
        if k != times.size || cost == 0 then throw (IO.userError "invalid trial")
        times := times.push cost
  -- The 129-word solver may hit its convergence gate on the sixth
  -- correction even in the seven-repeat benchmark. Count actual rows.
  let early := path.fileName == some "pass-7-129.log" && times.size == 6
  if times.size != 7 && !early then throw (IO.userError s!"unexpected pass count in {path}")
  let sorted := times.qsort (· < ·)
  let m := (sorted[(times.size-1)/2]! + sorted[times.size/2]! + 1)/2
  return ⟨sorted[0]!,m,sorted.back!⟩

def addRate (a b : Rate) : Rate :=
  ⟨a.low+b.low,a.median+b.median,a.high+b.high⟩

def scaleRate (a : Rate) (k : Nat) : Rate :=
  ⟨k*a.low,k*a.median,k*a.high⟩

def showRates (goal scan : Nat) (dir : System.FilePath) : IO Unit := do
  let x ← rates (dir / "pass-7-129.log")
  let (flat,staged) ← if goal == 8094 then do
    let y ← rates (dir / "pass-7-142.log")
    let z ← rates (dir / "pass-7-262.log")
    let w ← rates (dir / "pass-7-256.log")
    IO.println s!"milliseconds fresh at 129,142,256,262: {repr [x,y,w,z]}"
    -- The native eight-pass solve fits 256 words. Candidate pricing
    -- includes the additional limbs required by the fixed-point proposal.
    pure (scaleRate w 8,addRate (scaleRate x 5) (addRate y z))
  else if goal == 267 then do
    let cheap ← rates (dir / "pass-4-129.log")
    IO.println s!"129-word frozen proxy and fresh ms={repr [cheap,x]}"
    IO.println s!"reuse twice with common scan ms={repr (addRate (addRate x (scaleRate cheap 2)) ⟨scan,scan,scan⟩)}"
    pure (scaleRate x 3,scaleRate x 2)
  else throw (IO.userError "no rate card for requested goal")
  let v : Rate := ⟨scan,scan,scan⟩
  let b := addRate flat v
  let a := addRate staged v
  IO.println s!"modeled total ms including shared check baseline={repr b} early={repr a}"
  IO.println s!"strict extra-ms budget median={b.median-a.median} envelope={b.low-a.high} fivePercentAcrossEnvelope={decide (100*a.high ≤ 95*b.low)}"

def main (args : List String) : IO Unit := do
  let some goal := (args.headD "267").toNat? | throw (IO.userError "goal")
  if goal < 256 || goal > 16384 then throw (IO.userError "goal outside study")
  let some base := ladder goal 1 .full | throw (IO.userError "baseline")
  let g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨goal+384⟩
  let ε := 1/(2:ℚ)^goal
  let ρ := 2*ε
  let some box := Disk.scan g base.point ρ View.period View.period 0 Disk.initial
    | throw (IO.userError "isolation")
  if !Disk.acceptPair g base.point box ρ ε base.point base.point then
    throw (IO.userError "baseline failed final check")
  IO.println s!"goal={goal} least period={View.period} common disk radius=2^(1-goal)"
  if let [_, "--rates", path, v] := args then
    let some scan := v.toNat? | throw (IO.userError "scan ms")
    let some proposal := ladder goal 1 .early | throw (IO.userError "proposal")
    if !Disk.acceptPair g base.point box ρ ε base.point proposal.point then
      throw (IO.userError "early proposal failed")
    let expected := if goal == 8094 then [129,129,129,129,129,142,262] else [129,129]
    if (price proposal.passes 8 96).1 != expected || !proposal.passes.all Prod.snd then
      throw (IO.userError "proposal cost shape changed")
    if goal == 267 then
      let some reuse := ladder goal 3 .full | throw (IO.userError "reuse proposal")
      if !Disk.acceptPair g base.point box ρ ε base.point reuse.point ||
         reuse.passes.map Prod.snd != [true,false,false] then throw (IO.userError "reuse failed")
    showRates goal scan path
    return
  for strategy in [Strategy.full,.gradual,.bucket,.early] do
    for refresh in [1,2,3,4] do
      let some t := ladder goal refresh strategy
        | IO.println s!"strategy={repr strategy} refresh={refresh} no convergence"; continue
      let ok := Disk.acceptPair g base.point box ρ ε base.point t.point
      let fresh := (t.passes.filter Prod.snd).length
      IO.println s!"strategy={repr strategy} refresh={refresh} accepted={ok} fresh={fresh} frozen={t.passes.length-fresh} bits={t.passes.map Prod.fst}"
      if !ok then continue
      for (gap,head) in [(0,0),(8,96),(75,128)] do
        let (n,b,p,w,s) := price t.passes gap head
        let (_,o,q,x,y) := price base.passes gap head
        let sync := if y == 0 then "NA" else toString (10000*s/y)
        IO.println s!"gap={gap} headroom={head} active={n} workBP=[{10000*b/o},{10000*p/q},{10000*w/x},{sync}]"

