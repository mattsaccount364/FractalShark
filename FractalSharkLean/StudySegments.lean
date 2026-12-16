import FractalSharkProofs.ReferenceOrbit.GPU.Research.SegmentPilot
import FractalSharkProofs.ReferenceOrbit.GPU.Research.View

/-! View 5 boundary experiment. A segment simulates sequential fine
work in one partition of the resident grid. Guess updates only see the
previous fine outputs and cheaper serial evaluations. The independent
serial run is used solely to reject inconsistent final answers. -/
open FractalSharkProofs.ReferenceOrbit.GPU.Research
namespace SegmentStudy
open SegmentPilot View

-- Invalid guesses can escape before the requested endpoint. Absorb
-- them to avoid unbounded integer growth and never accept a dead state.
structure State where
  z : Point
  d : Point
  deriving Inhabited, BEq

def origin : State := ⟨zero,zero⟩

def usable (bits : Nat) (s : State) : Bool :=
  size s.z ≤ 16 <<< bits && size s.d ≤ 1 <<< (bits+256)

def evolve (p : Nat) (c : Point) (nr : Bool) (n : Nat) (start : Option State) :
    Option State := do
  let mut s ← start
  for _ in [:n] do
    s := ⟨update p c s.z,if nr then deriv p s.z s.d else zero⟩
    if !usable p s then return ← none
  return s

def lift (k : Nat) (s : Point) : Point := ⟨s.x <<< k,s.y <<< k⟩

def pilot (bits cheap : Nat) (c : Point) (nr : Bool) (n : Nat) (start : Option State) :
    Option State := do
  let s ← start
  let shift := bits-cheap
  let y ← evolve cheap c nr n (some ⟨narrow shift s.z,narrow shift s.d⟩)
  return ⟨lift shift y.z,lift shift y.d⟩

def delta (fine new old : Point) : Point :=
  ⟨fine.x+(new.x-old.x),fine.y+(new.y-old.y)⟩

def adjust (bits : Nat) (fine new old : Option State) : Option State :=
  match fine,new,old with
  | some f,some a,some b =>
    let candidate : State := ⟨delta f.z a.z b.z,delta f.d a.d b.d⟩
    if usable bits candidate then some candidate else fine
  | _,_,_ => fine

def run (bits cheap k : Nat) (nr correction : Bool) : IO Unit := do
  if k < 2 || k > period || cheap > bits || cheap == 0 then throw (IO.userError "partition")
  let span := lengths period k
  let low := pilot bits cheap (encode cheap center) nr
  let high := evolve bits (encode bits center) nr
  let mut old := #[some origin]
  let mut coarse := #[]
  let mut cheapSteps := 0
  for i in [:k-1] do
    let y := low (span i) old[i]!
    coarse := coarse.push y
    old := old.push y
    cheapSteps := cheapSteps + span i
  let mut waves := 0
  let mut mismatches := #[]
  let mut fineSteps := 0
  for round in [:k] do
    -- The fine computations have no reads from this wave's writes.
    let mut fine := #[]
    let mut bad := 0
    for i in [:k] do
      let y := high (span i) old[i]!
      fine := fine.push y
      if i+1 < k && old[i+1]! != y then
        if i < round then throw (IO.userError "lost exact prefix")
        bad := bad+1
    waves := waves+1
    fineSteps := fineSteps + rounds period k
    mismatches := mismatches.push bad
    if bad == 0 then
      let mut check := some origin
      for i in [:k] do
        if check.isNone || old[i]! != check then throw (IO.userError "start verification")
        check := high (span i) check
        if check.isNone || fine[i]! != check then throw (IO.userError "output verification")
      break
    if waves == k then throw (IO.userError "progress theorem contradicted")
    -- A cheap value for an unchanged start is already in the cache.
    -- A cheap sweep is never needed for the last segment.
    let mut next := #[some origin]
    for i in [:k-1] do
      let mut y := fine[i]!
      if correction && next[i]! != old[i]! then
        let c := low (span i) next[i]!
        cheapSteps := cheapSteps + span i
        y := adjust bits y c coarse[i]!
        coarse := coarse.set! i c
      next := next.push y
    old := next
  if bits == cheap && waves != 1 then throw (IO.userError "identity pilot")
  -- Fine step prices in thousandths of a sequential step to beat the
  -- component by 5%. Even the free case ignores synchronization costs.
  let top := fun (ratio : Nat) =>
    CompletionCosts.ceiling (950*period) (cheapSteps*ratio) fineSteps
  IO.println s!"bits={bits}/{cheap} nr={nr} K={k} correct={correction} waves={waves} bad={mismatches} cheapSteps={cheapSteps} fineTicks={fineSteps} maxFinePermille(free,10%,50%)={top 0},{top 100},{top 500}"
  (← IO.getStdout).flush

end SegmentStudy

def main (args : List String) : IO Unit := do
  unless args == [] || args == ["--wide"] do throw (IO.userError "optional --wide")
  for bits in [320,512] do
    for nr in [false,true] do
      SegmentStudy.run bits bits 4 nr true
      for k in [2,4,8] do
        for cheap in [bits/2,bits-32,bits-1] do
          for fix in [false,true] do
            SegmentStudy.run bits cheap k nr fix
  if args == ["--wide"] then
    for nr in [false,true] do
      for cheap in [4096,8191] do
        for fix in [false,true] do
          SegmentStudy.run 8192 cheap 4 nr fix
