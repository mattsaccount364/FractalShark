import FractalSharkProofs.ReferenceOrbit.GPU.Research.Search

/-! Run from FractalSharkLean. --all shows individual rows. The mesh search
uses artificial prices to expose crossovers. The separate fs ceilings use
the measured 65 x 256 profile and the indicated assumptions only. -/
open FractalSharkProofs.ReferenceOrbit.GPU
open Research Research.Schedule Research.Search Research.Cooperative
open Research.Opportunities
open Research.Portfolio (triangular)

def solve (c : Scenario) : IO (Option Report) :=
  match Search.run c with
  | .error msg => throw (IO.userError msg)
  | .ok result => pure result

def solvers (verbose : Bool) : IO Unit := do
  -- Each comparison uses identical setup, scans and failed-work charges.
  -- Only candidate pass costs vary. Include ineligible conditioning cases.
  let mut rows := 0
  let mut unreachable := 0
  let mut gains := 0
  let mut tied := 0
  for scaling in [Scaling.flat,.linear,.quadratic,.ntt] do
    for goal in [267,8094] ++ supported.map (32*·) do
      for (i,loss) in [(8,0),(32,16),(151,32),(512,128),(4096,1024),(16384,2048),(64,1024)] do
        if i ≥ goal then continue
        let base : Scenario := {
          initial := i, goal := goal, loss := loss, period := 16045
          scaling := scaling, curvaturePercent := 100, hCap := goal+loss, enableHalley := false }
        let old ← solve base
        for (pct,cap) in [(10,53),(25,128),(50,512),(100,goal+loss)] do
          let c := {base with curvaturePercent := pct, hCap := cap, enableHalley := true}
          rows := rows+1
          let some result ← solve c | unreachable := unreachable+1; continue
          let some control := old | continue
          if result.total > control.total then throw (IO.userError "lost the Newton path")
          if result.total < control.total then gains := gains+1 else tied := tied+1
          if verbose || (goal == 8094 && i == 151 && pct == 50) then
            let trace := result.result.path.reverse.map fun m =>
              (m.mode,m.edge.src,m.dBits,m.hBits)
            IO.println s!"{repr scaling} b={i} target={goal} loss={loss} curvature%={pct} maxH={cap} control={control.total} mixed={result.total} steps(mode,target,D,H)={repr trace}"
  IO.println s!"conditional solver comparisons={rows} cheaper={gains} tie={tied} infeasible={unreachable} H-only={rows-gains-tied-unreachable}"
  for period in [2,3,16045,116694,669772,27209300] do
    let c : Scenario := {
      initial := 151, goal := 8094, loss := 32, period := period
      scaling := .ntt, curvaturePercent := 50, hCap := 1024, check := period*100000
      setup := 500000, failed := period*100 }
    for (d,h) in [(0,0),(256,0),(0,128)] do
      let some s ← solve {c with staleD := d,staleH := h} | throw (IO.userError "no path")
      IO.println s!"conditional period={period} certifiedStaleBits={d},{h} cost={s.total} edges={s.edges} path={repr (s.result.path.reverse.map Move.mode)}"
  for r in [2,3,4,5] do
    for alpha in [1,2] do
      let q : ℚ := 1/(r:ℚ)^alpha
      let control : ℚ := 1/2^alpha
      IO.println s!"ideal order={r} exponent={alpha} asymptotic price ratio={(1-q)/(1-control)} finite 6 vs 8 passes={Solver.series control 8/Solver.series q 6}"

def targets := supported ++ [129,142,257,262,8193,10000,10240,10241,12288]

def geometry (verbose : Bool) : IO Unit := do
  for nr in [false,true] do
    for f in Geometry.fields do
      let mut rejected := 0
      let mut valid := 0
      let mut smaller := 0
      for target in targets do
        for loss in [0,64,32*target] do
          let n := compensate target loss
          if (capacity n).isNone then continue
          for gap in [0,1,75,128] do
            let control := Geometry.shape .gold64 32 16 (32*target) (if nr then 32*target else 0) gap
            for digit in [4,6,8,12,16,18,20,21,22,23,24,28,32,40,48] do
              let row := Geometry.shape f 32 digit (32*n) (if nr then 32*n else 0) gap
              if !row.fits then rejected := rejected+1; continue
              valid := valid+1
              let cost := Geometry.bill nr row (dims nr true row.stages-1)
              if cost.butterflies < work nr control.stages then smaller := smaller+1
              if verbose then
                let storage := [16,24,32,64].map (rounds (32*n) ·)
                IO.println s!"nr={nr} field={repr f} n={target} loss={loss} gap={gap} digit={digit} storageWords={storage} shape={repr row} work={repr cost}"
      IO.println s!"nr={nr} field={repr f} fits={valid} rejected={rejected} fewerButterflies={smaller}"

-- Logical arrival traces, in abstract ticks. Delayed and dependent
-- descriptors, two waves, and constant independent summaries are distinct.
def carries : IO Unit := do
  for parts in [1,32,65,79,128,256] do
    for streams in [2,4] do
      for run in [0,1,8,parts] do
        let rows := (List.range streams).map fun j =>
          (List.range parts).map fun i =>
            Cooperative.Part.mk (8*(1+i/capturedBlocks)+(i+3*j)%7)
              (decide (run < parts ∧ (i+j)%(run+1) == 0))
        let packed := (List.range parts).map fun i =>
          Cooperative.Part.mk ((rows.map fun xs => (xs[i]?.map Part.arrival).getD 0).foldl max 0)
            (rows.all fun xs => (xs[i]?.map Part.independent).getD false)
        let separate := (rows.map (fun xs => latency xs 2 3)).foldl max 0
        let together := latency packed 2 3
        if together < separate then throw (IO.userError "carry domination failed")
        if parts == 79 then
          IO.println s!"parts={parts} streams={streams} chain={run} packed={together} separate={separate} strict overhead < {together-separate} ticks"
  for n in [1,8,256,4096] do
    if (Carry.resolve (List.replicate n 0)).isSome then throw (IO.userError "missed borrow")
  IO.println s!"real control carry polls={second.polls[4]?} waits={second.gridWait[4]?} combined path aggregate barriers={Execution.combinedPath.barrier}"

-- Each task is a 256-lane butterfly tile. Compare the same total grid.
-- Shared spectrum requires the common NTT length. A clipped operand
-- needs another forward transform and its own error certificate.
def tilesFor (s : Nat) := rounds (2^s) (2*threads)

def spatial (verbose : Bool) : IO Unit := do
  for n in targets do
    for fraction in [1,2,4] do
      let d := rounds n fraction
      let zStage := Plan.stages 1 (4*n-1)
      let dStage := Plan.stages 1 (4*d-1)
      for clipped in [false,true] do
        let ds := if clipped then dStage else zStage
        let z : Job := ⟨tilesFor zStage,4*zStage+2,0⟩
        let tangent : Job := ⟨tilesFor ds,(if clipped then 6 else 4)*ds+3,0⟩
        for curvature in [false,true] do
          let k := Plan.stages 1 (4*rounds d 3-1)
          let h : Job := if curvature then ⟨tilesFor k,10*k+5,0⟩ else ⟨0,0,0⟩
          let spec : Split := ⟨z,tangent,h,0,0,0⟩
          let fused := z.ticks capturedBlocks +
            (Job.mk z.tiles (4*zStage+3) 0).ticks capturedBlocks + h.ticks capturedBlocks
          let mut best := none
          let mut count := 0
          for hb in [:if curvature then capturedBlocks-1 else 1] do
            for zb in [1:capturedBlocks-hb] do
              let a : Partition := ⟨zb,capturedBlocks-hb-zb,hb⟩
              if !spec.ok a capturedBlocks then continue
              count := count+1
              -- The shared forward spectrum has a real dependency.
              -- Charge the latest forward arrival before starting zD.
              let zf := rounds z.tiles a.z * (2*zStage)
              let df := rounds tangent.tiles a.d * (2*ds)
              let t := if clipped then spec.time a else
                sharedTime zf df (z.ticks a.z-zf) (tangent.ticks a.d-df) (h.ticks a.h) 0
              -- Ties favor fewer blocks assigned to the smaller operands.
              if best.all (fun x : Nat × Partition =>
                  t < x.1 || (t == x.1 && a.d+a.h < x.2.d+x.2.h)) then best := some (t,a)
          let some (ticks,split) := best | throw (IO.userError "partition")
          if verbose || (fraction == 4 && !curvature) then
            IO.println s!"spatial n={n} d={d} clipped={clipped} H={curvature} feasible={count} best={repr split} fused={fused} split={ticks} strict exchange+join+skew+spill < {fused-ticks} ticks"

-- Aggregate optimistic upper prices per special operation. Neither
-- barrier samples nor the noisy per-lane microprobe deltas are prices.
def budgets : IO Unit := do
  for nr in [false,true] do
    let base := if nr then 127924128*1000 else Execution.combinedPath.ns*1000
    let classic := Portfolio.bill .classic nr 10000 75
    let s := if nr then 16 else 15
    let calls := matrixBarriers (dims nr true s)
    let p := products nr
    let butterflies := work nr s
    let length := 2^s
    -- Use the classic Newton baseline and the pipelined renderer separately.
    -- Eight joins is the comparison schedule. Five plus chunk boundaries
    -- is an additional candidate, not a per-lane operation.
    for (name,count,events) in
        [("Montgomery terms",butterflies+p*length,calls),
         ("pipelined terms (interior)",butterflies+p*length,5),
         ("sequential RNS",1,20653),("tensor MMA",mmaFloor 10000 p,2),
         ("FFT pairs",work nr (s+1),calls),("high triangle",p*triangular 10000,2)] do
      let q : Quote := ⟨base,0,events,count⟩
      IO.println s!"nr={nr} {name} conditional fs ceiling optimistic={q.limit syncLow} conservativeSync={q.limit syncHigh} events={events} units={count}"
    IO.println s!"nr={nr} classic={repr classic} carry setup and spill must also fit"
    -- At the first rejected B20 length only the Newton control has a
    -- matching rate card. Include both repair products and the NTT budget.
    if nr then
      for gap in [0,75] do
        let count := p*triangular (wrapped 10241 gap 20 32768)
        let q : Quote := ⟨128646784*1000,0,8,count⟩
        IO.println s!"10241 NR gap={gap} repairs={count} upper fs per product before other work={q.limit syncHigh}"
  for n in [8193,10000,10240,10241,10242,12288,16384] do
    for gap in [0,75] do
      let t := wrapped n gap 20 32768
      let s := Portfolio.trialSize n gap gap true
      IO.println s!"n={n} gap={gap} B20={Portfolio.eligible n s} cyclic tail={t} repair per product={triangular t}"
  for p in [16045,116694,669772,27209300] do
    let chunks := rounds p 1024
    IO.println s!"p={p} pipeline saved joins={3*p-chunks} gross low/high fs={(3*p-chunks)*syncLow}/{(3*p-chunks)*syncHigh}"

-- For an n-word grid the fast product discards all diagonals below
-- n-guard. Testing exact values with twice the envelope bounds the
-- worst-case number of replays. The two real outputs use separate cells.
def highTrace : IO Unit := do
  for n in ([8,16,32,64] : List Nat) do
    let bits := 32*n
    let c := View.encode bits View.center
    let mut z := View.zero
    let mut slope := View.zero
    let mut failures := #[0,0,0,0]
    let mut solverFailures := #[0,0,0,0]
    let mut firstRisk : Option Nat := none
    let mut maxSlopeWords := 0
    let radii := (Array.range 4).map fun guard =>
      let k : Nat := n-guard
      2*(2*(k:ℤ))*((2:ℤ)^32-1)*(2^(32*k)-1)
    let mut count := 0
    for _ in [:View.period] do
      if View.size z > 4*(View.scale bits).natAbs then break
      let realPart := z.x*z.x-z.y*z.y
      let imagPart := 2*z.x*z.y
      let dr := 2*(z.x*slope.x-z.y*slope.y)
      let di := 2*(z.x*slope.y+z.y*slope.x)
      maxSlopeWords := max maxSlopeWords (rounds ((View.size slope).log2+1) 32)
      for guard in [:4] do
        -- 2zD has four signed contributions per diagonal. The added
        -- one in D' is an exact whole-grid displacement.
        let r := radii[guard]!
        let risk := (high realPart r (View.scale bits)).isNone ||
                    (high imagPart r (View.scale bits)).isNone
        if risk then
          if guard == 2 && firstRisk.isNone then firstRisk := some count
          failures := failures.set! guard (failures[guard]!+1)
        if risk || (high dr (2*r) (View.scale bits)).isNone ||
                   (high di (2*r) (View.scale bits)).isNone then
          solverFailures := solverFailures.set! guard (solverFailures[guard]!+1)
      slope := View.deriv bits z slope
      z := View.update bits c z
      count := count+1
    let retained := (List.range 4).map fun g => (n+1)^2-triangular (n-g)
    IO.println s!"fixed bits={bits} length={count} high guard=0..3 possible failures={failures} firstAtGuard2={firstRisk} orbit+slope={solverFailures} maxSlopeWords={maxSlopeWords} retained orbit products per scalar={retained}"

def main (args : List String) : IO Unit := do
  let all := args.contains "--all"
  if !args.contains "--solver-only" then
    geometry all
    carries
    spatial all
    budgets
    highTrace
  if !args.contains "--hardware-only" then solvers all
