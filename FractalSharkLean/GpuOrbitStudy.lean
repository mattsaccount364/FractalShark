import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dynamics
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Execution

/-! Run with lake env lean --run GpuOrbitStudy.lean [--all] [--wide].
--all emits every workload. --wide also repeats the measured prefix at
320,000 fractional bits. All prices remain symbolic. No GPU is needed. -/

open FractalSharkProofs.ReferenceOrbit.GPU
open Research Research.Schedule

private def capturesReport : IO Unit := do
  for c in [Execution.control,Execution.combinedPath] do
    IO.println s!"paired NCU ns={c.ns} barrier={c.barrier}/{c.samples} other={c.samples-c.barrier}"
  for steps in [1,7,1000,1024,View.period-1,View.period] do
    -- This count assumes every step is a 2D matrix update. The initial
    -- zero step in a fresh Newton solve requires a separate dispatch.
    let chunks := rounds steps 1024
    IO.println s!"2D matrix steps={steps} chunks={chunks} barriers={8*steps} pipelined={5*steps+chunks}"
  for c in [first,second] do
    IO.println s!"action {c.action} ns={c.ns} cycles={c.cycles} spills={c.spills}"
    IO.println s!"barrier {c.barrier}/{c.samples}, covered {c.covered}, grid {c.gridWait.sum}"
    IO.println s!"plan + carry {combined c.gridWait} barrier, {combined c.polls}/{c.polls.sum} polls"
  for b in [64,65,79,80,128,170] do
    IO.println s!"blocks {b} tileRounds {rounds 128 b} empty {unused 128 b} carryRounds {rounds 79 b} empty {unused 79 b}"
  for k in [2,4,8,16,32] do
    let b := capturedBlocks / k
    IO.println s!"shoot {k} blocks/segment {b} paddedSteps {rounds View.period k} tileRounds/step {critical true 16 b [8,8,8]}"

-- Screen by support first. For NR include both a full derivative and
-- a half-size copy, rounding up the latter. No derivative work in frozen
-- passes. One extra bit of alignment is intentionally a common cliff.
private def sweep (verbose : Bool) : IO Unit := do
  IO.println "mode target limbs dLimbs gap width N butterflies products cutWords gridSync tileRounds65 tailMACs"
  for nr in [false,true] do
    let mut ok := 0
    let mut invalid := 0
    let mut shorter := 0
    let mut wins := 0
    let mut retry := 0
    let cases := supported ++ (supported.map (fun n => n/2+1)) ++ [10000,15000]
    for target in cases do
      for gap in [0,1,16,17,128] do
        let ref := Plan.stages 1 (need (span target gap 16) (if nr then span target gap 16 else 0))
        for loss in [0,64,32*target] do
          let n := compensate target loss
          for d in (if nr then [n,rounds n 2] else [0]) do
            for w in [16,18,19,20,21,22,23] do
              let z := span n gap w
              let m := if nr then span d gap w else 0
              let required := need z m
              let s := Plan.stages 1 required
              let len := 2^s
              if (capacity n).isNone || s > 25 || !Products.admissible w len then
                invalid := invalid+1
                continue
              ok := ok+1
              if s < ref then shorter := shorter+1
              let dim := dims nr true s
              let slow := critical nr s capturedBlocks (passes s dim)
              let base := critical nr ref capturedBlocks (passes ref (dims nr true ref))
              if s < ref && s > 10 && slow < base then wins := wins+1
              -- Exact upper tail on a half-length cyclic plan. Each
              -- independent variable product pays at most the triangle.
              let t := required-len/2
              let repair := products nr * (t*(t+1)/2)
              if z ≤ len/2 && m ≤ len/2 && repair + work nr (s-1) < work nr s then
                retry := retry+1
              if verbose || (n == target && gap == 1 && (!nr || d == n) &&
                  (w == 16 || (target == 10000 && w == 20))) then
                let mode := if nr then "NR" else "RO"
                -- N ≤ 1024 uses another path. Omit matrix-only counts.
                let matrix := if s ≤ 10 then "NA NA NA" else
                  s!"{exchange nr s (dim-1)} {matrixBarriers dim} {slow}"
                IO.println s!"{mode} {target} {n} {d} {gap} {w} {len} {work nr s} {products nr * len} {matrix} {repair}"
    IO.println s!"NR={nr} feasible={ok} rejected={invalid} shorter={shorter} alsoFewerRounds={wins} cyclicAtUnitMAC={retry}"

private def numerical (wide : Bool) : IO Unit := do
  for (bits,n) in [(8192,updates),(8192,View.period)] ++
      (if wide then [(320000,updates)] else []) do
    let t := View.render bits n
    IO.println s!"View 5 {bits} bits {repr t}"
    if n == updates && (t.steps != updates || totalWords updates 10000 t.extraWords != first.carryWords)
        || n == View.period && t.nearAt != n then
      throw (IO.userError "View 5 trace mismatch")
  let g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨512⟩
  let ε := 1/(2:ℚ)^256
  for (bits,linear) in [(256,false),(384,false),(256,true),(512,false)] do
    let xs := Dynamics.experiment 512 bits View.period linear
    let pass := Dynamics.audit g View.center ε Disk.initial xs
    IO.println s!"render coarse={bits} linear={linear} samples={xs.length} accepted={pass}"
    if xs.length != View.period || bits == 512 && !pass then
      throw (IO.userError "reference audit failed")
  let some a := View.solve 512 512 256 1 | throw (IO.userError "solver")
  let c := View.decode 512 a.candidate
  let ρ := 1/(2:ℚ)^260
  let some b := Disk.scan g c ρ View.period View.period 0 Disk.initial |
    throw (IO.userError "disk or proper divisor rejected")
  if !Disk.selfTest g b ρ || Disk.accepts g c b ρ ε View.center then
    throw (IO.userError "isolation or negative control failed")
  IO.println "least period 16045, radius 2^-260, goal 2^-256, independent certificate passes=1"
  -- One oracle run covers both candidates. Unit prices are illustrative
  -- (one two-way evaluation versus two for a four-way evaluation). A new
  -- verifier is charged a full four-way pass before any extra enclosure cost.
  let old := 2*a.fresh+a.frozen
  for (db,r) in [512,256,128].flatMap (fun db => [1,2,3].map (db,·)) do
    let some x := View.solve 512 db 256 r | throw (IO.userError "solver")
    let pass := Disk.acceptPair g c b ρ ε c (View.decode 512 x.candidate)
    let cost := 2*x.fresh+x.frozen
    let gate := Dynamics.qualifies old (cost+2)
    IO.println s!"NR dBits={db} refresh={r} fourWay={x.fresh} twoWay={x.frozen} log2Corrections={x.history.map (fun k => (k:ℤ)-512)} accepted={pass} units={cost}+2/{old} gate={gate}"
    if !pass then throw (IO.userError "final correction failed")

def main (args : List String) : IO Unit := do
  capturesReport
  sweep (args.contains "--all")
  numerical (args.contains "--wide")
