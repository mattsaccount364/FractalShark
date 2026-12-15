import FractalSharkProofs.ReferenceOrbit.GPU.Research.Frontier
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Evidence
/-! lake env lean --run StudyPortfolio.lean [--all] [--goals]
    [--probe probes.txt] [--trials steady.csv] [--published oldDir newDir]
    Budget unit is one picosecond. Prices are per total lane operation
    except that a collective is a whole-grid price. Unknowns stay explicit.
    Each row represents one dependent update of a persistent launch. -/
open FractalSharkProofs.ReferenceOrbit.GPU
open Research Research.Schedule Research.Portfolio

-- NCU cycles per 1000 updates. Earlier full-period chunk medians and a
-- separately profiled first chunk are different sets. Never convert barrier
-- samples to cycles or add local-memory stalls to measured elapsed time.
structure Calibration where
  n : Nat
  oldB : Nat
  oldE : Nat
  oldH : Nat
  b : Nat
  e : Nat
  f : Nat
  h : Nat

def controls : List Calibration :=
  [⟨10000,223970000,207870000,174070000,216206053,204599457,172428182,169008650⟩,
   ⟨10241,221400000,207930000,220870000,216396578,204261605,225406511,216421206⟩,
   ⟨16384,326340000,313810000,338250000,320872116,308975951,332442911,323158389⟩]

def holdout : IO Unit := do
  let mut errors : Array Nat := #[]
  for c in controls do
    let err := [(c.oldB,c.b),(c.oldE,c.e),(c.oldH,c.h)].map fun (p,y) =>
      rounds (10000*(p-y+(y-p))) p
    errors := errors ++ err.toArray
    IO.println s!"NR limbs={c.n} errorsBP(B,E,H)={err} oldHbeatsE={decide (c.oldH < c.oldE)} newHbeatsE={decide (c.h < c.e)} FbeatsB={decide (c.f < c.b)}"
  let q := errors.qsort (· < ·)
  IO.println s!"9 matched cycle observations, absolute error bp median={q[4]!} worst={q[8]!}"

-- Probe filenames are the runner's geometry tags. Occupancy in the file
-- is a residency limit, not a grid size. Never transfer a per-lane rate
-- or a barrier charge from one launch geometry to another.
def probes (file : String) : IO Unit := do
  let name := ((file.replace "\\" "/").splitOn "/").getLast!
  let (blocks,threads) ← match (name.dropEnd 4).toString.splitOn "-" with
    | ["probes"] => pure (65,256)
    | ["probes",b,t] => do
      let some grid := b.toNat? | throw (IO.userError "blocks")
      let some block := t.toNat? | throw (IO.userError "threads")
      pure (grid,block)
    | _ => throw (IO.userError "expected probes.txt or probes-B-T.txt")
  if !name.endsWith ".txt" || blocks == 0 || threads == 0 then throw (IO.userError "geometry")
  IO.println s!"probe grid={blocks}x{threads} descriptive only, no transfer to full kernels"
  let mut values : List (String × Nat × Nat × Nat) := []
  for row in (← IO.FS.readFile file).trimAscii.toString.splitOn "\n" do
    let [name,i,steps,resident,elapsed] := row.trimAscii.toString.splitOn " "
      | throw (IO.userError "probe row")
    let some t := i.toNat? | throw (IO.userError "trial")
    let some r := resident.toNat? | throw (IO.userError "residency")
    let some ns := elapsed.toNat? | throw (IO.userError "ns")
    if steps != "256" || r == 0 || t == 0 || t > 15 || ns == 0 then
      throw (IO.userError "shape")
    values := (name,t,r,ns)::values
  -- The specialized kernels have different work from control. Compare
  -- each to its equal-work partner, charging the 16 joins to both streams.
  if values.any (fun v => ["mont","reduced","fused","split"].contains v.1) then
    for (base,op,streams) in [("mont","reduced",1),("fused","split",2)] do
      let mut ratios := #[]
      let mut prices := #[]
      let mut occupancy := #[]
      for i in [1:16] do
        let [(_,_,a,x)] := values.filter (fun v => v.1 == base && v.2.1 == i)
          | throw (IO.userError s!"missing or duplicate {base}")
        let [(_,_,b,y)] := values.filter (fun v => v.1 == op && v.2.1 == i)
          | throw (IO.userError s!"missing or duplicate {op}")
        ratios := ratios.push ((10000*y+x/2)/x)
        prices := prices.push (1000000*y/(streams*blocks*threads*256))
        occupancy := occupancy.push (a,b)
      let q := ratios.qsort (· < ·)
      let p := prices.qsort (· < ·)
      IO.println s!"{op}/{base} BP (4,8,12)={q[3]!},{q[7]!},{q[11]!} gross fs/result={p[7]!} residency={occupancy.toList.eraseDups}"
  for op in ["sync","publish","mul","mod","extend","dp4a","dblflt"] do
    let mut ns := #[]
    for t in [1:16] do
      let [(_,_,a,x)] := values.filter (fun p => p.1 == op && p.2.1 == t)
        | throw (IO.userError "missing or duplicate probe")
      let [(_,_,b,y)] := values.filter (fun p => p.1 == "control" && p.2.1 == t)
        | throw (IO.userError "control")
      if a != b then throw (IO.userError "different occupancy")
      let lanes := if op == "sync" || op == "publish" then 2 else blocks*threads
      ns := ns.push (((x:ℤ)-y)*1000000/(lanes*256))
    let q := ns.qsort (· < ·)
    IO.println s!"{op} fs/unit (4,8,12)={q[3]!},{q[7]!},{q[11]!} positive={decide (0 < q[3]!)}"

def solverOnly (m : Method) := [Method.shooting,.adaptive,.frozen,.secant,.halley,.jet].contains m

-- Keep the supplied two-action report separate from the historical
-- 10000-limb sweeps. Its kernel type alone does not identify a policy,
-- an active precision, a grid wait cost, or a Newton pass.
def suppliedProfile : IO Unit := do
  for (a,i) in [Evidence.action0,Evidence.action1].zipIdx do
    IO.println s!"action={i} grid=65x256 storage=16384 ns={a.ns} SMcycles={a.cycles} barrierBP={10000*a.barrier/a.samples} scoreboardBP={10000*a.scoreboard/a.samples} waitBP={10000*a.wait/a.samples} localLD={a.localLoads} localST={a.localStores}"
  -- The supplied workload is a 1000-update prefix. Convert the entire
  -- prefix to fs before charging whole-grid events. Five
  -- interior joins still require the extra chunk-entry publication.
  for joins in [5001,8000,20653*1000] do
    for t in [Research.Cooperative.syncLow,Research.Cooperative.syncHigh] do
      let cost := joins*t
      let budget := min Evidence.action0.ns Evidence.action1.ns * 1000000
      IO.println s!"conditional joins/1000={joins} fs/event={t} fits={decide (cost < budget)} remaining fs/update={(budget-cost)/1000}"

def costRows (verbose : Bool) : IO Unit := do
  let mut rows := 0
  let mut invalid := 0
  let mut reduced := 0
  let mut rejected := 0
  -- Prices outside measured cases remain symbolic. The numerator in the
  -- last column is the entire 1000-step control duration in ns, equal to
  -- the average per-step budget in ps. This is an optimistic ceiling even
  -- if the other operations were free, never a throughput forecast.
  IO.println "nr target actual storage gap method butterflies centers words sync special repair scratch bestExclusivePs"
  for nr in [false,true] do
    for target in supported ++ [129,257,258,260,8193,10000,10240,10241,12288,15000] do
      for extra in [0,64,32*target] do
        let n := compensate target extra
        for gap in [0,1,16,75,128] do
          for m in methods do
            if !nr && solverOnly m then continue
            let some bucket := capacity n | invalid := invalid+1; continue
            let q := bill m nr n gap
            let b := bill .classic nr target gap
            rows := rows+1
            if m == .wide then
              if q.special == 1 then rejected := rejected+1
              if q.butterflies < b.butterflies then reduced := reduced+1
            if !verbose && !(target == 10000 && gap == 75 && extra == 0) then continue
            let known := match (nr,target) with
              | (true,10000) => some 127924128
              | (true,10241) => some 128646784
              | (true,16384) => some 191969472
              | (false,10000) => some 91592000
              | _ => none
            let ceiling := match known with
              | none => "unpriced"
              | some base => if q.special == 0 then "none" else toString ((base-1)/q.special)
            IO.println s!"{nr} {target} {n} {bucket} {gap} {repr m} {q.butterflies} {q.centers} {q.words} {q.calls} {q.special} {q.repairs} {q.scratch} {ceiling}"
  IO.println s!"rows={rows} unsupportedStorage={invalid} wideRejected={rejected} wideLessWork={reduced}"

-- Compare complete pass mixes. The ratio and verification charge are
-- inputs rather than a claim about production hardware. Emit the largest
-- additional budget for setup, publication, certification and retries.
def goals : IO Unit := do
  let some a := View.solve 512 512 256 1 | throw (IO.userError "baseline solve")
  let g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨640⟩
  let c := View.decode 512 a.candidate
  let ρ := 1/(2:ℚ)^260
  let some box := Disk.scan g c ρ View.period View.period 0 Disk.initial
    | throw (IO.userError "divisor test")
  for refresh in [1,2,3] do
    let some b := View.solve 512 512 256 refresh | throw (IO.userError "candidate solve")
    let ok := Disk.acceptPair g c box ρ (1/2^256) c (View.decode 512 b.candidate)
    if !ok then throw (IO.userError "same-root test")
    for ratio in [40,50,60,75,100] do
      let base : Goal := ⟨0,a.fresh,a.frozen,0,100,0⟩
      let alt : Goal := ⟨0,b.fresh,b.frozen,0,100,0⟩
      let old := resultTime base 100 ratio
      let cost := resultTime alt 100 ratio
      IO.println s!"cheap={ratio}% refresh={refresh} certified={ok} fresh={b.fresh} reused={b.frozen} costs={cost}/{old} extraMustBeLessThan={old-cost}"

-- Source schema from HpSharkFloatTest. Trial zero warms up the device.
-- A summary is formed only when each policy has exactly one positive time
-- per trial. The short prefix and full-period evaluation stay separate.
structure Timing where
  task : String
  n : String
  steps : String
  i : Nat
  policy : String
  ms : Nat

def lowerMedian (a : Array Nat) := (a.qsort (· < ·))[(a.size-1)/2]!

def timingReport (path : String) : IO Unit := do
  let rows := (← IO.FS.readFile path).trimAscii.toString.splitOn "\n"
  if rows.head!.trimAscii.toString != "Mode,Active,Length,Trial,Build,Ms" then
    throw (IO.userError "unknown trial header")
  let mut ts : List Timing := []
  for line in rows.tail! do
    let [mode,n,steps,i,p,v] := line.trimAscii.toString.splitOn ","
      | throw (IO.userError "trial")
    let some k := i.toNat? | throw (IO.userError "index")
    let some ms := v.toNat? | throw (IO.userError "ms")
    if k != 0 then ts := ⟨mode,n,steps,k,p,ms⟩::ts
  for (mode,n,steps) in (ts.map fun t => (t.task,t.n,t.steps)).eraseDups.reverse do
    let trials := ts.filter (fun t => t.task == mode && t.n == n && t.steps == steps)
    let indices := (trials.map Timing.i).eraseDups
    let select := fun i name => do
      let [x] := trials.filter (fun t => t.i == i && t.policy == name)
        | throw (IO.userError s!"missing or duplicate {mode} {n} {steps} {i} {name}")
      if x.ms == 0 then throw (IO.userError "nonpositive time")
      pure x.ms
    for p in (trials.map Timing.policy).eraseDups.mergeSort do
      let mut ratios := #[]
      let mut times := #[]
      for i in indices do
        let b ← select i "B"
        let v ← select i p
        ratios := ratios.push ((10000*v+b/2)/b)
        times := times.push v
      let sorted := ratios.qsort (· < ·)
      let wins := (ratios.filter (· < 10000)).size
      IO.println s!"{mode} L={n} iters={steps} {p} ms={lowerMedian times} ratioBP={lowerMedian ratios} range={sorted[0]!}..{sorted.back!} wins={wins}/{indices.length}"

-- The published-orbit test measures from a fresh calculator through
-- publication. The first trial warms the device when repeats exist.
-- A full orbit with just one observation remains a single observation.
structure Published where
  view : Nat
  limit : Nat
  bits : Nat
  automatic : Nat
  period : Nat
  entries : Nat
  deriving BEq, Repr

def publication (dir : System.FilePath) (file : String) : IO (Published × Array Nat) := do
  let lines := (← IO.FS.readFile (dir / file)).trimAscii.toString.splitOn "\n"
  let mut key := none
  let mut times := #[]
  for line in lines, i in [:lines.length] do
    let fields := (line.trimAscii.toString.splitOn " ").map String.toNat?
    let [some v,some n,some bits,some gpu,some trial,some p,some count,some us] := fields
      | throw (IO.userError s!"invalid publication record in {file}")
    let sample : Published := ⟨v,n,bits,gpu,p,count⟩
    if file != s!"orbit-{v}-{n}.txt" || bits == 0 || gpu > 1 || us == 0 ||
        trial != i || count < 2 || count > n+1 || key.any (· != sample) ||
        (p == 0 && count != n+1) then
      throw (IO.userError s!"inconsistent publication {file} trial {i}")
    key := some sample
    if i > 0 || lines.length == 1 then times := times.push us
  let some k := key | throw (IO.userError "missing publication")
  return (k,times.qsort (· < ·))

def publishedReport (oldDir newDir : System.FilePath) : IO Unit := do
  let names := fun (dir : System.FilePath) => do
    let files ← dir.readDir
    return (files.toList.map (·.fileName) |>.filter (fun f =>
      f.startsWith "orbit-" && f.endsWith ".txt")).mergeSort
  let cases ← names oldDir
  if cases.isEmpty || cases != (← names newDir) then throw (IO.userError "publication case set")
  IO.println "Descriptive microseconds only. Separate runs cannot exclude system load or clock drift."
  for file in cases do
    let (a,x) ← publication oldDir file
    let (b,y) ← publication newDir file
    if a != b || x.size != y.size then throw (IO.userError s!"shape mismatch {file}")
    -- Two int64 header values, then two (exponent, mantissa) pairs
    -- per entry. Compare all encoded bits including the sign of zero.
    let path := s!"orbit-{a.view}-{a.limit}.bin"
    let data ← IO.FS.readBinFile (oldDir / path)
    if data.size != 8*(2+4*a.entries) || data != (← IO.FS.readBinFile (newDir / path)) then
      throw (IO.userError s!"published bytes {path}")
    let m := x.size/2
    let ratio := (10000*y[m]!+x[m]!/2)/x[m]!
    IO.println s!"{file} bits={a.bits} autoGPU={a.automatic} entries={a.entries} identical n={x.size} old={x[m]!} new={y[m]!} BP={ratio} minMaxBP={10000*y[0]!/x.back!}..{rounds (10000*y.back!) x[0]!}"

-- Rejected packing trial. The B20 shortcut requires reducing
-- the transform length. At a rejected trial, any gains must come from a
-- separate change such as pipeline scheduling or instruction placement.
def priceSensitivity : IO Unit := do
  -- Sweep the lower, central and upper synchronization scenarios from
  -- independent launches. Arrival imbalance is an extra conditional input.
  for price in [479687,563938,724813] do
    let k := (bill .residues true 10000 75).calls
    IO.println s!"sync={price}ps RNS collective-only ps={price*k} strictNRCap={(127924128-1)/k}ps"
    for (nr,base,fast) in [(false,91592000,71507520),(true,127924128,98142016)] do
      let saved := base-fast
      -- Hypothetical all-matrix sequence. The Newton zero seed and
      -- sparse steps can reduce the count of eligible transitions.
      let publications := 3*1000-1
      -- Units here are per entire prefix. Remove the balanced barrier
      -- saving before asking how much else the schedule must explain.
      let rest : ℤ := (1000*saved:ℕ) - (price*publications:ℤ)
      IO.println s!"NR={nr} balancedSavingPs={price*publications} residualPs={rest}"
  -- Failure charges are in normalized update-time units. The strict
  -- cutoff includes a complete replay, independently of the failure rate.
  for fast in [40,60,80,95] do
    for overhead in [0,5,10] do
      let total := 1000*100
      let paid := 1000*(fast+overhead)
      let threshold := if paid < total then toString ((total-paid-1)/100) else "impossible"
      IO.println s!"fast={fast}% setup={overhead}% maxRepairsPer1000={threshold}"

def main (args : List String) : IO Unit := do
  if let ["--published",oldDir,newDir] := args then return ← publishedReport oldDir newDir
  suppliedProfile
  holdout
  priceSensitivity
  if let _::path::_ := args.dropWhile (· != "--trials") then timingReport path
  if let _::path::_ := args.dropWhile (· != "--probe") then probes path
  costRows (args.contains "--all")
  if args.contains "--goals" then goals
