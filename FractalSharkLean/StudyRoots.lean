import FractalSharkProofs.ReferenceOrbit.GPU.Research.ScaledDisk
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CompletionCosts
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RootTrace
import FractalSharkProofs.ReferenceOrbit.GPU.Research.NewtonPublication
import FractalSharkProofs.ReferenceOrbit.GPU.Research.InteractiveNewton
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule

/-! Independent reader for --export-cpu-proof-traces Newton endpoint pairs.
Use a separate accuracy and period request, even when a file names them.
The disk center trajectory and all proper-divisor checks are recomputed. -/
open FractalSharkProofs.ReferenceOrbit
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open FractalSharkProofs.DirectPrecision.ReturnMap
open PrecisionEstimate (Parameter)

namespace RootEvidence
open RootTrace

def check (path : String) (period bits : ℕ) : IO Unit := do
  let (request,x,_) ← readRequest path period bits
  let g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨bits+384⟩
  let ε := 1/(2:ℚ)^bits
  let ρ := 2*ε
  let fast : FinalAcceptance.Attempt g := ⟨x,ρ,FinalAcceptance.scaled g 128,true⟩
  let full : FinalAcceptance.Attempt g := ⟨x,ρ,⟨g.normUp,fun _ => le_rfl⟩,true⟩
  if (FinalAcceptance.check request g {fast with completed := false}).isSome then
    throw (IO.userError "incomplete endpoint accepted")
  let some (_,_,box) := FinalAcceptance.accept request g [fast,full]
    | throw (IO.userError "seed, proper divisor, isolation or final correction rejected")
  -- Keep the absolute grid fixed for the independent signed-integer pass.
  -- Match the same short-norm attempt or its exact retry componentwise.
  let center : IntegerScan.Pair := ⟨⌊x.x*g.scale⌋,⌊x.y*g.scale⌋⟩
  let encoded := IntegerScan.pair g center
  if encoded.x != x.x || encoded.y != x.y then throw (IO.userError "off-grid proposal")
  let mut matched := false
  for keep in [128,0] do
    let some st := IntegerScan.scan g keep center (2^385) period (fun _ => false) period 0 default
      | continue
    let checked := IntegerScan.box g st
    if checked.z.x == box.z.x && checked.z.y == box.z.y && checked.d.x == box.d.x &&
        checked.d.y == box.d.y && checked.e == box.e && checked.r == box.r && checked.t == box.t then
      matched := true
      break
  unless matched do throw (IO.userError "integer and rational scans diverged")
  -- A second point outside the isolating disk must fail even if the
  -- original comparison succeeded. Never trust the native success flag.
  if Disk.acceptPair g x box ρ ε x ⟨x.x+3*ε,x.y⟩ then throw (IO.userError "negative control")
  IO.println s!"period={period} bits={bits} seed, least period, shared root, two corrections verified"
  (← IO.getStdout).flush

-- A zero of the second return also solves the fourth return. Only the
-- least period may pass. An uncertain disk must permit a fresh retry.
def controls : IO Unit := do
  let g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨640⟩
  let x : Parameter := ⟨-1,0⟩
  let request : FinalAcceptance.Request := ⟨x,1/16,2,256,x⟩
  let a : FinalAcceptance.Attempt g := ⟨x,2*request.ε,FinalAcceptance.scaled g 128,true⟩
  let large := {a with radius := 2}
  let test := fun (stop : ℕ → Bool) =>
    IntegerScan.scan g 128 ⟨-(2^640),0⟩ 1 67 stop 67 0 default
  if (test (fun _ => false)).isNone || (test (· == 64)).isSome ||
      IntegerScan.down g (-1) 0 != -1 || IntegerScan.up g (-1) 0 != 0 then
    throw (IO.userError "cancellation or signed rounding controls")
  if (FinalAcceptance.check request g large).isSome ||
      (FinalAcceptance.accept request g [large,a]).isNone ||
      (FinalAcceptance.check {request with period := 4} g a).isSome ||
      (FinalAcceptance.check {request with period := 0} g a).isSome ||
      (FinalAcceptance.check {request with seed := ⟨0,0⟩} g a).isSome ||
      (FinalAcceptance.check {request with incumbent := ⟨0,0⟩} g a).isSome then
    throw (IO.userError "isolation controls")


def twice (z : Parameter) : Parameter := ⟨2*z.x, 2*z.y⟩

inductive Predictor | newton | halley | chord
  deriving BEq, Repr

-- Only the current and previous endpoint are available to a predictor.
-- Chord uses a residual divided difference. A zero denominator means retry.
def predict (g : IntegerScan.G) (m : Predictor) (p : Pass) (prev : Option Pass) :
    Option Parameter := do
  match m with
  | .newton => CorrectingScan.proposal g p.c p.z p.d
  | .halley =>
    CorrectingScan.proposal g p.c (twice (mul p.z p.d))
      (sub (twice (mul p.d p.d)) (mul p.z p.h))
  | .chord =>
    let prior ← prev
    CorrectingScan.proposal g p.c (mul p.z (sub p.c prior.c)) (sub p.z prior.z)

-- Floor of -log₂ of the max norm, clipped to [0, limit]. A zero step
-- can request a certificate, but can never bypass the scan.
def bitsNear (z : Parameter) (limit : ℕ) : ℕ :=
  let a := Disk.lower z
  if a == 0 then limit else
  let k := min limit (a.den.log2 - a.num.natAbs.log2)
  if a * (2:ℚ)^k ≤ 1 then k else k-1

def price (b : Budget) (count saved : ℕ) (accepted : Bool) : IO Unit := do
  if count == 0 then return
  let mut lines := #[]
  for stress in [false,true] do
    let baseline := if stress then b.gpu.hi else b.gpu.mid
    let suffix := if stress then saved*3/4 else saved
    let credit := if stress then b.check.lo else b.check.mid
    if suffix+credit ≥ baseline then throw (IO.userError "suffix exceeds full solve")
    -- Prediction overhead, any extra transfer and actual scan work must
    -- *together* fit the quote, amortized over counted attempts.
    let a : CompletionCosts.Attempt :=
      ⟨baseline-(suffix+credit),suffix,credit,count,0,accepted⟩
    let quote := fun (deadline : ℕ) => CompletionCosts.ceiling deadline (a.time 0) count
    let fee := if stress then b.check.hi else b.check.mid
    let cpu := if stress then b.mt.lo else b.mt.mid
    lines := lines.push s!"stress={stress} ns1x={a.time fee} ns2x={a.time (2*fee)} max5pct={quote (baseline*95/100)} maxMT={quote (cpu-1)}"
  for line in lines do IO.println line

inductive Study | single | guards | scaled | publication
  deriving BEq

def configs : Study → List (Nat × Option Nat)
  | .single => [(64,none)]
  | .guards => [0,32,64,128].map (·,none)
  | .scaled => [8,16,24,32,64,128,0].map (64,some ·)
  | .publication => [0,32,64,128,160].flatMap fun guard =>
      [16,32,64,0].map (guard,some ·)

-- The trace records the input radius before its square is stored. Use
-- the exact square here. Live publication must use the native squared
-- argument. Test three possible destination word budgets on one scan.
def publish (q : FinalAcceptance.Request) (g : IntegerScan.G) (a : IntegerScan.Pair)
    (r : ℤ) (s : DualRadius.Joint) (x original : Parameter) (width : Nat) : IO Bool := do
  let some t := DivisionGrid.correct g a s.small.z s.small.d
    | throw (IO.userError "singular after gate")
  let precise := IntegerScan.pair g t
  if x.x != precise.x || x.y != precise.y then throw (IO.userError "signed division mismatch")
  let sq := q.radius^2
  let mut mask := 0
  let mut digits := #[]
  let mut same := 0
  for extra in [0,1,2] do
    let stored := DivisionGrid.store t width ((q.bits+width-1)/width+extra)
    let y := IntegerScan.pair g stored
    if StoredCorrection.check q sq g a r s y then mask := mask + 2^extra
    if y.x == original.x && y.y == original.y then same := same + 2^extra
    digits := digits.push (bitsNear (sub x y) g.fractionBits)
  if StoredCorrection.check q sq g a r s (⟨x.x+4*q.ε,x.y⟩ : Parameter) then
    throw (IO.userError "accepted displaced copy")
  IO.println s!"  publication mask={mask} same={same} lossBits={digits}"
  -- Model two extra words as seen in the saved MPIR pairs. No actual
  -- copy is trusted on its width alone. Check y again in production.
  return mask ≥ 4

def replayPasses (dir : String) (period goal : ℕ) (study : Study) (log : Option String) : IO Unit := do
  let budget ← match log with
    | none => pure none
    | some path => do pure (some (← timings path period goal))
  if let some b := budget then IO.println s!"verified ns {period} {goal} {repr b}"
  let stem := s!"{dir}/gpu-{period}-{goal}"
  let (q,original,limbWidth) ← readRequest (stem++".root") period goal
  let rows ← readPasses (stem++".passes") period goal limbWidth
  let some first := rows[0]? | throw (IO.userError "empty passes")
  if first.c.x != q.seed.x || first.c.y != q.seed.y then throw (IO.userError "seed mismatch")
  let g : IntegerScan.G := ⟨goal+384⟩
  let total := (rows.map (·.ns)).toList.sum
  let launch := (rows.map (·.launch)).toList.sum
  let tables := (rows.map (·.tables)).toList.sum
  let mut steps := []
  for a in rows do
    let some x := predict g .newton a none | throw (IO.userError "zero slope")
    steps := (bitsNear (sub a.c x) g.fractionBits) :: steps
  IO.println s!"passStudy {period} {goal} passes={rows.size} stepBits={steps.reverse} ns={total} launch={launch} tables={tables}"
  -- Include every failed scan in the fee. The saved work is the suffix
  -- after the *last* attempted endpoint on a success, and zero on failure.
  -- The executable has no access to the incumbent until after prediction.
  for model in [Predictor.newton,.halley,.chord] do
    if (study == .scaled || study == .publication) && model == .chord then continue
    for (guard,width) in configs study do
      let diskBits := (goal+1)/2 + guard
      let r : ℤ := 2^(g.fractionBits-diskBits)
      let mut prev := none
      let mut trials := 0
      let mut paid := 0
      let mut accepted : Option (Nat × Nat) := none
      for a in rows, i in [:rows.size] do
        -- The last endpoint has no suffix to save. Reuse the original
        -- path including its original certificate if the screen fails.
        if i+1 == rows.size then break
        paid := paid + a.ns
        let p := predict g model a prev
        prev := some a
        let some x := p | continue
        let dx := bitsNear (sub x a.c) g.fractionBits
        let estimate := if model == .chord then dx else 2*dx
        if min estimate a.bits < diskBits then continue
        trials := trials+1
        let center := CorrectingScan.center g x
        let sim := match width with
          | none => DualRadius.scan g 128 center r (DualRadius.wide q g r) period
            (fun _ => false) period 0 default
          | some w => ScaledDisk.calculate q g 128 w center r (fun _ => false)
        let some s := sim | continue
        let some y := DualRadius.gate q g center r s | continue
        if study == Study.publication then
          if !(← publish q g center r s y original limbWidth) then
            continue
        else if width.isSome then
          -- A second uncompressed scan is an audit only. The inclusion
          -- theorem justifies omitting this audit from the solver fee.
          let some uncompressed := DualRadius.run q g 128 center r (fun _ => false)
            | throw (IO.userError "compressed false positive")
          if y.x != uncompressed.x || y.y != uncompressed.y then
            throw (IO.userError "changed final correction")
        -- A live solver could stop here. In this replay we also require the
        -- independently supplied CPU result to pass the same tight test.
        let some w := CorrectingScan.finish q g center r (IntegerScan.box g s.small)
          | throw (IO.userError "search success with unresolved CPU comparison")
        if w.x != y.x || w.y != y.y then throw (IO.userError "off-center proposal changed")
        -- This independent comparison with the published proposal is
        -- for reporting only. Neither the threshold nor y uses it.
        let distBits := bitsNear (sub y original) g.fractionBits
        accepted := some (i+1,distBits)
        break
      let saved := if accepted.isSome then total-paid else 0
      let extra := trials - (if accepted.isSome then 1 else 0)
      IO.println s!"predict {period} {goal} {repr model} guard={guard} envelope={width} accepted={accepted} scans={trials} extra={extra} savedNs={saved}"
      if let some b := budget then price b trials saved accepted.isSome
      (← IO.getStdout).flush

def passControls : IO Unit := do
  let g : IntegerScan.G := ⟨640⟩
  let x : Parameter := ⟨-1,0⟩
  let q : FinalAcceptance.Request := ⟨x,1/16,2,256,x⟩
  let c := CorrectingScan.center g ⟨-1+1/2^168,0⟩
  let attempt := fun (r : FinalAcceptance.Request) (stop : ℕ → Bool) =>
    CorrectingScan.run r g 128 c (2^480) stop
  let noStop := fun _ : ℕ => false
  let safe := fun (request : FinalAcceptance.Request) (stop : ℕ → Bool) =>
    DualRadius.run request g 128 c (2^480) stop
  -- Cancellation is sampled once per 64 steps. Polling at 1 would
  -- silently change the protocol when comparing fused and old scans.
  let tall := fun (stop : ℕ → Bool) =>
    DualRadius.scan g 128 ⟨-(2^640),0⟩ 1 1 67 stop 67 0 default
  let scaled := fun (r : ℤ) (stop : ℕ → Bool) => ScaledDisk.run q g 128 32 c r stop
  if (scaled (2^480) noStop).isNone || (scaled 0 noStop).isSome ||
      (scaled (-1) noStop).isSome || (scaled (2^480) (· == 0)).isSome ||
      (tall noStop).isNone || (tall (· == 64)).isSome ||
      (safe q noStop).isNone || (safe {q with radius := 2} noStop).isSome ||
      (safe {q with incumbent := ⟨113,2⟩} noStop).isNone ||
      (safe {q with period := 4} noStop).isSome || (safe q (· == 0)).isSome ||
      (safe {q with bits := 0} noStop).isSome || (safe {q with period := 0} noStop).isSome ||
      (attempt {q with bits := 0} noStop).isSome || (safe q (· == 1)).isNone ||
      (attempt q noStop).isNone || (attempt {q with period := 4} noStop).isSome ||
      (attempt {q with period := 0} noStop).isSome || (attempt q (· == 0)).isSome ||
      (attempt {q with incumbent := ⟨-1+1/2^220,0⟩} noStop).isSome ||
      (attempt {q with seed := ⟨0,0⟩} noStop).isSome ||
      (CorrectingScan.proposal g x x ⟨0,0⟩).isSome ||
      (← hdr "0 4607182418800017408") != 1 || (← hdr "1 13830554455654793216") != -2 then
    throw (IO.userError "correction scan controls")

-- Unlike the cost study, compare exact numerical data only. A forced
-- engine label is evidence about the execution path, never the arithmetic.
def passes (dir mode : String) (p b width : ℕ) : IO (Array Pass) := do
  let path := s!"{dir}/gpu-{p}-{b}.passes"
  let some line := (← IO.FS.lines path)[0]? | throw (IO.userError "empty pass trace")
  if line.trimAscii.toString != s!"passes2 {p} {b} {width} {mode}" then
    throw (IO.userError s!"wrong engine request in {path}")
  readPasses path p b width

def comparePasses (p b : ℕ) (mode : String) (a z : Array Pass) : IO Unit := do
  if a.isEmpty || a.size != z.size then throw (IO.userError s!"{mode} pass count")
  for i in [:a.size] do
    let some x := a[i]? | throw (IO.userError "missing Direct state")
    let some y := z[i]? | throw (IO.userError "missing comparison state")
    unless x.bits == y.bits && x.active == y.active &&
        NewtonPublication.same x.c y.c && NewtonPublication.same x.z y.z &&
        NewtonPublication.same x.d y.d && NewtonPublication.same x.h y.h do
      throw (IO.userError s!"{mode} changed numerical state at {p}/{b} pass {i}")

/-- Audit fresh, full-width runs with room for four final guard words. Check
the active width, arithmetic selection and every published endpoint without
replaying millions of steps. The independent root certificate is separate. -/
def traces (p b width : ℕ) (args : List String) : IO Unit := do
  unless p > 0 && b > 0 && (width == 32 || width == 64) &&
      !args.isEmpty && args.length % 2 == 0 do
    throw (IO.userError "expected period, precision, MPIR word width and engine/directory pairs")
  let mut prior : Array Pass := #[]
  for i in [:args.length/2] do
    let mode := args[2*i]!
    let entries ← passes args[2*i+1]! mode p b width
    if entries.size < 2 then throw (IO.userError "missing main or final pass")
    let mut table := none
    for h : j in [:entries.size] do
      let e := entries[j]
      let target := if j+1 == entries.size then b+128 else b
      let expected := if mode == "auto" then
          ColumnRouting.direct .newton e.active p (table != some e.active)
        else mode == "direct"
      unless e.bits == target && e.direct == expected do
        throw (IO.userError s!"unexpected {mode} precision or routing at pass {j}")
      if !e.direct then table := some e.active
    if !prior.isEmpty then comparePasses p b mode prior entries
    prior := entries
    IO.println s!"{p}/{b} {mode} passes={entries.size} direct={(entries.filter (·.direct)).size}"

-- Recompute the common disk on the fresh ST endpoint. A Global Auto
-- selection that resolves to the CPU cannot be expected to emit GPU passes
-- or follow the same trajectory. It must still isolate the same root.
def compareEngines (direct global : String) (controls : List (String × String))
    (p b workers : ℕ) : IO Unit := do
  let gpu := ColumnRouting.gpu (ColumnRouting.words b) p workers true
  let stem := fun (dir : String) (device : Bool) =>
    s!"{dir}/{if device then "gpu" else "cpu"}-{p}-{b}.root"
  let (q,x,width) ← readRequest (stem direct true) p b
  let initial ← passes direct "direct" p b width
  let mut endpoints := [x]
  let forced := controls.map (fun (dir,mode) => (dir,mode,true))
  for (dir,mode,device) in forced ++ [(global,"auto",gpu)] do
    let (r,y,w) ← readRequest (stem dir device) p b
    unless width == w && q.radius == r.radius && NewtonPublication.same q.seed r.seed do
      throw (IO.userError s!"{dir} compared a different request")
    if device then
      comparePasses p b mode initial (← passes dir mode p b w)
      unless NewtonPublication.same x y && NewtonPublication.same q.incumbent r.incumbent do
        throw (IO.userError s!"{dir} output or CPU comparator changed")
    else
      if ← System.FilePath.pathExists s!"{dir}/gpu-{p}-{b}.passes" then
        throw (IO.userError "unexpected GPU trace for CPU selection")
      endpoints := y :: r.incumbent :: endpoints
  let g : IntegerScan.G := ⟨b+384⟩
  let a : FinalAcceptance.Attempt g := ⟨q.incumbent,2*q.ε,FinalAcceptance.scaled g 128,true⟩
  let mut checked : List Parameter := []
  for z in endpoints do
    if checked.any (NewtonPublication.same z) then continue
    let verify := fun (attempt : FinalAcceptance.Attempt g) =>
      NewtonPublication.admit q (q.radius^2) g attempt z true false
    unless verify a || verify {a with norm := ⟨g.normUp,fun _ => le_rfl⟩} do
      throw (IO.userError s!"{p}/{b} failed common isolation or correction")
    checked := z :: checked
  IO.println s!"{p}/{b} Direct passes={initial.size}, global GPU={gpu}, certified common root"
  (← IO.getStdout).flush

-- Checkpoint coordinates are printed as signed digits with an implicit
-- point before the first digit and a decimal, not binary, scale exponent.
-- Read the serialized rational exactly, without first rounding through MPIR.
private def field (lines : Array String) (name : String) : IO (List String) := do
  let [row] := (lines.filter (·.startsWith (name ++ ": "))).toList
    | throw (IO.userError s!"missing or duplicate {name}")
  return (row.trimAscii.toString.splitOn " ").drop 1

private def decimal (lines : Array String) (name : String) : IO ℚ := do
  let [e,d] ← field lines name | throw (IO.userError s!"invalid {name}")
  let some exp := e.toInt? | throw (IO.userError "decimal exponent")
  let some num := d.toInt? | throw (IO.userError "decimal digits")
  let digits := d.length - (d.startsWith "-").toNat
  if exp.natAbs > 64000000 || digits > 16777216 then
    throw (IO.userError "checkpoint value exceeds reader limits")
  return (num:ℚ) * (10:ℚ)^(exp - (digits:ℤ))

/-- Necessary geometric test for a proposed first evaluation width.
This says nothing about the accuracy of the orbit at a passing width. -/
def checkpointGrid (path period target : String) : IO Unit := do
  let some p := period.toNat? | throw (IO.userError "period")
  let some bits := target.toNat? | throw (IO.userError "target")
  let lines ← IO.FS.lines path
  if p == 0 || bits == 0 || bits > 16777216 || (← field lines "period") != [toString p] ||
      (← field lines "coord_prec") != [toString bits] then
    throw (IO.userError "checkpoint request mismatch")
  let x ← decimal lines "cand_re"
  let y ← decimal lines "cand_im"
  let s ← decimal lines "sqrRadius"
  let u ← decimal lines "c_re"
  let v ← decimal lines "c_im"
  unless 0 < s do throw (IO.userError "positive squared search radius required")
  let distance := (u-x)^2 + (v-y)^2
  let gap := fun b => InteractiveNewton.SeedGrid.gap ⟨32,b⟩ x y
  let logRatio := fun (g : ℚ) =>
    if g == 0 then "exact" else toString (Int.log 2 (g/s) / 2)
  IO.println s!"period={p} target={bits} inDisk={decide (distance ≤ s)} originDisk={decide (u^2+v^2 ≤ 1/64^2)}"
  IO.println s!"floor(log2(distance/radius)) for saved iterate = {logRatio distance}"
  -- The two adjacent tests are the witnesses in SeedGrid.minimum.
  let mut lo := 1
  let mut hi := bits
  while lo < hi do
    let mid := (lo+hi)/2
    if gap mid ≤ s then hi := mid else lo := mid+1
  if s < gap bits then
    IO.println "no representable point up to the target width"
  else
    unless gap lo ≤ s && (lo == 1 || s < gap (lo-1)) do
      throw (IO.userError "minimum precision witnesses disagree")
    IO.println s!"minimum significand bits to reach search disk = {lo}"
  for limbs in Schedule.supported do
    let width := 32*limbs
    let best := gap width
    IO.println s!"storage={limbs} bits={width} fits={decide (best ≤ s)} floor(log2(best distance/radius))={logRatio best}"
    if bits ≤ width then break

structure CpuAnswer where
  seed : Parameter
  square : ℚ
  center : Parameter

/-- Decode the raw 64-bit MPIR limbs independently of the decimal checkpoint.
The expected period and target width come from the caller. -/
def cpuAnswer (path : String) (period bits : ℕ) : IO CpuAnswer := do
  let [request,re,im,r,u,v] := (← IO.FS.lines path).toList
    | throw (IO.userError "expected CPU answer")
  let [p,b] := request.trimAscii.toString.splitOn " " | throw (IO.userError "request")
  unless p == toString period && b == toString bits && period > 0 && bits > 0 && bits ≤ 16777216 do
    throw (IO.userError "wrong CPU request")
  let x ← scalar 64 re
  let y ← scalar 64 im
  let s ← scalar 64 r
  let a ← scalar 64 u
  let d ← scalar 64 v
  unless 0 < s && (a-x)^2 + (d-y)^2 ≤ s do throw (IO.userError "answer outside seed disk")
  return ⟨⟨x,y⟩,s,⟨a,d⟩⟩

/-- Discharge the separation hypothesis of NewtonPublication.recenter on exact
saved answers. The independent scans of both centers are still required.
Agreement at the requested significand width is a separate observation. -/
def resumes (period bits : ℕ) (fresh : String) (paths : List String) : IO Unit := do
  let ref ← cpuAnswer fresh period bits
  let g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨bits+384⟩
  let f : FractalSharkProofs.DirectPrecision.Format := ⟨32,bits⟩
  let ε := 1/(2:ℚ)^bits
  if paths.isEmpty then throw (IO.userError "missing comparison answer")
  for path in paths do
    let a ← cpuAnswer path period bits
    unless NewtonPublication.same a.seed ref.seed && a.square == ref.square do
      throw (IO.userError "different search disks")
    let gap := g.normUp (sub ref.center a.center)
    unless gap ≤ ε do throw (IO.userError "separate centers need a common scan")
    let equal := NewtonPublication.same ref.center a.center
    let rounded := f.round a.center.x == f.round ref.center.x &&
      f.round a.center.y == f.round ref.center.y
    IO.println s!"{path} raw={equal} requested rounding={rounded} log2(distance upper)={Int.log 2 gap}"

/-- Check the native seed displacement on *binary* MPIR inputs independently
of the decimal checkpoint reader. Escape indices are the first sampled
prefix with a large component. They are observations, not escape proofs. -/
def cpuWidths (answer sweep : String) : IO Unit := do
  let ⟨⟨x,y⟩,s,_⟩ ← cpuAnswer answer 1903002 43587
  let rows ← IO.FS.lines sweep
  let widths := #[4000,4128,8192,16384,22293,22294,32768,43587]
  let header := "bits round inDisk narrowEscape wideEscape seedZ seedD evalZ evalD " ++
    "proposed stepDistance stepError proposedInDisk"
  unless rows.size == widths.size+1 && rows[0]!.trimAscii.toString == header do
    throw (IO.userError "incomplete width sweep")
  for i in [:widths.size] do
    let width := widths[i]!
    let row ← (rows[i+1]!.trimAscii.toString.splitOn " ").toArray.mapM fun token => do
      let some z := token.toInt? | throw (IO.userError "width field")
      pure z
    let dist := InteractiveNewton.SeedGrid.gap ⟨32,width⟩ x y
    let exponent := if dist == 0 then -(2^31:ℤ) else Int.log 2 dist
    let inside := decide (dist ≤ s)
    unless row.size ≥ 5 && row[0]! == width && row[1]! == exponent &&
        row[2]! == inside.toNat && inside == (width ≥ 22294) do
      throw (IO.userError s!"binary seed displacement at {width}")
    let narrow := row[3]!
    let wide := row[4]!
    for endIndex in [narrow,wide] do
      unless 0 ≤ endIndex && endIndex ≤ 1903002 &&
          (endIndex == 1903002 || endIndex % 16 == 0) do
        throw (IO.userError "invalid sampled escape")
    let fields := if wide != 0 then 5 else if narrow != 0 then 7 else 13
    unless row.size == fields && (width < 43587 || fields == 13) do
      throw (IO.userError "missing or extraneous endpoint fields")
    if fields < 13 then
      IO.println s!"{width} seed in disk={inside} escaped by narrow={narrow} wide={wide}"
    else
      -- Rounding the parameter changes the orbit even in wide arithmetic.
      -- Subtracting the two orbits at the same input isolates arithmetic.
      let proposed := row[9]!
      let disk := Int.log 2 s
      unless (row[12]! == 1 && proposed ≤ disk || row[12]! == 0 && disk ≤ proposed) &&
          (width < 43587 || row[12]! == 1) do
        throw (IO.userError "inconsistent correction distance")
      IO.println (s!"{width} seed in disk={inside} squared error exponents " ++
        s!"from input z={row[5]!} d={row[6]!} from arithmetic z={row[7]!} d={row[8]!} " ++
        s!"proposal vs wide seed={row[11]!}, in disk={row[12]!}")

end RootEvidence

def main (args : List String) : IO Unit := do
  if let "--traces" :: p :: b :: w :: rest := args then
    let some [period,bits,width] := [p,b,w].mapM String.toNat?
      | throw (IO.userError "invalid trace dimensions")
    return ← RootEvidence.traces period bits width rest
  RootEvidence.controls
  if let "--resumes" :: p :: b :: fresh :: paths := args then
    let some n := p.toNat? | throw (IO.userError "period")
    let some k := b.toNat? | throw (IO.userError "bits")
    return ← RootEvidence.resumes n k fresh paths
  if let ["--cpu-widths",answer,sweep] := args then return ← RootEvidence.cpuWidths answer sweep
  if let ["--checkpoint-grid",path,period,bits] := args then
    return ← RootEvidence.checkpointGrid path period bits
  if let "--compare" :: direct :: ntt :: auto :: global :: rest := args then
    -- Existing four-arm captures were made with a CPU team. Any logical
    -- processor count of three or more makes the same selection.
    if rest.length > 1 then throw (IO.userError "expected at most one processor count")
    let some workers := (rest.headD "3").toNat? | throw (IO.userError "invalid processor count")
    for (p,b) in [(43,512),(256,4096),(1024,8192),(16045,512),(16045,8192)] do
      RootEvidence.compareEngines direct global [(ntt,"ntt"),(auto,"auto")] p b workers
    -- The extra global / Direct comparison includes real and complex
    -- requests. Reject missing pairs rather than dropping a difficult root.
    if !rest.isEmpty then
      for (p,b) in [(1024,6144),(1024,7168),(1024,10240),(1024,12288),(1024,16384),
                    (16045,6144),(16045,10240),(16045,12288)] do
        RootEvidence.compareEngines direct global [] p b workers
    return
  if let "--passes" :: dir :: extra := args then
    let study := match extra.head? with
      | some "--sweep" => RootEvidence.Study.guards
      | some "--scaled" => .scaled
      | some "--publication" => .publication
      | _ => .single
    let log ← match (if study == .single then extra else extra.drop 1) with
      | [] => pure none
      | ["--timings",path] => pure (some path)
      | _ => throw (IO.userError "expected --passes DIR [--sweep|--scaled|--publication] [--timings runner.log]")
    RootEvidence.passControls
    for (p,b) in [(43,512),(256,4096),(1024,8192),(16045,512),(16045,8192)] do
      RootEvidence.replayPasses dir p b study log
    return
  match args with
  | [path,p,k] =>
    let some n := p.toNat? | throw (IO.userError "period")
    let some b := k.toNat? | throw (IO.userError "bits")
    RootEvidence.check path n b
  | [dir,backend] =>
    unless ["cpu","gpu"].contains backend do throw (IO.userError "backend")
    for (p,b) in [(43,512),(256,4096),(1024,8192),(16045,512),(16045,8192)] do
      RootEvidence.check s!"{dir}/{backend}-{p}-{b}.root" p b
  | _ => throw (IO.userError "expected path period bits or directory cpu|gpu")
