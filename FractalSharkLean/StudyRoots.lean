import FractalSharkProofs.ReferenceOrbit.GPU.Research.ScaledDisk
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CompletionCosts
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RootTrace
import FractalSharkProofs.ReferenceOrbit.GPU.Research.NewtonPublication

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

-- Recompute the common disk on the fresh ST endpoint. A Global Auto
-- selection that resolves to the CPU cannot be expected to emit GPU passes
-- or follow the same trajectory. It must still isolate the same root.
def compareEngines (direct ntt auto global : String) (p b : ℕ) : IO Unit := do
  let gpu := ColumnRouting.gpu (ColumnRouting.words b) p true
  let stem := fun (dir : String) (device : Bool) =>
    s!"{dir}/{if device then "gpu" else "cpu"}-{p}-{b}.root"
  let (q,x,width) ← readRequest (stem direct true) p b
  let initial ← passes direct "direct" p b width
  let mut endpoints := [x]
  for (dir,mode,device) in [(ntt,"ntt",true),(auto,"auto",true),(global,"auto",gpu)] do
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
  IO.println s!"{p}/{b} identical GPU passes={initial.size}, global GPU={gpu}, certified common root"
  (← IO.getStdout).flush

end RootEvidence

def main (args : List String) : IO Unit := do
  RootEvidence.controls
  if let ["--compare",direct,ntt,auto,global] := args then
    for (p,b) in [(43,512),(256,4096),(1024,8192),(16045,512),(16045,8192)] do
      RootEvidence.compareEngines direct ntt auto global p b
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
