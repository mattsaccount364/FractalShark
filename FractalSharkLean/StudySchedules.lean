import FractalSharkProofs.ReferenceOrbit.GPU.Research.DecisionCosts

/-! Conditional single-grid arithmetic screens, separate from root and
publication prices. A positive rate ceiling is a measurement target only.
Repeated child passes are sequential phases inside the same grid. -/

open FractalSharkProofs.ReferenceOrbit.GPU
open Research Schedule Architectures DecisionCosts

namespace Schedules

structure Offer where
  name : String
  work : Work

-- The inverse algorithm in StudyTruncated has one incomplete child at
-- each split. Charge reconstruction of either the omitted sums or the
-- missing weighted differences. A full subtree needs no such work.
def rebuild : Nat → Nat → Nat
  | 0,_ => 0
  | s+1,k =>
    let h := 2^s
    if k == 0 || 2*h ≤ k then 0 else
    if k ≤ h then h+rebuild s k else 2*h-k+rebuild s (k-h)

def widePlan (nr signed : Bool) (storage n gap : Nat) (q : Production.Shape) : Option Work := do
  let e := -(32*(n:Int))
  let a : OperandPlan.Frame := {
    storage, limbs := n, derivative := if nr then n else 0
    x := some e, y := some (e+gap), cx := some e, cy := some e
    dx := if nr then some e else none, dy := if nr then some (e+gap) else none
    one := if nr then some (e+1) else none }
  for w in [27,26,25,24,23,22,21,20] do
    let .ok t k := OperandPlan.trial a w signed | continue
    if t < q.stage then
      let plan := ntt nr ⟨w,t,k⟩
      return {plan with units := (if nr then 4 else 2)*(Production.span w n gap+signed.toNat)}
  none

def menu (nr : Bool) (storage n gap : Nat) (q : Production.Shape) (baseWork : Work) :=
  let s := q.stage
  let width := 2^s
  let a := Production.span q.width n gap
  let k := 2*a-1
  let streams := transforms nr/2
  let realProducts := if nr then 7 else 3
  let live := PartialTransforms.live s k
  let short := ntt nr {q with stage := s-1}
  let truncated : Work := {baseWork with
    butterflies := 2*streams*live, products := products nr*k
    units := streams*rebuild s k}
  let cut := width/2
  let b := rounds a 4
  -- Four equal blocks, ten retained block products. The incoming
  -- carry still needs a proof or an exact replay. The endpoint row
  -- is included. Temporary buffers and reductions are separate.
  let school := alternative nr n gap q baseWork .high
  let upper : Work := {school with
    units := realProducts*10*b*b
    scratchBytes := 8*streams*8*b}
  let cyclic := alternative nr n gap q baseWork .cyclic
  let childStage := Plan.stages 1 (2*(k-cut)-1)
  let child := ntt nr {q with stage := childStage}
  -- A transform of the top k-cut digits of each operand recovers the
  -- wrapped coefficients. Keep separate rows for this and scalar repair.
  let recursive : Work := {short with
    butterflies := short.butterflies+child.butterflies
    products := short.products+child.products
    exchanges := short.exchanges+child.exchanges
    sync := short.sync+child.sync+2, units := streams*(k-cut)
    scratchBytes := short.scratchBytes+child.scratchBytes}
  let blocks : Work := {short with
    butterflies := 4*short.butterflies, products := 4*short.products
    exchanges := 4*short.exchanges, sync := 4*short.sync+3
    units := 4*streams*cut, scratchBytes := short.scratchBytes+8*streams*width}
  let out : List Offer := [
    ⟨"truncated",truncated⟩,
    ⟨"zero-input", {baseWork with
      units := streams*(width-a),
      butterflies := baseWork.butterflies-streams*(width/2-a)}⟩,
    ⟨"upper-four",upper⟩,
    ⟨"middle", {school with units := realProducts*(Portfolio.triangular a+2*a)}⟩,
    ⟨"overlap",blocks⟩,
    ⟨"two-fields",{baseWork with
      butterflies := 2*baseWork.butterflies, products := 2*baseWork.products
      exchanges := 2*baseWork.exchanges, units := streams*k
      sync := 2*baseWork.sync+1, scratchBytes := 2*baseWork.scratchBytes}⟩,
    -- Optimistic bound in which all ordered carry cost vanishes.
    -- A replay or local work consumes the resulting headroom.
    ⟨"prefix-two",{baseWork with units := 2*baseWork.carry, carry := 0}⟩,
    ⟨"redundant",alternative nr n gap q baseWork .redundant⟩]
  let out := if cut < k then
    Offer.mk "cyclic-child" recursive :: Offer.mk "cyclic-direct" cyclic :: out else out
  let out := match widePlan nr false storage n gap q with
    | some w => Offer.mk "unsigned" w :: out
    | none => out
  let out := match widePlan nr true storage n gap q with
    | some w => Offer.mk "signed" w :: out
    | none => out
  -- Existing redesigned families use the identical accounting rules.
  let others : List Kind := [.crtTree,.dualRns,.sequential,.byteMma,.byteDot,.karatsuba,.toom,
    .spectral,.split,.complexFFT]
  out ++ others.map (fun kind => Offer.mk (reprStr kind) (alternative nr n gap q baseWork kind))

-- Weight the incumbent's residual as a variable mixture of matched
-- channels. The extremal prices assign the entire residual to one
-- channel. New gather/widen work is debited from extra headroom too.
def ratios (x y : Work) : List Nat := Id.run do
  let mut rs := [10000]
  for (a,b) in [(x.butterflies,y.butterflies),(x.products,y.products),
      (x.exchanges,y.exchanges),(x.carry,y.carry),(x.gather,y.gather)] do
    if a != 0 then rs := rounds (10000*b) a :: rs
  return rs

def joins (x : Work) := 1000*x.sync+x.entry

def budgets (prices : List Nat) (cost : Nat) (x y : Work) : List (Int × Int × Option Nat) := Id.run do
  let rs := ratios x y
  let mut result := []
  for sync in prices do
    let residual := cost-joins x*sync
    let fixed := fun ratio => joins y*sync+rounds (residual*ratio) 10000
    let room := fun ratio => ((95*cost:Int)/100-fixed ratio)/1000000
    let unknown := y.units+y.widen+(if x.gather == 0 then y.gather else 0)+
      (if x.exchanges == 0 then y.exchanges else 0)
    let optimistic := rs.foldl min 10000
    let pessimistic := rs.foldl max 10000
    -- Signed ns per thousand steps, then fs per new event. An extra
    -- launch, successful repair, or certification is never implicit.
    result := (room optimistic,room pessimistic,
      cap cost (fixed optimistic) (1000*unknown))::result
  return result.reverse

def run (verbose : Bool) : IO Unit := do
  for nr in [false,true] do
    let mut rows := 0
    let mut signed := 0
    let mut tft := 0
    let mut signedOnly := 0
    let mut invalid := 0
    for storage in supported do
      for n in ([storage/2+1,5*storage/8,3*storage/4,storage,10000,10241,11892,16384]).eraseDups do
        if n ≤ storage/2 || n > storage then continue
        for extra in [0,2,n] do
          let active := n+extra
          let some size := capacity active | invalid := invalid+1; continue
          for gap in [0,128,26578] do
            let some (_,control) := base nr storage n gap | throw (IO.userError "control")
            let some (shape,w) := base nr size active gap | throw (IO.userError "expanded")
            if 2*Production.span shape.width active gap-1 > 2^shape.stage then
              throw (IO.userError "support")
            let choices := menu nr size active gap shape w
            if (choices.any (·.name == "signed")) && !(choices.any (·.name == "unsigned")) then
              signedOnly := signedOnly+1
            for row in choices do
              rows := rows+1
              let y := row.work
              if row.name == "signed" then signed := signed+1
              if row.name == "truncated" && y.butterflies < control.butterflies then tft := tft+1
              -- Nominal archived controls only. Active support was not
              -- measured by NCU. Offer no absolute transfer to View 30.
              let measured := match (nr,n) with
                | (false,10000) => some 91592000
                | (true,10000) => some 127924128
                | (true,10241) => some 128646784
                | (true,16384) => some 191969472
                | _ => none
              let prices := if gap == 0 then measured.map fun ns =>
                budgets [Cooperative.syncLow,Cooperative.syncHigh] (ns*1000000) control y else none
              if verbose || (gap == 0 && extra == 0 && n == 10000) then
                IO.println s!"nr={nr} {row.name} n={n}+{extra} gap={gap} ratiosBP={ratios control y} sync={y.sync} bytes={y.scratchBytes} units={y.units} roomNsAndCapFs={repr prices}"
    IO.println s!"nr={nr} rows={rows} signedShortRows={signed} onlySigned={signedOnly} truncatedFewer={tft} unsupportedExpansions={invalid}"

-- Reprice a fixed 1,000-update prefix from the paired control/sync
-- quantiles emitted by StudyPortfolio. Keep geometry and job separate.
-- Full-kernel timings are in integer ms. Skip the first run, and retain
-- the range so that a median cannot hide a slow run. The NR runner does
-- not print its width, so the active limb count comes from the input tag.
def calibrated (profile : String) (runs : List String) : IO Unit := do
  let lines ← IO.FS.lines profile
  let [header] := lines.toList.filter (·.startsWith "probe grid=")
    | throw (IO.userError "expected one probe grid")
  let some dim := (header.splitOn " ")[1]? | throw (IO.userError "grid")
  let [blocks,threads] := (dim.drop 5).toString.splitOn "x" | throw (IO.userError "dimensions")
  let [row] := lines.toList.filter (·.startsWith "sync fs/unit (4,8,12)=")
    | throw (IO.userError "expected control-subtracted sync")
  let some fields := (row.splitOn "=")[1]? | throw (IO.userError "probe")
  let some [lo,mid,hi] := (((fields.splitOn " ").headD "").splitOn ",").mapM String.toNat?
    | throw (IO.userError "price quantiles")
  if lo == 0 || mid < lo || hi < mid || runs.isEmpty then throw (IO.userError "probe range")
  IO.println s!"{dim} syncFs={[lo,mid,hi]} measured prefixes only"
  for run in runs do
    let [number,path] := run.splitOn "=" | throw (IO.userError "expected activeLimbs=log")
    let some n := number.toNat? | throw (IO.userError "active limbs")
    let some storage := capacity n | throw (IO.userError "unsupported precision")
    let text ← IO.FS.readFile path
    let nr := text.contains "Selected mode: 7 ("
    if !(text.contains s!"LaunchParams: Blocks: {blocks}, ThreadsPerBlock: {threads},") ||
        !text.contains "All tests passed!" then throw (IO.userError "run or geometry mismatch")
    let tagged := (text.splitOn "\n").any fun line =>
      line.trimAscii.toString.endsWith s!"storageLimbs={storage}, effectiveLimbs={n}"
    if !nr && (!text.contains "Selected mode: 4 (" || !tagged) then
      throw (IO.userError "render width")
    let key := if nr then "GPU reference inner loop timeMs: " else "GPU iter timeMs: "
    let finished := if nr then "completed 1000 of 1000" else "Output iteration: 1000"
    let mut times := #[]
    let mut complete := 0
    for line in text.splitOn "\n" do
      if line.trimAscii.toString.endsWith finished then complete := complete+1
      if !line.contains key then continue
      let [_,value] := line.splitOn key | throw (IO.userError "timer")
      let time := (value.trimAscii.toString.splitOn ",").headD ""
      let some ms := time.toNat? | throw (IO.userError s!"milliseconds {time}")
      times := times.push ms
    if times.size < 4 || complete != times.size then throw (IO.userError "incomplete prefix")
    let warm := (times.extract 1 times.size).qsort (· < ·)
    let cost := warm[warm.size/2]!*1000000000000
    -- Zero gap and a one-bit shift bracket the exact packing edge.
    -- These are alternative modeled supports of the same measured run.
    for gap in [0,1] do
      let some (q,b) := base nr storage n gap | throw (IO.userError "shape")
      if cost ≤ joins b*hi then throw (IO.userError "inconsistent collective budget")
      IO.println s!"nr={nr} active={n} gap={gap} B{q.width} stage={q.stage} warmMs={warm}"
      for offer in menu nr storage n gap q b do
        let y := offer.work
        let room := budgets [lo,mid,hi] cost b y
        IO.println s!"  {offer.name} sync={y.sync} ratiosBP={ratios b y} scratchBytes={y.scratchBytes} roomNsAndCapFs={repr room}"

end Schedules

def main (args : List String) : IO Unit := do
  match args with
  | "--measured"::profile::runs => Schedules.calibrated profile runs
  | _ => Schedules.run (args.contains "--all")
