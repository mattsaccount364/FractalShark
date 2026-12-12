module

import FractalSharkProofs.ReferenceOrbit.RenderTrace
import FractalSharkProofs.ReferenceOrbit.ImaginaReplay
import Lean.Data.Json

/-! Read an opt-in CPU render capture and run the checked finite trace model. -/

open Lean
open FractalSharkProofs.ReferenceOrbit.RenderTrace

namespace CpuRenderCheck

inductive Error where
  | invalid (message : String)
  | inconclusive (message : String)

abbrev Checked := Except Error

private def parsed {α : Type} (p : Except String α) : Checked α := p.mapError Error.invalid

private def field (obj : Json) (name : String) : Checked Json :=
  parsed ((obj.getObjVal? name).mapError fun message => s!"{name}: {message}")

private def natural (obj : Json) (name : String) : Checked Nat := do
  parsed (← field obj name).getNat?

private def flag (obj : Json) (name : String) : Checked Bool := do
  parsed (← field obj name).getBool?

private def array (obj : Json) (name : String) : Checked (Array Json) := do
  parsed (← field obj name).getArr?

private def item {α : Type} (values : Array α) (index : Nat) (name : String) : Checked α :=
  match values[index]? with
  | some value => .ok value
  | none => .error (.invalid s!"{name} index {index} is not readable")

private def require (valid : Bool) (message : String) : Checked Unit :=
  if valid then .ok () else .error (.invalid message)

/-- Capture stores little-endian 64-bit limbs and a signed binary exponent.
    Bound the shift before allocating the exact rational. This is an offline
    checker's resource limit, independently of the HDR exponent range. -/
private def number (obj : Json) : Checked Rat := do
  if obj == Json.null then
    throw (.inconclusive "nonfinite native value")
  let exponent ← parsed (← field obj "exponent").getInt?
  let negative ← flag obj "negative"
  let limbs ← (← array obj "limbs").mapM fun entry => parsed entry.getNat?
  let radix := 2 ^ (64 : Nat)
  require (limbs.all fun limb => limb < radix) "limb exceeds 64 bits"
  unless exponent.natAbs ≤ 1048576 do
    throw (.inconclusive "native exponent exceeds the checker range")
  let magnitude := limbs.foldr (fun limb value => limb + radix * value) 0
  let scale : Rat := 2 ^ exponent.natAbs
  let signed := if negative then -(magnitude : Rat) else magnitude
  return if exponent < 0 then signed / scale else signed * scale

private def point (obj : Json) : Checked Point := do
  return ⟨← number (← field obj "real"), ← number (← field obj "imag")⟩

private def same (a b : Point) : Bool := a.x == b.x && a.y == b.y

private def checkIndices (indices : Array Nat) (last sentinel : Nat) : Checked Unit := do
  require (indices.back? == some sentinel) "missing Imagina terminal sentinel"
  for i in [:indices.size - 1] do
    let current ← item indices i "Imagina record"
    let next ← item indices (i + 1) "Imagina successor"
    require (current ≤ last && current < next) "unordered or out-of-range Imagina record"

private def checkImport (obj : Json) (samples : Array Point) : Checked Unit := do
  let waypoints ← (← array obj "waypoints").mapM fun record => do
    pure (← natural record "index", ← flag record "rebase")
  let rebases ← (← array obj "rebases").mapM fun record => parsed record.getNat?
  let last := samples.size - 1
  checkIndices (waypoints.map Prod.fst) last FractalSharkProofs.ReferenceOrbit.ImaginaReplay.waypointSentinel
  checkIndices rebases last FractalSharkProofs.ReferenceOrbit.ImaginaReplay.rebaseSentinel
  require (waypoints.back?.any fun record => !record.2) "Imagina sentinel requests a rebase"
  require (rebases[0]?.all (· != 0)) "Imagina rebase includes the origin"
  let reads ← array obj "reads"
  require (reads.size = samples.size) "Imagina replay length disagrees with native samples"
  let mut perturbation := false
  let mut waypointCursor := 0
  let mut rebaseCursor := 0
  let mut uncorrected := 1
  let mut corrections := 0
  let mut nextReference := 0
  let mut optionalReset := false
  for i in [:reads.size] do
    let waypoint ← item waypoints waypointCursor "Imagina waypoint"
    let atWaypoint := waypoint.1 == i
    let switches := !perturbation && atWaypoint && waypoint.2
    if atWaypoint then
      corrections := corrections + (i - uncorrected)
      uncorrected := i + 1
      waypointCursor := waypointCursor + 1
    if switches then
      perturbation := true
    let read ← item reads i "Imagina replay"
    if perturbation then
      let reference ← parsed read.getNat?
      require (reference < i) "Imagina replay read an unmaterialized sample"
      require (reference == nextReference || (optionalReset && reference == 1))
        "Imagina replay jumped to an unexpected reference"
      if atWaypoint && !switches then
        nextReference := if waypoint.2 then 1 else reference + 1
        optionalReset := false
      else
        let scheduled ← item rebases rebaseCursor "Imagina rebase"
        let resets := scheduled == i
        if resets then
          rebaseCursor := rebaseCursor + 1
        nextReference := if resets then 1 else reference + 1
        optionalReset := !resets
    else
      require (read == Json.null) "Imagina replay entered perturbation before its first rebase waypoint"
  let denominators ← array obj "denominators"
  require (denominators.size = corrections) "Imagina correction count disagrees with the waypoint spans"
  for entry in denominators do
    unless (← number entry) > 0 do
      throw (.inconclusive "singular Imagina backward correction")
  let materialized ← (← array obj "finalSamples").mapM point
  require (materialized.size = samples.size) "render used a different reference length after Imagina import"
  for i in [:samples.size] do
    require (same (← item materialized i "corrected sample") (← item samples i "renderer sample"))
      "render used a different reference after Imagina import"

private def chebyshev (z : Point) : Rat := max |z.x| |z.y|

private structure Row where
  length : Nat
  fallback : Nat
  value : Point
  zCoeff : Point
  cCoeff : Point
  threshold : Rat
  offsetThreshold : Rat

private def readRow (obj : Json) : Checked Row := do
  return ⟨← natural obj "length", ← natural obj "fallback", ← point (← field obj "reference"),
    ← point (← field obj "zCoeff"), ← point (← field obj "cCoeff"), ← number (← field obj "threshold"),
    ← number (← field obj "offsetThreshold")⟩

private structure Stage where
  threshold : Rat
  rows : Array Row

private def readStage (obj : Json) : Checked Stage := do
  return ⟨← number (← field obj "threshold"), ← (← array obj "rows").mapM readRow⟩

private def tableCuts (samples : Array Point) (stages : Array Stage) : Checked (Array (Array Nat)) := do
  let last := samples.size - 1
  let mut finer := Array.range samples.size
  let mut result := #[]
  let mut threshold := none
  for stage in stages do
    if let some finerThreshold := threshold then
      require (stage.threshold ≤ finerThreshold) "coarse stage threshold exceeds finer threshold"
    threshold := some stage.threshold
    require (stage.rows.size ≥ 2) "a stage must include a row and its terminal entry"
    let mut cuts := #[]
    let mut raw := 0
    for slot in [:stage.rows.size] do
      let row ← item stage.rows slot "LA row"
      let expected ← item samples raw "LA reference"
      require (same row.value expected) "LA row reference disagrees with its raw boundary"
      cuts := cuts.push raw
      if slot + 1 = stage.rows.size then
        require (raw = last && row.length = 0) "LA terminal entry disagrees with the prefix end"
      else
        require (0 < row.length && raw + row.length ≤ last) "LA row length exceeds the prefix"
        let fallback ← item finer row.fallback "LA fallback"
        require (fallback = raw) "LA fallback changed the raw reference position"
        raw := raw + row.length
    finer := cuts
    result := result.push cuts
  return result

private structure Event where
  kind : Nat
  begin : Nat
  length : Nat
  reference : Nat
  stage : Nat
  slot : Nat
  value : Point
  magnitude : Option Rat
  escaped : Bool

private def readEvent (obj : Json) : Checked Event := do
  let hasMagnitude ← flag obj "hasMagnitude"
  let magnitude ← if hasMagnitude then some <$> (number (← field obj "magnitude")) else pure none
  return ⟨← natural obj "kind", ← natural obj "begin", ← natural obj "length",
    ← natural obj "reference", ← natural obj "stage", ← natural obj "slot",
    ← point (← field obj "value"), magnitude, ← flag obj "escaped"⟩

private def laCoefficients (samples : Array Point) (start length : Nat) : Checked (Point × Point) := do
  -- LA's first Prepare contributes the nonlinear term before the affine recurrence.
  let one : Point := ⟨1, 0⟩
  let mut a := one
  let mut b := one
  for k in [1:length] do
    let ref ← item samples (start + k) "coefficient sample"
    let factor := ref.twice
    a := factor.mul a
    b := (factor.mul b).add one
  return (a, b)

private def expand (samples : Array Point) (stages : Array Stage) (cuts : Array (Array Nat))
    (offset : Point) (limit : Nat) (events : Array Event) : Checked (List Observation × Rat) := do
  let mut observed := #[]
  let mut coeffError : Rat := 0
  let mut n := 0
  let mut previous := Point.zero
  let mut onlyAT := true
  let mut terminated := false
  for event in events do
    require (!terminated && event.begin == n && 0 < event.length && n + event.length ≤ limit)
      s!"discontinuous iteration count at {n}"
    let raw ← match event.kind with
      | 0 => do
        require (event.length = 1 && event.magnitude.isSome) "scalar step needs one measured update"
        pure event.reference
      | 1 => do
        let stage ← item stages event.stage "LA stage"
        let indices ← item cuts event.stage "LA partition"
        let row ← item stage.rows event.slot "LA row"
        require (row.length = event.length && chebyshev offset < stage.threshold &&
          chebyshev offset < row.offsetThreshold &&
          !event.escaped && event.magnitude.isNone) "LA step disagrees with its emitted row"
        item indices event.slot "LA raw boundary"
      | 2 => do
        require (onlyAT && !event.escaped && event.magnitude.isNone &&
          stages.any (fun stage => stage.rows[0]?.any (fun row => row.length == event.length)))
          "AT return disagrees with the emitted origin row"
        pure 0
      | 3 => do
        require (0 < event.reference && (event.reference - 1) % 4 = 0 &&
          n + event.length < limit && event.magnitude.isSome) "misaligned BLA jump"
        if event.escaped then
          throw (.inconclusive s!"BLA endpoint bailout at {n + event.length}")
        pure event.reference
      | _ => throw (.invalid "unknown CPU trace event")
    if event.kind != 2 then
      onlyAT := false
    require (raw + event.length < samples.size) s!"missing reference successor at {n}"
    let base ← item samples raw "incoming reference"
    let mut delta := previous.sub base
    for k in [:event.length - 1] do
      let ref ← item samples (raw + k) "skipped reference"
      let factor := if k = 0 && event.kind != 3 then ref.twice.add delta else ref.twice
      delta := (factor.mul delta).add offset
      let candidate := (← item samples (raw + k + 1) "skipped successor").add delta
      observed := observed.push ⟨candidate, none, false⟩
    if event.kind = 1 then
      -- Recompute the ideal row over its actual samples. The measured
      -- endpoint residual below charges coefficient and evaluation drift.
      let actual ← item (← item stages event.stage "LA stage").rows event.slot "LA row"
      let (a, b) ← laCoefficients samples raw event.length
      coeffError := max coeffError (max ((actual.zCoeff.sub a).magnitude) ((actual.cCoeff.sub b).magnitude))
    observed := observed.push ⟨event.value, event.magnitude, event.escaped⟩
    previous := event.value
    terminated := event.escaped
    n := n + event.length
  return (observed.toList, coeffError)

private def run (obj : Json) : Checked Json := do
  require ((← natural obj "version") = 2) "unknown CPU trace version"
  let columns ← natural obj "columns"
  let rows ← natural obj "rows"
  let limit ← natural obj "limit"
  let lo ← point (← field obj "min")
  let hi ← point (← field obj "max")
  let anchor ← point (← field obj "anchor")
  let samples ← (← array obj "reference").mapM point
  let stages ← (← array obj "stages").mapM readStage
  let pixels ← array obj "pixels"
  require (0 < columns && 0 < rows && lo.x < hi.x && lo.y < hi.y && pixels.size = columns * rows)
    "invalid calculation viewport"
  require (same (← item samples 0 "reference origin") Point.zero) "reference has no zero origin"
  if let .ok imported := obj.getObjVal? "imagina" then
    checkImport imported samples
  let mut maxReferenceResidual := (0 : Rat)
  for i in [:samples.size - 1] do
    let previous ← item samples i "stored reference"
    let next ← item samples (i + 1) "stored reference successor"
    maxReferenceResidual := max maxReferenceResidual (next.sub (previous.square.add anchor)).magnitude
  let cuts ← tableCuts samples stages
  let mut maxError := (0 : Rat)
  let mut maxCoeffError := (0 : Rat)
  for y in [:rows] do
    for x in [:columns] do
      let pixel ← item pixels (y * columns + x) "pixel"
      unless ← flag pixel "complete" do
        throw (.inconclusive s!"pixel ({x},{y}) did not complete")
      let target : Point := ⟨lo.x + x * ((hi.x - lo.x) / columns), hi.y - y * ((hi.y - lo.y) / rows)⟩
      let offset ← point (← field pixel "offset")
      let events ← (← array pixel "events").mapM readEvent
      let (trace, coeffError) ← expand samples stages cuts offset limit events
      maxCoeffError := max maxCoeffError coeffError
      match check target limit trace with
      | .error (.invalid n) => throw (.invalid s!"pixel ({x},{y}), iteration {n}: inconsistent trace")
      | .error (.inconclusive n) => throw (.inconclusive s!"pixel ({x},{y}), iteration {n}: bailout margin")
      | .ok result =>
        let count ← natural pixel "count"
        let escaped ← flag pixel "escaped"
        require (result.count = count && result.escaped = escaped) s!"pixel ({x},{y}): native count mismatch"
        maxError := max maxError result.stateError
  return Json.mkObj [("status", toJson "certified"), ("samples", toJson pixels.size),
    ("maxStateError", toJson (toString maxError)), ("maxLaCoefficientError", toJson (toString maxCoeffError)),
    ("maxReferenceResidual", toJson (toString maxReferenceResidual))]

private def report (result : Checked Json) : IO UInt32 := do
  let (message, code) : Json × UInt32 := match result with
    | .ok response => (response, 0)
    | .error (.invalid detail) => (Json.mkObj [("status", toJson "invalid"), ("detail", toJson detail)], 1)
    | .error (.inconclusive detail) =>
      (Json.mkObj [("status", toJson "inconclusive"), ("detail", toJson detail)], 2)
  IO.println message.pretty
  return code

def runFile (args : List String) : IO UInt32 := do
  match args with
  | [file] =>
    let source ← if file == "-" then (← IO.getStdin).readToEnd else IO.FS.readFile file
    report ((parsed (Json.parse source)).bind run)
  | _ =>
    IO.eprintln "Usage: lake exe cpu-render-check <trace.json> (or - for stdin)"
    return 1

end CpuRenderCheck

public def main (args : List String) : IO UInt32 := CpuRenderCheck.runFile args
