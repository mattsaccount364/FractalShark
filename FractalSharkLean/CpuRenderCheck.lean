module

import FractalSharkProofs.ReferenceOrbit.RenderTrace
import FractalSharkProofs.ReferenceOrbit.ImaginaReplay
import FractalSharkProofs.ReferenceOrbit.LAv2ErrorTransfer
import Lean.Data.Json

/-! Read an opt-in CPU render capture and run the checked finite trace model. -/

open Lean
open FractalSharkProofs.ReferenceOrbit.RenderTrace

namespace CpuRenderCheck

open FractalSharkProofs.ReferenceOrbit
open PrecisionEstimate (Box Interval)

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
  carried : Option Point
  magnitude : Option Rat
  escaped : Bool

private def readEvent (obj : Json) : Checked Event := do
  let hasMagnitude ← flag obj "hasMagnitude"
  let carried ← match obj.getObjVal? "reset" with
    | .error _ => pure none
    | .ok _ => do
      let reset ← flag obj "reset"
      let delta ← point (← field obj "carried")
      let source ← point (← field obj (if reset then "value" else "output"))
      require (same delta source) "inconsistent carried displacement"
      pure (if reset then none else some delta)
  let magnitude ← if hasMagnitude then some <$> (number (← field obj "magnitude")) else pure none
  return ⟨← natural obj "kind", ← natural obj "begin", ← natural obj "length",
    ← natural obj "reference", ← natural obj "stage", ← natural obj "slot",
    ← point (← field obj "value"), carried, magnitude, ← flag obj "escaped"⟩

private def unitPoint : Point := ⟨1, 0⟩

private def advanceLaCoefficients (a b factor : Point) : Point × Point :=
  (factor.mul a, (factor.mul b).add unitPoint)

private def laCoefficients (samples : Array Point) (start length : Nat) : Checked (Point × Point) := do
  -- LA's first Prepare contributes the nonlinear term before the affine recurrence.
  let mut a := unitPoint
  let mut b := unitPoint
  for k in [1:length] do
    let ref ← item samples (start + k) "coefficient sample"
    let (nextA, nextB) := advanceLaCoefficients a b ref.twice
    a := nextA
    b := nextB
  return (a, b)

private def maxInterval (a b : Interval) : Interval := ⟨max a.lo b.lo, max a.hi b.hi⟩

private def absLower (a : Interval) : Rat := max 0 (max a.lo (-a.hi))

private def omissionEnvelope (tail : Array Point) (preparedCap offsetCap : Rat) (bits : Nat) : Interval := Id.run do
  let mut a := unitPoint
  let mut b := unitPoint
  let mut current := Interval.point 0
  let mut peak := current
  for ref in tail do
    let d := a.magnitude * preparedCap + b.magnitude * offsetCap
    -- The envelope step is increasing in the nonnegative previous allowance.
    current := (⟨LAv2Omission.envelopeStep ref.magnitude d current.lo,
      LAv2Omission.envelopeStep ref.magnitude d current.hi⟩ : Interval).rounded bits
    peak := maxInterval peak current
    let (nextA, nextB) := advanceLaCoefficients a b ref.twice
    a := nextA
    b := nextB
  return peak

/-- Evaluate `(factor + e) * e + omitted` on an outward-rounded complex box. -/
private def nextOmission (error : Box) (factor omitted : Point) (bits : Nat) : Box :=
  let x := error.x.add (.point factor.x)
  let y := error.y.add (.point factor.y)
  ⟨(((x.mul error.x).sub (y.mul error.y)).add (.point omitted.x)).rounded bits,
    (((x.mul error.y).add (y.mul error.x)).add (.point omitted.y)).rounded bits⟩

private def sampleOmission (tail : Array Point) (prepared offset : Point) (bits : Nat) : Interval := Id.run do
  -- Any complex prepared value has a preimage under Prepare. Both paths start
  -- at prepared + offset after that first, shared nonlinear update.
  let mut ideal := prepared.add offset
  let mut error := Box.zero
  let mut peak := Interval.point 0
  for ref in tail do
    error := nextOmission error (ref.add ideal).twice ideal.square bits
    peak := maxInterval peak ⟨absLower error.x + absLower error.y, error.magnitude⟩
    ideal := (ref.twice.mul ideal).add offset
  return peak

private def sampledPeak (tail : Array Point) (preparedGate offsetGate : Rat) (bits : Nat) : Interval := Id.run do
  let directions : Array Point := #[Point.zero, unitPoint, ⟨-1, 0⟩, ⟨1, 1⟩, ⟨1, -1⟩]
  let mut peak := Interval.point 0
  -- Sample both the interior and the neighborhood of each strict gate.
  for fraction in #[1 / 2, 15 / 16] do
    for p in directions do
      for c in directions do
        let prepared : Point := ⟨fraction * preparedGate * p.x, fraction * preparedGate * p.y⟩
        let offset : Point := ⟨fraction * offsetGate * c.x, fraction * offsetGate * c.y⟩
        peak := maxInterval peak (sampleOmission tail prepared offset bits)
  return peak

private def rationalJson (value : Rat) : Json := toJson (toString value)

private def intervalJson (i : Interval) : Json :=
  Json.mkObj [("lower", rationalJson i.lo), ("upper", rationalJson i.hi)]

private def ratioJson (bound : Rat) (observed : Interval) : Json :=
  if 0 < observed.lo then intervalJson ⟨bound / observed.hi, bound / observed.lo⟩ else Json.null

/-- Opt-in measurement of the ideal row's omission over emitted samples and
    gates. The replay recomputes the ideal coefficients from the raw span. -/
private def runOmission (obj : Json) (level slot budgetBits : Nat) : Checked Json := do
  require ((← natural obj "version") = 2) "unknown CPU trace version"
  let samples ← (← array obj "reference").mapM point
  let stages ← (← array obj "stages").mapM readStage
  let cuts ← tableCuts samples stages
  let stage ← item stages level "LA stage"
  let row ← item stage.rows slot "LA row"
  let start ← item (← item cuts level "LA partition") slot "LA row boundary"
  require (0 < row.length) "the LA terminal entry has no updates"
  let offsetGate := min stage.threshold row.offsetThreshold
  unless 0 < row.threshold && 0 < offsetGate do
    throw (.inconclusive "the row has an empty acceptance gate")
  let tail := samples.extract (start + 1) (start + row.length)
  let budget : Rat := 1 / 2 ^ budgetBits
  -- Increase precision for small displacements or when the certificate straddles a shift boundary.
  let maxBits := 4096
  for bits in #[1024, 2048, maxBits] do
    let peak := omissionEnvelope tail (2 * row.threshold) (2 * offsetGate) bits
    let shift := LAv2Omission.dyadicShift peak.hi budget
    let minimal := shift == LAv2Omission.dyadicShift peak.lo budget
    let scale : Rat := 1 / 2 ^ shift
    let scaledBound := scale ^ 2 * peak.hi
    let original := sampledPeak tail row.threshold offsetGate bits
    let tightened := if shift = 0 then original else
      sampledPeak tail (scale * row.threshold) (scale * offsetGate) bits
    -- Resolve the sampled peak to about one part in a thousand for the ratio report.
    let resolved (i : Interval) : Bool := i.hi - i.lo ≤ i.lo / 1024
    if minimal && resolved original && resolved tightened || bits = maxBits then
      unless original.hi ≤ peak.hi && tightened.hi ≤ scaledBound && scaledBound ≤ budget do
        if bits < maxBits then continue
        throw (.inconclusive "the sampled error enclosure does not resolve the certificate comparison")
      return Json.mkObj [("status", toJson "local-omission"), ("stage", toJson level),
        ("slot", toJson slot), ("start", toJson start), ("length", toJson row.length),
        ("budget", rationalJson budget), ("enclosureBits", toJson bits),
        ("unscaledCertificate", intervalJson peak), ("shift", toJson shift),
        ("shiftMinimalForUnroundedCertificate", toJson minimal), ("multiplier", rationalJson scale),
        ("scaledCertificateUpper", rationalJson scaledBound), ("sampledPeak", intervalJson original),
        ("scaledSampledPeak", intervalJson tightened), ("certificateToSampleRatio", ratioJson peak.hi original),
        ("scaledCertificateToSampleRatio", ratioJson scaledBound tightened)]
  throw (.inconclusive "the sampled error enclosure did not converge")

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
    -- Between jumps the renderer carries a displacement unless it resets.
    -- A rounded reconstruction can erase that displacement on expanding spans.
    let committed ← match event.kind, event.carried with
      | 1, some output => do
        let endpoint ← item samples (raw + event.length) "LA endpoint"
        pure (endpoint.add output)
      | _, _ => pure event.value
    observed := observed.push ⟨committed, event.magnitude, event.escaped⟩
    previous := committed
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

open LAv2ErrorTransfer (Quad)
open PrecisionEstimate (up)

/-- Round after each update to avoid exponential denominator growth. -/
private def roundedQuad (p : Quad Rat) (bits : Nat) : Quad Rat :=
  ⟨up bits p.c, up bits p.a, up bits p.b⟩

private def sqrtUpper (v : Rat) (bits : Nat) : Rat :=
  let unit := 2 ^ bits
  let scaled := ⌈v * (unit : Rat) ^ 2⌉₊
  let root := Nat.sqrt scaled
  ((if root * root = scaled then root else root + 1 : Nat) : Rat) / unit

private structure Profile where
  full : Rat := 0
  compact : Rat := 0
  fullPeak : Rat := 0
  compactPeak : Rat := 0
  gain : Rat := 0
  failed : Option Nat := none
  exhausted : Bool := false
  sweepRatio : Option Rat := none
  localPeak : Rat := 0
  evaluatedRows : Nat := 0

/-- Compare the scalar recurrence and compressed map with the same local charges.
    Each sweep point starts afresh at this row's entry. -/
private def advanceProfile (prev : Profile) (steps : Array (Quad Rat)) (budget : Rat)
    (bits index : Nat) : Checked Profile := do
  -- After exhaustion, continue the independent domain sweep only.
  let propagate := prev.compact ≤ budget
  let inputs := #[0, budget / 16, budget / 4, budget / 2, 3 * budget / 4, budget]
  let mut sweep := inputs
  let mut full := prev.full
  let mut fullPeak := prev.fullPeak
  let mut endpoint : Quad Rat := .identity
  let mut peak := endpoint
  for step in steps do
    if propagate then
      full := up bits (step.eval full)
      fullPeak := max fullPeak full
    endpoint := roundedQuad (endpoint.thenApply step budget) bits
    peak := peak.join endpoint
    for i in [:sweep.size] do
      sweep := sweep.modify i (fun x => up bits (step.eval x))
    -- Stop a divergent trial before allocating an exponentially large numerator.
    if endpoint.eval budget > 2 ^ 4096 then
      throw (.inconclusive "transfer exceeds the checker range")
  let mut ratio := prev.sweepRatio
  for i in [:inputs.size] do
    let baseline ← item sweep i "sweep output"
    let estimate := endpoint.eval (← item inputs i "sweep input")
    if baseline > 0 then ratio := some (max (ratio.getD 0) (estimate / baseline))
  let profile := { prev with
    gain := max prev.gain endpoint.a
    sweepRatio := ratio
    localPeak := max prev.localPeak peak.c }
  unless propagate do return {profile with exhausted := true}
  let compact := up bits (endpoint.eval prev.compact)
  let compactPeak := max prev.compactPeak (up bits (peak.eval prev.compact))
  let failed := if prev.failed.isNone && compactPeak > budget then some index else prev.failed
  return {profile with full, compact, fullPeak, compactPeak, failed, evaluatedRows := index + 1}

private def profileJson (p : Profile) (observed : Interval) : Json :=
  Json.mkObj [("status", toJson (if p.exhausted then "inconclusive" else
      if p.failed.isSome then "over-budget" else "within-budget")),
    ("endpoint", rationalJson p.compact), ("replayEndpoint", rationalJson p.full),
    ("peak", rationalJson p.compactPeak), ("replayPeak", rationalJson p.fullPeak),
    ("peakToReplay", ratioJson p.compactPeak (.point p.fullPeak)),
    ("peakToObserved", if p.exhausted then Json.null else ratioJson p.compactPeak observed),
    ("maxLinearGain", rationalJson p.gain), ("maxSweepRatio", p.sweepRatio.map rationalJson |>.getD Json.null),
    ("maxLocalPeak", rationalJson p.localPeak), ("evaluatedRows", toJson p.evaluatedRows),
    ("firstUncertifiedRow", toJson p.failed), ("domainExhausted", toJson p.exhausted)]

private def distance (box : Box) (value : Point) : Interval :=
  let x := box.x.sub (.point value.x)
  let y := box.y.sub (.point value.y)
  ⟨absLower x + absLower y, x.magnitude + y.magnitude⟩

/-- Replay just the consecutive LA prefix. The carried delta can differ from
    reconstructed minus reference even for exactly representable samples. -/
private def transferPixel (samples : Array Point) (stages : Array Stage) (cuts : Array (Array Nat))
    (extra : Array Json) (anchor target offset : Point) (budget : Rat) (bits pixel : Nat) :
    Checked Json := do
  let mut direct := Box.zero
  let mut observed := Interval.point 0
  let mut endpointError := observed
  let mut incoming := Point.zero
  let mut cursor := 0
  let mut iteration := 0
  let mut rows := 0
  let mut resets := 0
  let mut gate : Profile := {}
  let mut actual : Profile := {}
  let param := ((anchor.add offset).sub target).magnitude
  for record in extra do
    let e ← readEvent record
    if e.kind != 1 then break
    let stage ← item stages e.stage "LA stage"
    let row ← item stage.rows e.slot "LA row"
    let start ← item (← item cuts e.stage "LA partition") e.slot "LA boundary"
    require (start = cursor && e.begin = iteration && row.length = e.length && e.length > 0)
      "discontinuous LA row"
    unless (record.getObjVal? "incoming").isOk do
      throw (.inconclusive "regenerate this capture with LA displacement observations")
    let prepared ← point (← field record "prepared")
    let output ← point (← field record "output")
    let carried ← point (← field record "carried")
    require (!e.escaped && e.magnitude.isNone) "unexpected bailout on LA event"
    let reset ← flag record "reset"
    let limit := min stage.threshold row.offsetThreshold
    require (same incoming (← point (← field record "incoming")) &&
      chebyshev prepared < row.threshold && chebyshev offset < limit) "LA input or gate mismatch"
    require (reset == (decide (chebyshev e.value < chebyshev output) || e.slot + 2 == stage.rows.size)
      && same carried (if reset then e.value else output)) "LA rebase mismatch"
    let first := row.value
    let prep := incoming.mul (first.twice.add incoming)
    let prepError := (prepared.sub prep).magnitude
    let p := 2 * row.threshold + prepError
    let c := 2 * limit
    let mut wide := #[]
    let mut narrow := #[]
    let mut a := unitPoint
    let mut b := unitPoint
    let mut delta := incoming
    for k in [:e.length] do
      let z ← item samples (start + k) "reference"
      let next ← item samples (start + k + 1) "successor"
      let residual := (next.sub (z.square.add anchor)).magnitude + param
      let cap := if k = 0 then 0 else a.magnitude * p + b.magnitude * c
      let m := if k = 0 then sqrtUpper (2 * (z.magnitude ^ 2 + p)) bits else z.magnitude + cap
      wide := wide.push (⟨residual + cap ^ 2, 2 * m, 1⟩ : Quad Rat)
      let localCap := if k = 0 then 0 else a.magnitude * prep.magnitude + b.magnitude * offset.magnitude
      narrow := narrow.push (⟨residual + localCap ^ 2, 2 * (z.add delta).magnitude, 1⟩ : Quad Rat)
      if k > 0 then
        let (nextA, nextB) := advanceLaCoefficients a b z.twice
        a := nextA
        b := nextB
      delta := if k = 0 then prep.add offset else (z.twice.mul delta).add offset
      direct := direct.next target bits
      observed := maxInterval observed (distance direct (next.add delta))
    let zError := (row.zCoeff.sub a).magnitude
    let cError := (row.cCoeff.sub b).magnitude
    let evaluated := (prepared.mul row.zCoeff).add (offset.mul row.cCoeff)
    let base ← item samples (start + e.length) "LA endpoint"
    let reconstruction := if reset then (e.value.sub (base.add output)).magnitude else 0
    let fixed := (output.sub evaluated).magnitude + row.zCoeff.magnitude * prepError + reconstruction
    let charge (pc cc : Rat) : Quad Rat := ⟨fixed + pc * zError + cc * cError, 1, 0⟩
    gate ← advanceProfile gate (wide.push (charge p c)) budget bits rows
    actual ← advanceProfile actual (narrow.push (charge prep.magnitude offset.magnitude)) budget bits rows
    endpointError := distance direct (if reset then e.value else base.add output)
    observed := maxInterval observed endpointError
    if !actual.exhausted && observed.lo > actual.compactPeak then
      throw (.invalid "observed error exceeds transfer")
    incoming := carried
    cursor := if reset then 0 else start + e.length
    iteration := iteration + e.length
    rows := rows + 1
    if reset then resets := resets + 1
  return Json.mkObj [("pixel", toJson pixel), ("rows", toJson rows), ("resets", toJson resets),
    ("updates", toJson iteration), ("observedPeak", intervalJson observed),
    ("observedEndpoint", intervalJson endpointError), ("gate", profileJson gate observed),
    ("observedInputs", profileJson actual observed)]

private def runTransfer (obj : Json) (budgetBits : Nat) : Checked Json := do
  require ((← natural obj "version") = 2) "unknown CPU trace version"
  let samples ← (← array obj "reference").mapM point
  let stages ← (← array obj "stages").mapM readStage
  let cuts ← tableCuts samples stages
  let anchor ← point (← field obj "anchor")
  let lo ← point (← field obj "min")
  let hi ← point (← field obj "max")
  let columns ← natural obj "columns"
  let rows ← natural obj "rows"
  let pixels ← array obj "pixels"
  require (columns > 0 && rows > 0 && pixels.size = columns * rows &&
    same (← item samples 0 "origin") Point.zero) "invalid render dimensions or origin"
  let budget : Rat := 1 / 2 ^ budgetBits
  -- Guard bits cover the expanding fixtures and cancellation at period returns.
  let bits := budgetBits + 384
  let mut results := #[]
  for i in [:pixels.size] do
    let pixel ← item pixels i "pixel"
    unless ← flag pixel "complete" do throw (.inconclusive "incomplete pixel")
    let events ← array pixel "events"
    if let some first := events[0]? then
      if (← natural first "kind") = 1 then
        let target : Point := ⟨lo.x + (i % columns : Nat) * ((hi.x - lo.x) / columns),
          hi.y - (i / columns : Nat) * ((hi.y - lo.y) / rows)⟩
        let offset ← point (← field pixel "offset")
        results := results.push (← transferPixel samples stages cuts events anchor target offset budget bits i)
  if results.isEmpty then throw (.inconclusive "no LA prefix from the origin")
  return Json.mkObj [("status", toJson "la-transfer"), ("budgetBits", toJson budgetBits),
    ("excludedPixels", toJson (pixels.size - results.size)), ("pixels", Json.arr results)]

private def report (result : Checked Json) : IO UInt32 := do
  let (message, code) : Json × UInt32 := match result with
    | .ok response => (response, 0)
    | .error (.invalid detail) => (Json.mkObj [("status", toJson "invalid"), ("detail", toJson detail)], 1)
    | .error (.inconclusive detail) =>
      (Json.mkObj [("status", toJson "inconclusive"), ("detail", toJson detail)], 2)
  IO.println message.pretty
  return code

def runFile (args : List String) : IO UInt32 := do
  let readInput (file : String) : IO (Checked Json) := do
    let source ← if file == "-" then (← IO.getStdin).readToEnd else IO.FS.readFile file
    return parsed (Json.parse source)
  match args with
  | [file] => report ((← readInput file).bind run)
  | ["--la-transfer", exponent, file] =>
    match exponent.toNat? with
    | some bits =>
      if bits ≤ 4096 then report ((← readInput file).bind (fun obj => runTransfer obj bits))
      else report (.error (.inconclusive "transfer precision exceeds the checker range"))
    | none => report (.error (.invalid "budget bits must be a natural number"))
  | ["--la-omission", stage, slot, budgetBits, file] =>
    match stage.toNat?, slot.toNat?, budgetBits.toNat? with
    | some stage, some slot, some budgetBits =>
      if budgetBits ≤ 1048576 then
        report ((← readInput file).bind (fun obj => runOmission obj stage slot budgetBits))
      else report (.error (.inconclusive "budget exponent exceeds the checker range"))
    | _, _, _ => report (.error (.invalid "stage, row slot, and budget bits must be natural numbers"))
  | _ =>
    IO.eprintln "Usage: lake exe cpu-render-check <trace.json> (or - for stdin)"
    IO.eprintln "       lake exe cpu-render-check --la-transfer <budget-bits> <trace.json>"
    IO.eprintln "       lake exe cpu-render-check --la-omission <stage> <slot> <budget-bits> <trace.json>"
    return 1

end CpuRenderCheck

public def main (args : List String) : IO UInt32 := CpuRenderCheck.runFile args
