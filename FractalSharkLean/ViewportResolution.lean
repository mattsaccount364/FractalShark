module

import FractalSharkProofs.DirectPrecision.Cli
import FractalSharkProofs.DirectPrecision.Resolution
import FractalSharkProofs.DirectPrecision.OrbitAmplification

/-! Screen-space resolution and optional orbit amplification for direct iteration. -/

open FractalSharkProofs.DirectPrecision
open FractalSharkProofs.DirectPrecision.Cli
open FractalSharkProofs.ReferenceOrbit.PrecisionEstimate

namespace ViewportResolution

private def usage := "Usage: lake exe viewport-resolution --center-x X --center-y Y --zoom Z [options]\n" ++
  "  --width N --height N        Pixel dimensions (default 640 by 480)\n" ++
  "  --exponent-bits LIST        Comma-separated widths from 3 to 16 (default 16)\n" ++
  "  --mantissa-bits LIST        Widths from 3 to 16384, including the leading bit\n" ++
  "                             Default: 53 and widths around each first fully distinct grid\n" ++
  "  --tolerance-pixels T        Maximum displacement on each axis (default 1/4 pixel)\n" ++
  "  --max-iterations N         Required with either orbit estimate mode\n" ++
  "  --orbit-amplification-bits G  Use an assumed cumulative amplification without an orbit\n" ++
  "  --calibrate-orbit          Calibrate with one orbit at the exact viewport center\n" ++
  "  --orbit-pixel X,Y|center   Calibrate at a zero-based pixel or the center pixel\n" ++
  "  --csv PATH                 Per-format summary (default - for stdout)\n" ++
  "  --groups-csv PATH          Optional coordinate or overflow for each column and row\n" ++
  "Coordinates, positive zoom, and nonnegative tolerance accept decimals, exponents, or fractions.\n"

private inductive Anchor where
  | viewportCenter
  | centerPixel
  | pixel (x y : Nat)

private structure Options where
  x : Option Rat := none
  y : Option Rat := none
  zoom : Option Rat := none
  width : Nat := 640
  height : Nat := 480
  exponents : List Nat := [16]
  mantissas : Option (List Nat) := none
  tolerance : Rat := 1/4
  csv : String := "-"
  groups : Option String := none
  cap : Option Nat := none
  anchor : Option Anchor := none
  growth : Option Nat := none

private def parsePixel (value : String) : Except String Anchor := do
  if value == "center" then return .centerPixel
  let error := "--orbit-pixel expects X,Y with zero-based indices, or center"
  match value.splitOn "," with
  | [x,y] => return .pixel (← require x.toNat? error) (← require y.toNat? error)
  | _ => throw error

private def parse : List String → Options → List String → Except String Options
  | [], o, _ => pure o
  | "--calibrate-orbit" :: rest, o, seen => do
    if o.anchor.isSome then throw "choose just one orbit selector"
    parse rest {o with anchor := some .viewportCenter} ("--calibrate-orbit" :: seen)
  | [key], _, _ => throw s!"expected a value after {key}"
  | key :: value :: rest, o, seen => do
    if key ∈ seen then throw s!"duplicate option {key}"
    let o ← match key with
      | "--center-x" => pure {o with x := some (← rational key value)}
      | "--center-y" => pure {o with y := some (← rational key value)}
      | "--zoom" => do
        let z ← rational key value
        unless z > 0 do throw "--zoom must be positive"
        pure {o with zoom := some z}
      | "--width" => pure {o with width := ← positive key value}
      | "--height" => pure {o with height := ← positive key value}
      | "--exponent-bits" => pure {o with exponents := ← bits key value 3 16}
      | "--mantissa-bits" => pure {o with mantissas := some (← bits key value 3 16384)}
      | "--tolerance-pixels" => do
        let t ← rational key value
        unless t ≥ 0 do throw "--tolerance-pixels must be nonnegative"
        pure {o with tolerance := t}
      | "--csv" => pure {o with csv := value}
      | "--groups-csv" => pure {o with groups := some value}
      | "--max-iterations" => pure {o with cap := some (← positive key value)}
      | "--orbit-amplification-bits" =>
        pure {o with growth := some (← require value.toNat? s!"{key} requires a natural number")}
      | "--orbit-pixel" => do
        if o.anchor.isSome then throw "choose just one orbit selector"
        pure {o with anchor := some (← parsePixel value)}
      | _ => throw s!"unknown option {key}"
    parse rest o (key :: seen)

private def optionsAndScreen (args : List String) : Except String (Options × Screen) := do
  let o ← parse args {} []
  if o.groups == some o.csv then throw "--csv and --groups-csv need separate destinations"
  let orbitMode := o.anchor.isSome || o.growth.isSome
  if orbitMode && o.cap.isNone then throw "--max-iterations is required for an orbit estimate"
  if o.cap.isSome && !orbitMode then
    throw "--max-iterations requires --orbit-amplification-bits or an orbit selector"
  if let some (.pixel i j) := o.anchor then
    unless i < o.width && j < o.height do throw "--orbit-pixel is outside the viewport"
  let x ← require o.x "--center-x is required"
  let y ← require o.y "--center-y is required"
  let z ← require o.zoom "--zoom is required"
  return (o, ⟨⟨x,y⟩, z, o.width, o.height⟩)

private def output (path : String) : IO IO.FS.Stream := do
  if path == "-" then IO.getStdout
  else return IO.FS.Stream.ofHandle (← IO.FS.Handle.mk path .write)

private def writeGroups (stream : IO.FS.Stream) (e p : Nat) (axis : String)
    (samples : List Resolution.Entry) : IO Unit := do
  for (a,i) in samples.zipIdx do
    stream.putStrLn s!"{e},{p},{axis},{i},{a.2.elim "overflow" toString}"

private structure Calibration where
  point : Option Parameter := none
  updates : Nat := 0
  status : String := "not_requested"
  growth : Option Nat := none

private def calibrate (s : Screen) (cap : Nat) (inside : Bool) (anchor : Option Anchor) :
    Calibration := Id.run do
  let some anchor := anchor | return {}
  let c := match anchor with
    | .viewportCenter => s.center
    | .centerPixel => s.pixel (s.width / 2) (s.height / 2)
    | .pixel i j => s.pixel i j
  if !inside then return {point := some c, status := "outside_parameter_disk"}
  let g : ReturnMap.Grid := ⟨max 512 s.grid.fractionBits⟩
  let trace := OrbitAmplification.trace g c cap
  let growth := OrbitAmplification.calibrate g trace
  let status := match trace.finish, growth with
    | .referenceUncertain, _ => "reference_uncertain"
    | _, none => "calibration_limit"
    | .escaped, some _ => "escaped"
    | .cap, some _ => "cap"
  return ⟨some c, trace.profile.magnitudes.size, status, growth⟩

private def cell {α : Type} [ToString α] (value : Option α) : String :=
  value.elim "" toString

private def estimateSuffix (o : Options) (s : Screen) (b : Region) (result : Calibration)
    (inside : Bool) (e : Nat) : String :=
  match o.cap with
  | none => ""
  | some cap =>
    let growth := o.growth.or result.growth
    let source := if o.growth.isSome then "assumed" else if result.growth.isSome then "one_orbit" else ""
    let eligible := inside && 5 ≤ e
    let spatial := if eligible then some (OrbitAmplification.quarterPixelWidth e b s.pitch) else none
    let orbital := if eligible then growth.map OrbitAmplification.width else none
    let combined := orbital.bind (fun p => spatial.map (max p))
    let status := if !inside then "outside_parameter_disk"
      else if e < 5 then "exponent_range_unsupported"
      else if growth.isNone then "uncalibrated" else "conditional"
    "," ++ String.intercalate "," ([toString cap, cell (result.point.map Parameter.x),
      cell (result.point.map Parameter.y), toString result.updates, result.status,
      cell result.growth, cell o.growth, source, status, cell spatial, cell orbital, cell combined])

private def run (o : Options) (s : Screen) : IO Unit := do
  let xs := Resolution.columns s
  let ys := Resolution.rows s
  let minima := o.exponents.map fun e => (e, Resolution.minimum e xs ys)
  -- Use the union across exponents so the default CSV is a rectangular plot grid.
  let widths := o.mantissas.getD <| ((53 :: minima.flatMap fun (_, m) =>
    m.elim [] fun p => [p-1,p,p+1]).filter (fun p => 3 ≤ p && p ≤ 16384)).eraseDups.mergeSort
  let summary ← output o.csv
  let groups ← o.groups.mapM output
  let b := (⟨0,0,s.width,s.height⟩ : Tile).region s
  let inside := OrbitAmplification.insideDisk b
  let sampled := o.cap.elim {} (fun cap => calibrate s cap inside o.anchor)
  let estimateHeader := if o.cap.isNone then "" else
    ",max_iterations,orbit_anchor_x,orbit_anchor_y,orbit_updates,orbit_calibration_status," ++
    "calibrated_amplification_bits,assumed_amplification_bits,amplification_source,orbit_estimate_status," ++
    "quarter_pixel_sufficient_mantissa_bits,orbit_sufficient_mantissa_bits,combined_sufficient_mantissa_bits"
  summary.putStrLn ("center_x,center_y,zoom,width,height,exponent_bits,mantissa_bits," ++
    "tolerance_pixels,pixels,finite_pixels,distinct_inputs,within_tolerance_pixels," ++
    "within_tolerance_fraction,minimum_distinct_mantissa_bits" ++ estimateHeader)
  if let some g := groups then g.putStrLn "exponent_bits,mantissa_bits,axis,index,rounded_coordinate"
  let pixels := s.width * s.height
  let allowance := o.tolerance * s.pitch
  for (e, m) in minima do
    let suffix := estimateSuffix o s b sampled inside e
    for p in widths do
      let a := Resolution.entries ⟨e,p⟩ xs
      let b := Resolution.entries ⟨e,p⟩ ys
      let result := Resolution.measure a b allowance
      let fraction := (result.withinTolerance : Rat) / pixels
      summary.putStrLn (s!"{s.center.x},{s.center.y},{s.zoom},{s.width},{s.height},{e},{p}," ++
        s!"{o.tolerance},{pixels},{result.finite},{result.distinctInputs},{result.withinTolerance}," ++
        s!"{fraction},{m.elim "none" toString}" ++ suffix)
      if let some g := groups then
        writeGroups g e p "x" a
        writeGroups g e p "y" b
  summary.flush
  if let some g := groups then g.flush

public def main (args : List String) : IO UInt32 := do
  if args == ["--help"] then
    IO.print usage
    return 0
  match optionsAndScreen args with
  | .error message => IO.eprintln message; return 1
  | .ok (o,s) => run o s; return 0

end ViewportResolution

public def main (args : List String) : IO UInt32 := ViewportResolution.main args
