module

import FractalSharkProofs.DirectPrecision.Cli
import FractalSharkProofs.PerturbSweep

open FractalSharkProofs.DirectPrecision FractalSharkProofs.DirectPrecision.Cli
open FractalSharkProofs.ReferenceOrbit.PrecisionEstimate FractalSharkProofs.PerturbPrecision

namespace ViewportResolutionPerturb

private def usage := "lake exe viewport-resolution-perturb --center-x X --center-y Y --zoom Z " ++
  "--max-iterations N [options]\n" ++
  "  --exponent-bits E --mantissa-bits P       Reference widths (defaults 16, 300)\n" ++
  "  --pixel-exponent-bits E --pixel-mantissa-bits P   Shared storage and pixel widths (11, 53)\n" ++
  "  --sweep-pixels   Defaults to E=8,11,16 and P=12,16,20,24,32,40,48,53,64\n" ++
  "  All widths accept lists and inclusive ranges, e.g. 8,11,16 or 16..40/2.\n" ++
  "  Exponents: 3..16; mantissas: 3..16384 including the leading bit.\n" ++
  "  --width W --height H --tolerance-pixels T  Defaults 640, 480, 1/4\n" ++
  "  --periodicity on|off --rebase on|off       Defaults on, on\n" ++
  "  --max-tiles N --certificate-steps N        Defaults 16 tiles, 1024 steps per trace\n" ++
  "  --calibrate-orbit   Also compare the center pixel and four corners\n" ++
  "  --csv PATH          Write one row per combination (default stdout)\n"

private structure Options where
  x : Option Rat := none
  y : Option Rat := none
  zoom : Option Rat := none
  cap : Option Nat := none
  width : Nat := 640
  height : Nat := 480
  refE : List Nat := [16]
  refP : List Nat := [300]
  pixelE : Option (List Nat) := none
  pixelP : Option (List Nat) := none
  sweep : Bool := false
  sample : Bool := false
  periodicity : Bool := true
  rebase : Bool := true
  tiles : Nat := 16
  steps : Nat := 1024
  tolerance : Rat := 1/4
  csv : String := "-"

private def switchValue (key : String) : String → Except String Bool
  | "on" => .ok true
  | "off" => .ok false
  | _ => .error s!"{key} expects on or off"

private def parse : List String → Options → List String → Except String Options
  | [], o, _ => pure o
  | key :: rest, o, seen => do
    if key ∈ seen then throw s!"duplicate option {key}"
    if key = "--sweep-pixels" then return ← parse rest {o with sweep := true} (key::seen)
    if key = "--calibrate-orbit" then return ← parse rest {o with sample := true} (key::seen)
    let v :: tail := rest | throw s!"expected a value after {key}"
    let o ← match key with
      | "--center-x" => pure {o with x := some (← rational key v)}
      | "--center-y" => pure {o with y := some (← rational key v)}
      | "--zoom" => do
        let z ← rational key v
        if z ≤ 0 then throw "--zoom must be positive"
        pure {o with zoom := some z}
      | "--width" => pure {o with width := ← positive key v}
      | "--height" => pure {o with height := ← positive key v}
      | "--max-iterations" => pure {o with cap := some (← positive key v)}
      | "--max-tiles" => pure {o with tiles := ← positive key v}
      | "--certificate-steps" => pure {o with steps := ← positive key v}
      | "--exponent-bits" => pure {o with refE := ← sweepBits key v 3 16}
      | "--mantissa-bits" => pure {o with refP := ← sweepBits key v 3 16384}
      | "--pixel-exponent-bits" => pure {o with pixelE := some (← sweepBits key v 3 16)}
      | "--pixel-mantissa-bits" => pure {o with pixelP := some (← sweepBits key v 3 16384)}
      | "--periodicity" => pure {o with periodicity := ← switchValue key v}
      | "--rebase" => pure {o with rebase := ← switchValue key v}
      | "--tolerance-pixels" => do
        let t ← rational key v
        if t < 0 then throw "--tolerance-pixels must be nonnegative"
        pure {o with tolerance := t}
      | "--csv" => pure {o with csv := v}
      | _ => throw s!"unknown option {key}"
    parse tail o (key::seen)

private structure Trial where
  weight : Nat
  offsets : Region
  direct : Observation

private def makeTrial (s offsetScreen : Screen) (tile : Tile) (bits cap steps : Nat) : Trial :=
  ⟨tile.weight, tile.region offsetScreen, checkTile (.exact bits) directProgram (tile.region s) cap steps⟩

private structure Stats where
  certified : Nat := 0
  different : Nat := 0
  maxError : Option Nat := none
  /-- Least number of accepted updates shared by both executions on any trial. -/
  commonPrefix : Nat
  reasons : List String := []

private def depth : Observation → Nat
  | .count n | .stopped _ n => n

private def assess (f : Format) (ref : Delivered) (o : Options) (cap : Nat) (trials : List Trial) :
    Stats := Id.run do
  let mut s : Stats := {commonPrefix := cap}
  for t in trials do
    let pixel := checkPerturb f ref o.rebase t.offsets cap o.steps
    s := {s with commonPrefix := min s.commonPrefix (min (depth t.direct) (depth pixel))}
    match t.direct, pixel with
    | .count a, .count b =>
      let err := max a b - min a b
      s := {s with maxError := some (max (s.maxError.getD 0) err)}
      if err ≤ 1 then s := {s with certified := s.certified + t.weight}
      else s := {s with different := s.different + t.weight}
    | direct, perturb =>
      for (stage, observation) in [("exact",direct),("perturb",perturb)] do
        if let .stopped why _ := observation then
          let name := stage ++ "_" ++ why
          if name ∉ s.reasons then s := {s with reasons := name :: s.reasons}
  return s

private def header := "center_x,center_y,zoom,width,height,max_iterations,reference_exponent_bits," ++
  "reference_mantissa_bits,pixel_exponent_bits,pixel_mantissa_bits,tolerance_pixels,periodicity,rebase," ++
  "max_tiles,certificate_steps,reference_updates,reference_stop,pixels,finite_pixels,distinct_offsets," ++
  "within_tolerance_pixels,count_certified_pixels,count_mismatch_pixels,count_unresolved_pixels," ++
  "common_prefix_min,unresolved_reasons,sample_count,sample_resolved,sample_max_error," ++
  "lowest_tested_mantissa,nondominated"

private def run (o : Options) (s : Screen) (cap : Nat) : IO Unit := do
  let out ← if o.csv = "-" then IO.getStdout
    else pure (IO.FS.Stream.ofHandle (← IO.FS.Handle.mk o.csv .write))
  out.putStrLn header
  let offsets := {s with center := ⟨0,0⟩}
  let xs := Resolution.columns offsets
  let ys := Resolution.rows offsets
  let es := o.pixelE.getD (if o.sweep then [8,11,16] else [11])
  let ps := o.pixelP.getD (if o.sweep then [12,16,20,24,32,40,48,53,64] else [53])
  let pixels := s.width*s.height
  -- The outward grid belongs to the independent direct comparator. Size it for
  -- the pixel pitch and the widest requested reference, once for the whole sweep.
  let bits := max (128 + (-Int.log 2 s.pitch).toNat) (max 512 (o.refP.foldl max 0))
  let trial := fun t => makeTrial s offsets t bits cap o.steps
  -- A budget covering every pixel must permit exhaustive singleton checks,
  -- including on odd-sized grids where equal bisection budgets waste leaves.
  let regions := if pixels ≤ o.tiles then
      ((List.range s.width) ×ˢ (List.range s.height)).map (fun (x,y) => (⟨x,y,1,1⟩ : Tile))
    else partition ⟨0,0,s.width,s.height⟩ o.tiles
  let tiles := regions.map trial
  let anchors := [(s.width/2,s.height/2),(0,0),(s.width-1,0),(0,s.height-1),(s.width-1,s.height-1)]
  let samples := if o.sample then anchors.eraseDups.map (fun (x,y) => trial ⟨x,y,1,1⟩) else []
  let formats := (es ×ˢ ps).map fun (e,p) =>
    let f : Format := ⟨e,p⟩
    (f, Resolution.measure (Resolution.entries f xs) (Resolution.entries f ys) (o.tolerance*s.pitch))
  for re in o.refE do
    for rp in o.refP do
      let ref := generate s ⟨re,rp⟩ cap o.steps o.periodicity
      -- Both axes are sorted. A fully certified row can improve the frontier
      -- only at the first passing mantissa of a new exponent.
      let mut lastPassingExponent : Option Nat := none
      let mut leastPassingMantissa : Option Nat := none
      for (f,space) in formats do
        let delivered := ref.deliver f
        let counts := assess f delivered o cap tiles
        let checked := assess f delivered o cap samples
        let ok := space.distinctInputs == pixels && space.withinTolerance == pixels && counts.certified == pixels
        let fields := [toString s.center.x,toString s.center.y,toString s.zoom,toString s.width,
          toString s.height,toString cap,toString re,toString rp,toString f.exponentBits,toString f.mantissaBits,
          toString o.tolerance,toString o.periodicity,toString o.rebase,toString o.tiles,toString o.steps,
          toString (ref.samples.size-1),ref.stop,toString pixels,toString space.finite,toString space.distinctInputs,
          toString space.withinTolerance,toString counts.certified,toString counts.different,
          toString (pixels-counts.certified-counts.different),toString counts.commonPrefix,
          String.intercalate "|" counts.reasons.reverse,toString samples.length,
          toString (checked.certified+checked.different),checked.maxError.elim "" toString]
        let lowest := ok && lastPassingExponent != some f.exponentBits
        let best := lowest && leastPassingMantissa.all (fun p => f.mantissaBits < p)
        if lowest then lastPassingExponent := some f.exponentBits
        if best then leastPassingMantissa := some f.mantissaBits
        out.putStrLn (String.intercalate "," (fields ++ [toString lowest,toString best]))
      out.flush

def main (args : List String) : IO UInt32 := do
  if args == ["--help"] then IO.print usage; return 0
  let input := do
    let o ← parse args {} []
    let x ← require o.x "--center-x is required"
    let y ← require o.y "--center-y is required"
    let zoom ← require o.zoom "--zoom is required"
    let cap ← require o.cap "--max-iterations is required"
    return (o, (⟨⟨x,y⟩,zoom,o.width,o.height⟩ : Screen), cap)
  match input with
  | .error e => IO.eprintln e; return 1
  | .ok (o,s,cap) => run o s cap; return 0

end ViewportResolutionPerturb

public def main (args : List String) : IO UInt32 := ViewportResolutionPerturb.main args
