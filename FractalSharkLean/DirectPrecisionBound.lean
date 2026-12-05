module

import FractalSharkProofs.DirectPrecision.ReferenceCoverage
import FractalSharkProofs.DirectPrecision.Cli

/-! CSV interface for the analytic direct-render precision sweep. -/

open FractalSharkProofs.DirectPrecision FractalSharkProofs.DirectPrecision.ReturnMap

open FractalSharkProofs.DirectPrecision.Cli

namespace DirectPrecisionBound

private def usage : String :=
  "Usage: lake exe direct-precision-bound --center-x X --center-y Y --zoom Z [options]\n" ++
  "Center and positive zoom accept exact decimal, scientific, or fraction syntax.\n" ++
  "  --width N --height N            Dimensions in pixels (default 640 by 480)\n" ++
  "  --max-iterations N              Escape-count cap (default 96)\n" ++
  "  --exponent-bits LIST            Comma-separated widths, 3 through 16 (default 3 through 11)\n" ++
  "  --mantissa-bits LIST            Comma-separated widths, 3 through 16384, including the leading bit\n" ++
  "                                  Default 3,4,5,6,7,8,10,12,16,24,32,53\n" ++
  "  --max-tiles N                   Rectangle budget (default 256)\n" ++
  "  --certificate-steps N           Shared certificate work budget (default 1048576, 0 disables)\n" ++
  "  --reference-max-steps N         Updates of one high-precision reference (default 262144, 0 uses fast checks)\n" ++
  "  --csv PATH                      Per-format bounds (default - for stdout)\n" ++
  "  --tile-csv PATH                 Optional per-format rectangle diagnostics\n"

structure Options where
  centerX : Option Rat := none
  centerY : Option Rat := none
  zoom : Option Rat := none
  width : Nat := 640
  height : Nat := 480
  cap : Nat := 96
  exponents : List Nat := [3, 4, 5, 6, 7, 8, 9, 10, 11]
  mantissas : List Nat := [3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 53]
  maxTiles : Nat := 256
  certificateSteps : Nat := 1048576
  referenceMaxSteps : Nat := 262144
  csv : String := "-"
  tileCsv : Option String := none

private def parse : List String → Options → List String → Except String Options
  | [], opts, _ => pure opts
  | option :: value :: rest, opts, seen => do
    if seen.contains option then throw s!"duplicate option {option}"
    let updated ← match option with
      | "--center-x" => pure {opts with centerX := some (← rational option value)}
      | "--center-y" => pure {opts with centerY := some (← rational option value)}
      | "--zoom" =>
        let z ← rational option value
        if 0 < z then pure {opts with zoom := some z} else throw "--zoom must be positive"
      | "--width" => pure {opts with width := ← positive option value}
      | "--height" => pure {opts with height := ← positive option value}
      | "--max-iterations" => pure {opts with cap := ← positive option value}
      | "--exponent-bits" => pure {opts with exponents := ← bits option value 3 16}
      | "--mantissa-bits" => pure {opts with mantissas := ← bits option value 3 16384}
      | "--max-tiles" => pure {opts with maxTiles := ← positive option value}
      | "--certificate-steps" =>
        pure {opts with certificateSteps := ← require value.toNat? "--certificate-steps requires a natural number"}
      | "--reference-max-steps" =>
        pure {opts with referenceMaxSteps := ← require value.toNat? "--reference-max-steps requires a natural number"}
      | "--csv" => pure {opts with csv := value}
      | "--tile-csv" => pure {opts with tileCsv := some value}
      | _ => throw s!"unknown option {option}"
    parse rest updated (option :: seen)
  | [option], _, _ => throw s!"expected a value after {option}"

private def screenOf (options : Options) : Except String Screen := do
  let x ← require options.centerX "--center-x is required"
  let y ← require options.centerY "--center-y is required"
  let zoom ← require options.zoom "--zoom is required"
  return ⟨⟨x, y⟩, zoom, options.width, options.height⟩

private structure ViewTile (shell : Region) (cap : Nat) where
  tile : Tile
  region : Region
  checked : Evidence region
  agreement : Option (Agreement shell region cap)
  margin : MarginResult
  exact : CountRange

private structure Row (shell : Region) (cap : Nat) where
  view : ViewTile shell cap
  rounded : CountRange
  loss : LossBounds

private def reasonName : Reason → String
  | .cusp => "cusp_cap"
  | .trap => "bounded"
  | .tip => "rounded_tip"
  | .immediate => "immediate_escape"
  | .exterior => "escape_deadline"
  | .mixed => "no_decisive_certificate"
  | .range => "overflow_not_excluded"
  | .periodicTrap => "return_disk_trap"
  | .safePrefix => "return_safe_prefix"
  | .checkedEscape => "checked_radial_escape"
  | .searchBudget => "certificate_budget_exhausted"
  | .referenceMargin => "reference_bailout_margin"

private def marginName : MarginEnd → String
  | .escape => "checked_escape"
  | .cap => "checked_cap"
  | .spatial => "bailout_margin_unresolved"
  | .referenceEnd => "reference_ended"
  | .work => "certificate_budget_exhausted"
  | .unused => "unused"

private def cell {α : Type} [ToString α] (value : Option α) : String :=
  (value.map toString).getD ""

private def tileLine {shell : Region} {cap : Nat} (f : Format) (row : Row shell cap) : String :=
  let v := row.view
  s!"{f.exponentBits},{f.mantissaBits},{v.tile.x},{v.tile.y},{v.tile.width},{v.tile.height}," ++
  s!"{v.region.x.lo},{v.region.x.hi},{v.region.y.lo},{v.region.y.hi}," ++
  s!"{v.exact.lo},{v.exact.hi},{reasonName v.exact.reason}," ++
  s!"{row.rounded.lo},{row.rounded.hi},{reasonName row.rounded.reason},{row.loss.lo},{row.loss.hi}," ++
  s!"{cell (v.agreement.map (·.eta))},{v.margin.visited},{marginName v.margin.finish}"

private def writeCsv (path : String) (csv : String) : IO Unit :=
  if path == "-" then IO.print csv else IO.FS.writeFile path csv

private def run (options : Options) (screen : Screen) : IO Unit := do
  let root := Screen.root screen
  let shell := root.region screen
  let formats : List Format := options.exponents.flatMap fun e => options.mantissas.map fun p => ⟨e, p⟩
  let refX := screen.width / 2
  let refY := screen.height / 2
  let useReference := options.referenceMaxSteps > 0 && options.certificateSteps > 0 &&
    (cuspAgreement shell shell options.cap).isNone
  let reference := if useReference then
    let g : Grid := ⟨max 512 screen.grid.fractionBits⟩
    some (Trail.reference g (g.quantize (screen.pixel refX refY))
      (min options.cap options.referenceMaxSteps - 1))
    else none
  let evidence : Evidence shell := match reference with
    | some trail => match trail.nearReturn with
      | some prefixTrail =>
        -- Trial residuals are independent of the requested mantissa list.
        -- The second allowance is a small fraction of the pixel spacing.
        let g := trail.grid
        let eta := max g.slack (g.up (min 1 (screen.pitch / 64)))
        assessCandidate shell ([g.slack, eta].eraseDups) (options.certificateSteps / 4) 0 prefixTrail .nearReturn
      | none => {}
    | none => if options.referenceMaxSteps = 0 && (exactBounds shell options.cap).reason == .mixed then
        buildEvidence shell screen formats options.certificateSteps else {}
  let periodicPriority := evidence.priority screen
  let priority (left right : Tile) : Ordering :=
    let old := periodicPriority left right
    if useReference then
      let focus := if right.Contains refX refY && 1 < right.weight then .gt
        else if left.Contains refX refY && 1 < left.weight then .lt else .eq
      if old == .eq then focus else old
    else old
  let grid := partitionWith priority root options.maxTiles
  -- Check the rectangle containing the anchor first. Spend remaining work
  -- on the largest unresolved rectangles of the same partition.
  let priorityKey (t : Tile) := (if t.Contains refX refY then root.weight else 0) + t.weight
  let tiles := if useReference then grid.mergeSort (fun a b => priorityKey b ≤ priorityKey a) else grid
  let rootEscapes (a : Option (ShellAssessment shell)) := a.any (fun c => c.val.deadline.isSome)
  let escapeTrail := evidence.escapeTrail.filter (fun _ =>
    !rootEscapes evidence.exact || formats.any (fun f => !rootEscapes (evidence.forFormat f)))
  let mut certificateWork := evidence.work
  let mut viewArray : Array (ViewTile shell options.cap) := #[]
  for tile in tiles do
    let region := tile.region screen
    let checked : Evidence region := match escapeTrail with
      | some trail => buildTileEscape trail region formats (options.certificateSteps - certificateWork)
      | none => {}
    certificateWork := certificateWork + checked.work
    let marginBudget := options.certificateSteps - certificateWork
    let elementary := betterAgreement (cuspAgreement shell region options.cap)
      (evidence.agreement region options.cap)
    let (margin, agreement) := match reference, elementary with
      | some trail, none => Agreement.fromMargins (b := region) trail options.cap marginBudget
      | _, _ => ({}, elementary)
    certificateWork := certificateWork + margin.visited
    let exact := Agreement.exactBounds agreement (evidence.exactCount checked options.cap)
    viewArray := viewArray.push ⟨tile, region, checked, agreement, margin, exact⟩
  let views := viewArray.toList
  let mut csv := "center_x,center_y,zoom,vertical_span,horizontal_span,width,height,max_iterations," ++
    "exponent_bits,mantissa_bits,tiles,pixels,mean_lo,mean_hi,median_lo,median_hi,unresolved_pixels,possible_overflow_pixels," ++
    "checked_return_length,certificate_phases,shared_safe_prefix,exact_trapped_pixels,rounded_trapped_pixels," ++
    "reference_updates,certified_pixels,certified_fraction,required_mantissa_50,required_mantissa_90," ++
    "required_mantissa_99,required_mantissa_100\n"
  let mut tileCsv := "exponent_bits,mantissa_bits,x,y,width,height,min_x,max_x,min_y,max_y," ++
    "exact_lo,exact_hi,exact_reason,rounded_lo,rounded_hi,rounded_reason,loss_lo,loss_hi," ++
    "allowed_step_error,reference_phases,reference_reason\n"
  let viewText := s!"{screen.center.x},{screen.center.y},{screen.zoom},{screen.spanY},{screen.spanX}," ++
    s!"{screen.width},{screen.height},{options.cap},"
  let weights := views.map fun v => (v.tile.weight, v.agreement.map (·.eta))
  let referenceUpdates := (reference.map Trail.length).getD 0
  for exp in options.exponents do
    let levels := [50, 90, 99, 100].map fun percentage =>
      cell (requiredWidth shell weights exp ((root.weight * percentage + 99) / 100))
    let levelText := String.intercalate "," levels
    for p in options.mantissas do
      let format : Format := ⟨exp, p⟩
      let eta := roundedResidual format shell
      let roundedCheck := evidence.forFormat format
      let rows := views.map fun view =>
        let result := Agreement.roundedBounds view.agreement eta (evidence.roundedCount view.checked format options.cap)
        (⟨view, result, lossBounds options.cap view.exact result⟩ : Row shell options.cap)
      let summary := summarize (rows.map fun row => ⟨row.view.tile.weight, row.loss⟩)
      let possibleOverflow := (rows.map fun row =>
        if options.cap < row.rounded.hi then row.view.tile.weight else 0).sum
      let trapped (bounds : Row shell options.cap → CountRange) := (rows.map fun row =>
        if (bounds row).reason == .periodicTrap then row.view.tile.weight else 0).sum
      let sharedPrefix := min ((evidence.exact.map fun a => a.val.known).getD 0)
        ((roundedCheck.map fun a => a.val.known).getD 0)
      let certified := (rows.map fun row => if row.loss.hi = 0 then row.view.tile.weight else 0).sum
      let fraction : Rat := (certified : Rat) / summary.pixels
      csv := csv ++ viewText ++ s!"{exp},{p},{tiles.length},{summary.pixels}," ++
        s!"{summary.meanLo},{summary.meanHi},{summary.medianLo},{summary.medianHi}," ++
        s!"{summary.unresolved},{possibleOverflow},{evidence.returnLength},{certificateWork},{sharedPrefix}," ++
        s!"{trapped (fun row => row.view.exact)},{trapped Row.rounded}," ++
        s!"{referenceUpdates},{certified},{fraction},{levelText}\n"
      if options.tileCsv.isSome then
        for row in rows do
          tileCsv := tileCsv ++ tileLine format row ++ "\n"
  writeCsv options.csv csv
  if let some path := options.tileCsv then
    writeCsv path tileCsv

public def main (args : List String) : IO UInt32 := do
  if args == ["--help"] then
    IO.print usage
    return 0
  match (parse args {} []).bind (fun opts => (screenOf opts).map fun screen => (opts, screen)) with
  | .error error =>
    IO.eprintln error
    return 1
  | .ok (options, screen) =>
    if options.tileCsv == some options.csv then
      IO.eprintln "--csv and --tile-csv need separate destinations"
      return 1
    run options screen
    return 0

end DirectPrecisionBound

public def main (args : List String) : IO UInt32 := DirectPrecisionBound.main args
