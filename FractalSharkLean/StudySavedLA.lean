import FractalSharkProofs.ReferenceOrbit.LAv3SavedGrid

/-! Read the current Windows golden orbit location header. Compare it in
exact rationals with the preset center and a centered square raster. This
does not require a GPU, decompression, or matching PNG encoders. -/
open FractalSharkProofs.ReferenceOrbit.LAv3

namespace SavedStudy

def ratioBits (x : ℚ) : String :=
  if x == 0 then "equal" else
    let t := (x.num.natAbs.log2 : Int) - x.den.log2
    toString (if |x| < (2:ℚ)^t then t-1 else t)

def compare (view : Nat) (path : System.FilePath) (double : Bool) : IO Unit := do
  let a ← Viewport.preset view
  let x := (a[0]!+a[2]!)/2
  let y := (a[1]!+a[3]!)/2
  let radius := max (a[2]!-a[0]!) (a[3]!-a[1]!)/2
  let (saved,e,n) ← SavedGrid.read path double
  let dx := (saved.x-x)/radius
  let dy := (saved.y-y)/radius
  let dr := (saved.radius-radius)/radius
  let grid := (2:ℚ)^(e-52)
  let old := Viewport.bin grid radius
  let encoded := Viewport.bin grid saved.radius
  let fine := grid/2^32
  let moved := Viewport.bin grid (saved.radius-fine)
  if moved+1 != encoded || (Auto.load n).map Auto.save != some n then
    throw (IO.userError "radius edge or iteration limit drift")
  -- Only the ideal geometry comparison uses the exact preset box.
  -- A tiny *hypothetical* downward displacement tests the bin edge.
  let worst := max |dx| |dy| + |dr|
  IO.println s!"view={view} HDR{if double then 64 else 32} limit={n} counter={Auto.counter n} exp={e} relativeLog2=(dx:{ratioBits dx},dy:{ratioBits dy},dr:{ratioBits dr}) pixelShiftBoundLog2={ratioBits (128*worst)}"
  IO.println s!"  trunc53 savedMinusPreset={encoded-old} savedMinusEpsilon={moved-encoded} exactCenter={dx == 0 && dy == 0} idealGridSame={dx == 0 && dy == 0 && dr == 0}"

end SavedStudy

def main (args : List String) : IO Unit := do
  let [folder] := args | throw (IO.userError "expected a RenderGolden run directory")
  let paths ← System.FilePath.readDir folder
  for view in [5,14] do
    for scalar in ["32","64"] do
      let start := s!"RenderGolden_ReferenceSave_GpuHDRx{scalar}PerturbedLAv2_View{view}_"
      let casesForScalar := paths.filter (fun p => p.fileName.startsWith start)
      let some p := casesForScalar[0]? | throw (IO.userError s!"missing {start}")
      let file := p.path / "orbit-max.im"
      let first ← IO.FS.readBinFile file
      for other in casesForScalar do
        if (← IO.FS.readBinFile (other.path / "orbit-max.im")) != first then
          throw (IO.userError "reload cases used different saved inputs")
      SavedStudy.compare view file (scalar == "64")
