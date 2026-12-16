import FractalSharkProofs.ReferenceOrbit.LAv3Viewport
import FractalSharkProofs.ReferenceOrbit.LAv3Auto

/-! Read the current Windows golden orbit location header. Compare it in
exact rationals with the preset center and a centered square raster. This
does not require a GPU, decompression, or matching PNG encoders. -/
open FractalSharkProofs.ReferenceOrbit.LAv3

namespace SavedStudy

def word (bytes : ByteArray) (pos width : Nat) (little : Bool) : IO Nat := do
  if pos+width > bytes.size then throw (IO.userError "short location")
  let mut n := 0
  for j in [:width] do
    let i := if little then pos+width-1-j else pos+j
    n := (n <<< 8)+bytes[i]!.toNat
  return n

def signed (n w : Nat) : Int :=
  if n < 2^(w-1) then (n : Int) else (n:Int) - 2^w

-- MPIR raw integers have a signed big-endian byte length. The
-- preceding mpf limb exponent in this Windows file is little-endian.
def mpf (bytes : ByteArray) (atByte : Nat) : IO (ℚ × Nat) := do
  let e := signed (← word bytes atByte 4 true) 32
  let n := signed (← word bytes (atByte+4) 4 false) 32
  if n.natAbs > 2097152 || e.natAbs > 262144 then throw (IO.userError "MPIR limits")
  let m := Int.ofNat (← word bytes (atByte+8) n.natAbs false)
  let limbs := (n.natAbs+7)/8
  let value : ℚ := (if n < 0 then -m else m) * (2:ℚ)^(64*(e-(limbs:Int)))
  return (value,atByte+8+n.natAbs)

def read (path : System.FilePath) (double : Bool) : IO (Viewport.Box × Int × Nat) := do
  let bytes ← IO.FS.readBinFile path
  let magic ← word bytes 0 8 true
  if magic != (if double then 0x000a0d56504d49ff else 0x536861726b733a29) then
    throw (IO.userError "Imagina/Sharks signature")
  let start ← word bytes 16 8 true
  let ref ← word bytes 24 8 true
  let mant ← word bytes start 8 true
  let e := signed (← word bytes (start+8) 8 true) 64
  let n ← word bytes (start+16) 8 true
  if mant >>> 52 != 1023 || e.natAbs > 16777216 || n > Auto.limit64 then
    throw (IO.userError "expected a supported positive normalized radius and limit")
  let x : Nat := 2^52 + mant%2^52
  let r : ℚ := (x:ℚ)*2^(e-52)
  let (cx,p) ← mpf bytes (start+24)
  let (cy,endPos) ← mpf bytes p
  if endPos != ref || ref ≥ bytes.size || (Auto.reciprocal true true r).isNone then
    throw (IO.userError "reference offset or reciprocal")
  return (⟨cx,cy,r⟩,e,n)

def ratioBits (x : ℚ) : String :=
  if x == 0 then "equal" else
    let t := (x.num.natAbs.log2 : Int) - x.den.log2
    toString (if |x| < (2:ℚ)^t then t-1 else t)

def compare (view : Nat) (path : System.FilePath) (double : Bool) : IO Unit := do
  let a ← Viewport.preset view
  let x := (a[0]!+a[2]!)/2
  let y := (a[1]!+a[3]!)/2
  let radius := max (a[2]!-a[0]!) (a[3]!-a[1]!)/2
  let (saved,e,n) ← read path double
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
