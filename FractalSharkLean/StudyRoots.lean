import FractalSharkProofs.ReferenceOrbit.GPU.Research.IntegerScan

/-! Independent reader for --export-cpu-proof-traces Newton endpoint pairs.
Use a separate accuracy and period request, even when a file names them.
The disk center trajectory and all proper-divisor checks are recomputed. -/
open FractalSharkProofs.ReferenceOrbit
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open FractalSharkProofs.DirectPrecision.ReturnMap
open PrecisionEstimate (Parameter)

namespace RootEvidence

def scalar (width : ℕ) (line : String) : IO ℚ := do
  let e::count::words := line.trimAscii.toString.splitOn " " | throw (IO.userError "scalar")
  let some exponent := e.toInt? | throw (IO.userError "exponent")
  let some n := count.toInt? | throw (IO.userError "count")
  if n.natAbs != words.length || exponent.natAbs > 64000000 then
    throw (IO.userError "invalid MPIR storage")
  let mut value := 0
  for word in words.reverse do
    let some w := word.toNat? | throw (IO.userError "word")
    if w ≥ 2^width then throw (IO.userError "limb overflow")
    value := (value <<< width) + w
  if value == 0 && n != 0 then throw (IO.userError "unnormalized MPIR zero")
  return (if n < 0 then -(value : ℚ) else value) * (2:ℚ)^exponent

def check (path : String) (period bits : ℕ) : IO Unit := do
  let [header,a,b,r,c,d,e,f] := (← IO.FS.lines path).toList | throw (IO.userError "expected seven scalars")
  let ["root1",p,k,w] := header.trimAscii.toString.splitOn " " | throw (IO.userError "root1")
  let some width := w.toNat? | throw (IO.userError "width")
  if p.toNat? != some period || k.toNat? != some bits || period == 0 || bits == 0 ||
      bits > 16777216 || (width != 32 && width != 64) then throw (IO.userError "request mismatch")
  let seed : Parameter := ⟨← scalar width a,← scalar width b⟩
  let radius ← scalar width r
  let x : Parameter := ⟨← scalar width c,← scalar width d⟩
  let y : Parameter := ⟨← scalar width e,← scalar width f⟩
  let g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨bits+384⟩
  let ε := 1/(2:ℚ)^bits
  let ρ := 2*ε
  let request : FinalAcceptance.Request := ⟨seed,radius,period,bits,y⟩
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

end RootEvidence

def main (args : List String) : IO Unit := do
  RootEvidence.controls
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
