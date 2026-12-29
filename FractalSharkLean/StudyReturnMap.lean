import FractalSharkProofs.ReferenceOrbit.NewtonHybridStored

/-! Run from FractalSharkLean with lake env lean --run StudyReturnMap.lean.
This longer, opt-in numerical check uses only the checked integer disk
operations. It reads both full decimal strings from the C++ preset.
There is no dependency on MPIR, a generated orbit, or a GPU. -/

namespace FractalSharkProofs.ReferenceOrbit.ReturnStudy

open ReturnMapReplay ReturnMapBall ReturnMapMagnitude GPU.Research.IntegerScan

/-- The preset consists of ordinary decimal literals split over many
lines. Accumulate chunks as integers before performing a single exact
rational division. Reject any change in the input grammar. -/
private def coordinate (file name : String) : IO (ℚ × ℕ) := do
  let [_,suffix] := file.splitOn ("const char *" ++ name ++ " =")
    | throw (IO.userError s!"Expected one declaration of {name}")
  let literal :: _ :: _ := suffix.splitOn ";"
    | throw (IO.userError s!"Unterminated declaration of {name}")
  let parts := (literal.splitOn "\n").map (fun s => s.trimAscii.toString)
    |>.filter (fun s => !s.isEmpty)
  let strings ← parts.mapM (fun s => do
    let ["",body,""] := s.splitOn "\""
      | throw (IO.userError s!"Unexpected coordinate literal for {name}")
    return body)
  let integer :: digits := strings
    | throw (IO.userError s!"Empty coordinate {name}")
  unless integer.endsWith "." && !digits.isEmpty do
    throw (IO.userError s!"Expected decimal coordinate {name}")
  let some whole := (integer.dropEnd 1).toString.toInt?
    | throw (IO.userError s!"Bad integer part of {name}")
  let mut places := 0
  let mut mantissa := whole.natAbs
  for part in digits do
    let some chunk := part.toNat? | throw (IO.userError s!"Invalid fractional part of {name}")
    places := places + part.length
    mantissa := mantissa * 10^part.length + chunk
  let signed : ℤ := if integer.startsWith "-" then -(mantissa:ℤ) else mantissa
  return ((signed:ℚ)/10^places,places)

-- The grid is absolute. It must resolve t³ even before multiplication
-- by the large third Taylor coefficient. The checker rejects any ball
-- crossing a rounding boundary regardless of the chosen grid.
private def grid : G := ⟨32768⟩
private def oldLength : ℕ := 8861
private def returningIndex : ℕ := 17726
private def finalIndex : ℕ := 35452
-- At the last return, the outer disk radius and desired contraction
-- determine the absolute target. The integer audit pays for two
-- sources of error, each smaller than that radius times 2^(-stepBits).
private def outerBits : ℕ := 16726
private def stepBits : ℕ := 931
private def targetBits : ℕ := outerBits + stepBits - 1
private def limbBits : ℕ := 32
private def outputBits : ℕ := ((targetBits + limbBits - 1) / limbBits) * limbBits

private def report (label : String) (num den : Ball) (expected : ℤ) : IO Unit := do
  let some k := locate num den | throw (IO.userError s!"Unresolved binary bracket for {label}")
  unless k == expected do throw (IO.userError s!"Unexpected binary exponent {k} for {label}")
  IO.println s!"{label} has log2 strictly between {k} and {k+1}."

private def stepError (name : String) (s t : NewtonHybridReplay.Fraction Ball)
    (expected : ℤ) : IO Unit := do
  let some (j,k) := NewtonHybridReplay.compareStep grid s t
    | throw (IO.userError s!"Could not separate {name} denominators or error bracket")
  unless j == -16727 && k == expected do
    throw (IO.userError s!"Unexpected exponents {j}, {k} for {name}")
  IO.println s!"{name} direct step log2 in ({j},{j+1}), relative error log2 in ({k},{k+1})."

private def derivatives (param : Ball) : IO Unit := do
  let stop := returningIndex + oldLength
  let w := NewtonHybridReplay.sample grid param (oldLength-1)
    (returningIndex-oldLength) (finalIndex-stop)
  let x := w.base
  report "Direct first derivative" x.d (identity grid) 11264
  report "Direct second derivative" x.q (identity grid) 22528
  -- Each signed exponent below is the lower endpoint of a strict
  -- interval of width one. Both correction errors should fall in
  -- the value-error bracket, despite much smaller derivative errors.
  for (degree,u,ev,ed,eq) in [
      (1,w.linear,3555,-1908,-1908), (2,w.quad,1307,-4156,-4157),
      (3,w.cubic,-942,-6405,-6406)] do
    report s!"Order {degree} relative value error" (difference u.z x.z) x.z ev
    report s!"Order {degree} relative slope error" (difference u.d x.d) x.d ed
    report s!"Order {degree} relative curvature error" (difference u.q x.q) x.q eq
    stepError s!"Order {degree} Newton" (NewtonHybridReplay.newton x)
      (NewtonHybridReplay.newton u) ev
    stepError s!"Order {degree} Halley"
      (NewtonHybridReplay.halley grid x) (NewtonHybridReplay.halley grid u) ev

private def certificate (param : Ball) : IO NewtonHybridReplay.Box := do
  -- These scales are trial inputs, not estimates trusted by the checker.
  -- They need only resolve this very short prefix of one specific view.
  let s : NewtonHybridJump.Settings := ⟨4815,2245,12000,some ⟨1024,256⟩⟩
  let stop := returningIndex + oldLength
  let some w := NewtonHybridJump.jump grid param s (oldLength-1)
      (returningIndex-oldLength) (finalIndex-stop)
    | throw (IO.userError "Cubic jump budget or entrance test inconclusive")
  let newton := NewtonHybridReplay.newton w
  let halley := NewtonHybridReplay.halley grid w
  for (label,u) in [("Newton",newton),("Halley",halley)] do
    unless NewtonHybridJump.sufficient grid u stepBits do
      throw (IO.userError s!"Fewer than {stepBits} verified {label} bits")
    IO.println s!"{label} without evaluating the skipped interval, relative error < 2^(-{stepBits})."
    let some out := NewtonHybridStored.store grid param u outputBits
      | throw (IO.userError s!"Invalid {label} quotient")
    unless NewtonHybridStored.accurate grid param u outputBits stepBits out do
      throw (IO.userError s!"Lost precision in stored {label} update")
    IO.println s!"{label} at {outputBits} fractional bits retains {stepBits} relative bits."
  return w

-- A finer center enclosure permits a separate representability
-- test. Success means *every* coarser common dyadic grid fails.
private def storage (param : Ball) (s : NewtonHybridCenters.Cover) (h : ℕ)
    (label : String) (u : NewtonHybridReplay.Fraction Ball) : IO Unit := do
  -- A second width gives a much smaller independently checked error
  -- disk. It resolves the question of minimality at the target width.
  let fine := outputBits + limbBits
  let rate := 940
  let some out := NewtonHybridStored.store grid param u outputBits
    | throw (IO.userError s!"Invalid {label} output")
  unless NewtonHybridStored.validates grid param s h stepBits outputBits out do
    throw (IO.userError s!"Stored {label} update failed the disk check")
  let some a := NewtonHybridStored.store grid param u fine
    | throw (IO.userError s!"Invalid {label} center estimate")
  unless NewtonHybridStored.validates grid param s h rate fine a do
    throw (IO.userError s!"Inconclusive independent {label} center estimate")
  let mid := NewtonHybridStored.wire grid fine a
  let some w := NewtonHybridStored.store grid param u targetBits
    | throw (IO.userError s!"Invalid stored candidate at width {targetBits}")
  unless NewtonHybridStored.tight grid mid (h+rate) targetBits targetBits w do
    throw (IO.userError s!"Could not certify the minimum {label} coordinate width")
  IO.println s!"{label} minimum width for distance < 2^(-{targetBits}) is {targetBits} fractional bits."

-- Trial radii were selected by rounding the point Newton length
-- upwards to a power of two. None of these estimates is assumed by
-- the verifier. It checks the entire disk including proper divisors.
private def centers (param : Ball) (trial : Option NewtonHybridReplay.Box) : IO Unit := do
  for (p,h) in [(1058,2336),(1901,4487),(8861,7059),
      (returningIndex,10923),(finalIndex,outerBits)] do
    let some (j,s) := NewtonHybridCenters.scan grid param h p
      | throw (IO.userError s!"Could not exclude smaller periods for {p}")
    unless p == j && NewtonHybridCenters.passes s h do
      throw (IO.userError s!"Inconclusive center disk at period {p}")
    IO.println s!"Least period {p}, unique center at distance in (2^(-{h+1}),2^(-{h}))."
    if p == finalIndex then
      if let some w := trial then
        let k := stepBits
        for (label,u) in [("Newton",NewtonHybridReplay.newton w),
            ("Halley",NewtonHybridReplay.halley grid w)] do
          unless NewtonHybridCenters.improves grid s h k u do
            throw (IO.userError s!"{label} correction did not pass independent disk check")
          IO.println s!"{label} corrected distance to this center < 2^(-{h+k-1})."
          storage param s h label u

def run (args : List String) : IO Unit := do
  let file ← IO.FS.readFile "../HpSharkFloatLib/LargeCoords32.h"
  let (x,xDigits) ← coordinate file "strX"
  let (y,yDigits) ← coordinate file "strY"
  let point : PrecisionEstimate.Parameter := ⟨x,y⟩
  let stop := returningIndex + oldLength
  IO.println s!"View 32 decimal places {xDigits}, {yDigits}. Grid {grid.fractionBits} fractional bits."
  let param := encode grid point
  if args == ["--centers"] then return ← centers param none
  let trial ← certificate param
  if !args.isEmpty then return
  centers param (some trial)
  for (p,copiesCount,k) in [(1058,807,-670),(1901,1900,-2150),(8861,1900,-2245)] do
    let some t := probe grid param p copiesCount
      | throw (IO.userError s!"Unconfirmed copy length after Z{p}")
    report s!"Z{p} with {copiesCount} matching pairs" t (identity grid) k
  let some w := replay grid param (oldLength-1)
      (returningIndex-oldLength) (finalIndex-stop)
    | throw (IO.userError "View 32 projection certificate inconclusive or unexpected pattern")
  IO.println s!"{oldLength-1} matching HDR64 pairs after Z{returningIndex}. First difference at Z{stop}."
  IO.println s!"Orders 1, 2, 3 match Z{stop} through Z{finalIndex-1}."
  IO.println s!"At Z{finalIndex} only order 3 matches."
  unless row w.chosen (-2249) (-4497) (-6746) && row w.last 3555 1307 (-942) do
    throw (IO.userError "Relative error brackets inconclusive or unexpected")
  IO.println "Relative errors at the endpoint have binary exponents -2249, -4497, -6746."
  IO.println "Relative errors at the final return have binary exponents 3555, 1307, -942."
  report "Return magnitude" w.returning (identity grid) (-3531)
  report "Endpoint magnitude" w.chosen.base (identity grid) (-2244)
  report "Final magnitude" w.last.base (identity grid) (-5463)
  report "Reference magnitude ratio" w.chosen.base w.last.base 3218
  report "Linear absolute error gain" (difference w.last.linear w.last.base)
    (difference w.chosen.linear w.chosen.base) 2585
  report "Quadratic absolute error gain" (difference w.last.quad w.last.base)
    (difference w.chosen.quad w.chosen.base) 2585
  report "Cubic absolute error gain" (difference w.last.cubic w.last.base)
    (difference w.chosen.cubic w.chosen.base) 2585
  derivatives param

end FractalSharkProofs.ReferenceOrbit.ReturnStudy

def main (args : List String) : IO Unit := do
  unless args.isEmpty || args == ["--jump"] || args == ["--centers"] do
    throw (IO.userError "Usage: lake env lean --run StudyReturnMap.lean [--jump | --centers]")
  FractalSharkProofs.ReferenceOrbit.ReturnStudy.run args
