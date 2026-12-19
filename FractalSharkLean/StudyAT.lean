import FractalSharkProofs.ReferenceOrbit.LAv3ATMetrics

/-!
  lake env lean --run StudyAT.lean
  lake env lean --run StudyAT.lean --sweep
  lake env lean --run StudyAT.lean --audit <historical-order28> <historical-projected-rows>
  lake env lean --run StudyAT.lean --published <order28-directory> <projected-rows-directory>

Coefficient-only study. No files are needed for the built-in controls.
The optional file comparison rejects any difference from the captures.
-/

open FractalSharkProofs.ReferenceOrbit ATReplay ATDyadic

namespace StudyAT

def ensure (ok : Bool) (msg : String) : IO Unit := do
  unless ok do throw (IO.userError msg)

-- Treat the text export as a raw-bit contract. Rendering the expected
-- lines avoids interpreting decimal mantissas through host floating point.
def hex (v : Nat) := "0x" ++ (String.ofList (Nat.toDigits 16 v)).toLower

def metadata (steps : Nat) (fields : Array ATCases.Field) (pair : Bool) : String := Id.run do
  let mut lines := #[
    "LAReference:",
    "Construction: 3 1 1",
    "AddPointOptions: 0",
    "UseAT(bool): 1",
    "LAStageCount: 5",
    "IsValid(bool): 1",
    "LAParameters:",
    "DetectionMethod: 1",
    "LAThresholdScale(exp2): -24",
    "LAThresholdCScale(exp2): -24",
    "Stage0PeriodDetectionThreshold2(exp2): -2",
    "PeriodDetectionThreshold2(exp2): -5",
    "Stage0PeriodDetectionThreshold(exp2): -10",
    "PeriodDetectionThreshold(exp2): -10",
    s!"StepLength: {steps}"]
  for f in fields do
    let mut line := f.key ++ ":"
    for i in [:f.parts.size] do
      let c := f.parts[i]!
      if pair then
        line := line ++ s!" mantissaOneBits(base16): {hex c.high} mantissaTwoBits(base16): {hex c.low}"
      else
        let part := if f.parts.size == 1 then "" else if i == 0 then "Real" else "Imag"
        line := line ++ s!" mantissa{part}Bits(base16): {hex c.source}"
    let e := (f.exponent % 2^64).toNat
    lines := lines.push (line ++ s!" exp2(base16): {hex e}")
  return String.intercalate "\n" lines.toList

def checkFile (path : System.FilePath) (expected : String) : IO Unit := do
  let txt ← IO.FS.readFile path
  ensure ((txt.replace "\r\n" "\n").trimAsciiEnd.toString == expected) s!"capture changed {path}"

/-- Load little-endian logical words from TableWords, independent of
class padding. A packed pair stores its head in the low 32 bits. -/
def word (bytes : ByteArray) (i : Nat) : Nat := Id.run do
  let mut x := 0
  for j in [:8] do x := 256*x + bytes[8*i+7-j]!.toNat
  return x

def narrow (raw : Nat) : Option Nat := do
  let n ← decode raw
  let k := n.natAbs.log2
  let sign := (raw >>> 63) <<< 31
  if k < 948 then return sign + (n.natAbs >>> 925)
  return sign + (k-947)*2^23 + ((n.natAbs >>> (k-23)) % 2^23)

def packed (x : Nat) : Option Nat := do
  let c ← predict x
  return (← narrow c.high) + ((← narrow c.low) <<< 32)

def checkRows (dir : System.FilePath) (name : String) : IO Unit := do
  let src ← IO.FS.readBinFile (dir / (name ++ ".fields"))
  let dst ← IO.FS.readBinFile (dir / (name ++ "-pair.fields"))
  ensure (src.size == dst.size && src.size ≥ 16) "short or asymmetric logical table"
  let levels := word src 0
  let rows := word src 1
  let first := 2+4*levels
  ensure (levels == 5 && rows == 27573 && src.size == 8*(first+18*rows)) "View 14 logical table extent"
  let mut count := 0
  for j in [:src.size/8] do
    let a := word src j
    let b := word dst j
    let scalar := if j < first then j ≥ 2 && (j-2)%4 == 2
      else (j-first)%18 < 16 && (j-first)%2 == 0
    if scalar then
      unless packed a == some b do
        throw (IO.userError s!"{name} word {j} from {hex a}, expected {packed a}, read {hex b}")
      count := count+1
    else
      unless a == b do throw (IO.userError s!"{name} exponent or link changed at word {j}")
  ensure (count == 8*rows+levels) "incomplete coverage"
  IO.println s!"{name} {rows} rows, {count} packed pairs, all exponents and links exact"

def checkIntervals (d28 : System.FilePath) : IO Unit := do
  let mut lines := #["width grid field x y"]
  for c in ATCases.controls do
    let expand (x e : Int) := x <<< (2368+e).toNat
    lines := lines.push s!"{c.width} 2368 {c.key} {expand c.re c.reShift} {expand c.im c.imShift}"
  checkFile (d28 / "frame-28-fields.txt") (String.intercalate "\n" lines.toList)

def audit (d28 d14 : System.FilePath) : IO Unit := do
  for (name,n,fs) in ATCases.captures do
    let dir := if name == "order28" then d28 else d14
    let raw := if name == "order28" then "order28-double" else name
    checkFile (dir / (raw ++ ".metadata")) (metadata n fs false)
    checkFile (dir / (name ++ "-pair.metadata")) (metadata n fs true)
  checkIntervals d28
  IO.println "All ten metadata files and all 15 interval controls match"
  for name in ["canonical","truncate","window","nearest"] do checkRows d14 name

-- Exercise every finite binary64 exponent field, both signs, exact
-- words, head midpoints and neighbors, residual midpoints of both
-- parities, binade carries, the underflow transition and overflow.
def sweep : IO Unit := do
  let fractions : Array Nat := #[0,1,2^26,2^27,2^27+7,2^27+8,2^27+9,
    2^27+24,2^28-1,2^28,2^28+1,3*2^28,2^51,2^52-2^29,2^52-2^28,2^52-1]
  let mut total := 0
  let mut overflows := 0
  let mut tight := 0
  let mut tiny := 0
  let mut copies := 0
  for e in [:2047] do
    for f in fractions do
      for sign in [0,2^63] do
        let raw := sign + e*2^52 + f
        unless crossCheck raw do throw (IO.userError s!"binary64 sweep failed {hex raw}")
        total := total+1
        match predict raw with
        | none => overflows := overflows+1
        | some c =>
          let some delta := signedUlps c | throw (IO.userError "not on source grid")
          if delta.natAbs == 8 then tight := tight+1
          if delta.natAbs > 8 then
            unless e < 922 do throw (IO.userError "normal bound")
            tiny := tiny+1
          let some p := unpack c | throw (IO.userError "invalid pair")
          if GPU.Research.DoubleFloat.sum2 true p.hi p.lo != some p then copies := copies+1
  ensure (total == 2047*2*fractions.size && overflows > 0 && tight > 0 && tiny > 0 && copies > 0)
    "missing boundary class"
  IO.println (s!"{total} exponent checks, {overflows} overflow, {tight} tight, " ++
    s!"{tiny} tiny over 8 ulps, {copies} FTZ differences")

def negative : IO Unit := do
  ensure (!(fromProduct 1 0 true).exactGrid && (fromProduct scale 0 true).exactGrid)
    "undetected loss in product rescaling"
  let c := ATCases.view28[2]!.parts[0]!
  -- Perturb one binary32 ulp of the tail, not merely a spare bit
  -- of its widened representation. A swapped pair has the same sum.
  for bad in [{c with low := 0},{c with low := c.low + 2^29},
              {c with high := c.low,low := c.high},{c with high := c.high + 1}] do
    ensure (!agrees bad) "bad pair accepted"
  let field := ATCases.view28[2]!
  let wrong := ATCases.view28.set! 2 {field with exponent := field.exponent+1}
  ensure (metadata steps wrong true != metadata steps ATCases.view28 true) "exponent mutation"
  ensure (predict (2^63) == some ⟨2^63,0,0⟩ &&
    predict (2^63+1) == some ⟨2^63+1,2^63,0⟩ &&
    (predict (2047*2^52)).isNone && (predict (2047*2^52+1)).isNone &&
    (predict (2^64)).isNone) "sign or nonfinite case"

-- View 14 spans exponents beyond physical binary64. Each chosen
-- component has the same exponent in all variants, so compare in
-- mantissa space and reject a change to that premise.
def variation14 : IO Unit := do
  let read (f : ATCases.Field) : IO Z := do
    let some x := decode f.parts[0]!.source | throw (IO.userError "View 14 real")
    let some y := decode f.parts[1]!.source | throw (IO.userError "View 14 imaginary")
    return point x y
  let mut trunc := #[]
  let mut window := #[]
  for i in [3,2,4,5] do
    let c := ATCases.canonical[i]!
    let n := ATCases.nearest[i]!
    let w := ATCases.window[i]!
    ensure (c.key == n.key && c.key == w.key && c.exponent == n.exponent &&
      c.exponent == w.exponent) "View 14 common scale"
    let a ← read c
    let b ← read n
    let u ← read w
    trunc := trunc.push (score b a)
    window := window.push (score b u)
    ensure (if i == 5 then a.sq > b.sq else a.sq < b.sq) "View 14 magnitude ordering"
  IO.println s!"View 14 changes vs RN53 in A P Q h, truncation {trunc}, window {window}"

def conversion : IO Unit := do
  IO.println "Order: ThresholdC, SqrEscapeRadius, RefC, ZCoeff, CCoeff, InvZCoeff,"
  IO.println "CCoeffSqrInvZCoeff, CCoeffInvZCoeff, CCoeffNormSqr, RefCNormSqr, factor"
  IO.println "Complex fields report real then imaginary. Units are local binary64 ulps."
  for (name,_,fields) in ATCases.captures do
    let mut offsets := #[]
    for field in fields do
      for c in field.parts do
        ensure (agrees c) s!"{name} {field.key} mismatch"
        let some u := signedUlps c | throw (IO.userError "fractional ulp")
        offsets := offsets.push u
    ensure (offsets.size == 17) "field layout"
    IO.println s!"{name} signed binary64 ulps {offsets}"

def high : Arithmetic := ⟨160,.split⟩
def binary64 : Arithmetic := ⟨53,.split⟩
def extended : Arithmetic := ⟨64,.split⟩
def combined : Arithmetic := ⟨53,.combined⟩

def storage (f : Frame) : IO Frame := do
  ensure (f.parts.all (·.exactGrid)) "replay lost product bits at the fixed-grid boundary"
  let some pair := storePair (f.map (precision 53)) | throw (IO.userError "small mantissa")
  return pair

-- Keep the established key order and shared exponents, but predict all
-- mantissas and both binary32 words from the recomputed nearest-even orbit.
-- Decoding the candidate back to an integer rejects any hidden rounding.
def fields28 (f : Frame) : IO (Array ATCases.Field) := do
  let values := derived binary64 f
  ensure (values.size == ATCases.view28.size) "missing derived fields"
  let mut result := #[]
  for field in ATCases.view28, z in values do
    let shift := (1074-grid : Int)-field.exponent
    ensure (z.exactGrid && shift ≥ 0 && (field.parts.size == 2 || z.y == 0)) "invalid AT grid"
    let mut parts := #[]
    for coord in #[z.x,z.y].extract 0 field.parts.size do
      let x := coord <<< shift.toNat
      let k := x.natAbs.log2
      ensure (52 ≤ k && k < 2098) "expected normal binary64 component"
      let bits := (if x < 0 then 2^63 else 0) + (k-51)*2^52 + (x.natAbs >>> (k-52))%2^52
      ensure (decode bits == some x) "inexact raw field"
      let some part := predict bits | throw (IO.userError "unsupported paired mantissa")
      ensure (agrees part) "inconsistent head or residual"
      parts := parts.push part
    result := result.push { field with parts }
  return result

def published (d28 d14 : System.FilePath) : IO Unit := do
  let o ← IO.ofExcept orbit
  let truth := frame high (serial high o.zs 0 steps) o.zs[steps]!
  ensure (o.minBits ≥ 64 && checkControls truth) "unresolved wide orbit"
  let some ref := reference truth.a | throw (IO.userError "missing interval reference")
  let zs := o.zs.map (·.map (project (.nearest 53)))
  let t ← IO.ofExcept (table binary64 zs)
  ensure (t.periods == #[30,115,1760,16045] && t.sizes == #[557,143,9,1] &&
    t.joins == 556) "current View 28 hierarchy"
  let f := frame binary64 t.row zs[steps]!
  let pair ← storage f
  let predicted ← fields28 f
  ensure (report ref f == "45 45 44 45" && report ref pair == report ref f) "unexpected RN53 accuracy"
  ensure (predicted != ATCases.view28) "truncation is not a positive control"
  checkFile (d28 / "order28-double.metadata") (metadata steps predicted false)
  checkFile (d28 / "order28-pair.metadata") (metadata steps predicted true)
  checkIntervals d28
  IO.println s!"View 28, all 17 fields, A P Q h bits, double {report ref f}, pair {report ref pair}"
  for (name,n,fs) in ATCases.captures do
    if name == "order28" then continue
    checkFile (d14 / (name ++ ".metadata")) (metadata n fs false)
    checkFile (d14 / (name ++ "-pair.metadata")) (metadata n fs true)
    checkRows d14 name
  checkFile (d14 / "published.metadata") (metadata 116694 ATCases.nearest false)
  checkFile (d14 / "published-pair.metadata") (metadata 116694 ATCases.nearest true)
  checkRows d14 "published"
  IO.println "View 14, current metadata equals the independent RN53 reconstruction"

def emit (ref : Array Box) (title : String) (f : Frame) : IO Unit := do
  let pair ← storage f
  let some direct := storePair f | throw (IO.userError "small direct mantissa")
  IO.println s!"{title}    {report ref f}    {report ref pair}    {report ref direct}"

def ratios (ref : Array Box) (d v : Frame) : Array Nat := Id.run do
  -- Ratio of the minimum existing field error to the maximum size
  -- of a change. Use the rounded control cell, not an exact center.
  let mut out := #[]
  for b in ref, x in d.parts, y in v.parts do
    out := out.push (((b.c.sub x).mag-b.radius)/(x.sub y).mag)
  return out

def residuals (o : Orbit) (t : Table) (ab : Row) (d : Frame) : IO Unit := do
  let z := o.zs[steps]!.map (chop 53)
  let product (a b out : Z) := relative (lift out).mag (residual a b out)
  let lost (f g : Z) := relative f.mag (f.sub g).mag
  IO.println ("Final products P Q, reciprocal residual Ah-1, bits " ++
    s!"{product d.a z d.ref} {product d.a t.row.b d.coeff} {product d.a d.inv one}")
  IO.println ("Unscaled inputs C A B, bits " ++
    s!"{lost o.zs[steps]! z} {lost ab.a t.row.a} {lost ab.b t.row.b}")
  IO.println ("Recovered C and B from Ph and Qh, bits " ++
    s!"{product d.ref d.inv o.zs[steps]!} {product d.coeff d.inv ab.b}")

  -- Compare B/A and Q/A² by cross multiplication. The scale cancels
  -- twice in the latter. The one-grid difference in the cross products
  -- is removed by an exact shift, without another division.
  let br := exactMul d.a ab.b
  let bl := exactMul ab.a t.row.b
  let qr := exactMul (exactMul d.a d.a) ab.b
  let ql := lift (exactMul d.coeff ab.a)
  IO.println s!"After removing scale from B and both factors of Q, bits {score br bl} {score qr ql}"

def replay : IO Unit := do
  let o ← IO.ofExcept orbit
  let s ← IO.ofExcept (lossBound o)
  let k ← IO.ofExcept (lossPPQ s)
  IO.println s!"Orbit {o.zs.size-1}, radius < 2^({(o.maxRadius.log2:Int)+1-grid})"
  IO.println s!"{o.roundedUp} outward roundings, {o.tailReads} inspected, {o.windowMisses} repaired"
  IO.println s!"Guaranteed relative scale loss > {k}e-15 from {steps-1} factors, S >= {s}/2^120"
  let some actual := captured false | throw (IO.userError "decode double")
  let some stored := captured true | throw (IO.userError "decode pair")
  ensure (o.minBits ≥ 64) "insufficient bits for the source window"
  let ab := serial high o.zs 0 steps
  let truth := frame high ab o.zs[steps]!
  ensure (checkControls truth) "wide replay differs from the 15 rounded controls"
  let some ref := reference truth.a | throw (IO.userError "missing 96-bit field")
  let raw := o.zs.map (·.map (chop 53))
  let t ← IO.ofExcept (table binary64 raw)
  let native := frame binary64 t.row raw[steps]!
  ensure (native == actual && (← storage native) == stored) "historical truncated AT mismatch"
  ensure (allFields binary64 native) "derived or limiting field differs from the native metadata"
  ensure (s == 3623416929247624879373660 && k == 1362) "projection witness changed"
  ensure (t.periods == #[30,115,1760,16045] && t.sizes == #[557,143,9,1] &&
    t.joins == 556) "View 28 hierarchy regression"
  IO.println s!"Periods {t.periods}, rows {t.sizes}, {t.joins} joins, all 17 components exact"
  IO.println (s!"Historical truncated A P Q h bits, builder {report ref actual}, " ++
    s!"pair {report ref stored}, cast {scores actual stored}")
  IO.println s!"Lower bound on preexisting error / cast delta {ratios ref actual stored}"
  ensure (report ref actual == "39 39 38 39" && report ref stored == report ref actual &&
    (ratios ref actual stored).all (· > 1000)) "conversion attribution regression"
  IO.println s!"For comparison, single binary32 mantissas {report ref (actual.map (precision 24))}"
  residuals o t ab actual
  IO.println "Each group is A P Q h. Before storage | via binary64 to pair | directly to pair"
  emit ref "wide original" truth
  for (label,m) in [("trunc",Source.truncate),("window",.window),("RN53",.nearest 53),
                    ("RN64",.nearest 64)] do
    let zs := o.zs.map (·.map (project m))
    let c := zs[steps]!
    let wide := frame high (serial high zs 0 steps) c
    emit ref (label ++ " wide serial") wide
    if m == .truncate then
      ensure ((ratios ref actual wide).all (· > 100)) "truncation alone fails to explain the discrepancy"
      IO.println (s!"Source alone vs native {scores actual wide}, " ++
        s!"preexisting / remainder {ratios ref actual wide}")
    emit ref (label ++ " 53 serial") (frame binary64 (serial binary64 zs 0 steps) c)
    for p in [binary64,combined,extended,high] do
      let tab ← IO.ofExcept (table p zs)
      ensure (tab.periods == t.periods && tab.stops == t.stops && tab.joins == t.joins)
        "grouping changed"
      let trial := frame p tab.row c
      if m == .nearest 53 && p.products == .split && p.width ≤ 64 then
        let expected := if p.width == 53 then "45 45 44 45" else "48 48 47 47"
        ensure (report ref (← storage trial) == expected) "nearest result changed"
      let alg := if p.products == .split then "split" else "combined"
      emit ref s!"{label} {p.width} {alg} tree" trial
  let products := 2*(steps-1)
  IO.println s!"Work in complex products, serial {products}, tree {products+2*t.joins}"

end StudyAT

def main (args : List String) : IO Unit := do
  StudyAT.conversion
  StudyAT.negative
  StudyAT.variation14
  match args with
  | [] => StudyAT.replay
  | ["--published",d28,d14] => StudyAT.published d28 d14
  | ["--sweep"] => StudyAT.sweep
  | ["--audit",d28,d14] => StudyAT.audit d28 d14
  | _ => throw (IO.userError "expected no arguments, --sweep, or (--audit | --published) <order28> <projected-rows>")
