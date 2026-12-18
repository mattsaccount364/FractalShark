module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.FinalAcceptance
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRouting

/-! Shared, strict readers for the native refinement and verification traces.
These observations are inputs to studies, never mathematical premises for
acceptance of a root. Times in the parsed records are nanoseconds. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.RootTrace
open PrecisionEstimate (Parameter)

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

def readRequest (path : String) (period bits : ℕ) : IO (FinalAcceptance.Request × Parameter × ℕ) := do
  let [header,a,b,r,c,d,e,f] := (← IO.FS.lines path).toList | throw (IO.userError "expected seven scalars")
  let ["root1",p,k,w] := header.trimAscii.toString.splitOn " " | throw (IO.userError "root1")
  let some width := w.toNat? | throw (IO.userError "width")
  if p.toNat? != some period || k.toNat? != some bits || period == 0 || bits == 0 ||
      bits > 16777216 || (width != 32 && width != 64) then throw (IO.userError "request mismatch")
  let seed : Parameter := ⟨← scalar width a,← scalar width b⟩
  let radius ← scalar width r
  let x : Parameter := ⟨← scalar width c,← scalar width d⟩
  let y : Parameter := ⟨← scalar width e,← scalar width f⟩
  return (⟨seed,radius,period,bits,y⟩,x,width)

-- Each block is one synchronous endpoint, including the start/stop indices.
-- The two HDR values are encoded as an exponent and binary64 mantissa bits.
structure Pass where
  bits : ℕ
  active : ℕ
  c : Parameter
  z : Parameter
  d : Parameter
  h : Parameter
  ns : ℕ
  tables : ℕ
  launch : ℕ
  direct : Bool

def hdr (line : String) : IO ℚ := do
  let [e,w] := line.trimAscii.toString.splitOn " " | throw (IO.userError "curvature fields")
  let some shift := e.toInt? | throw (IO.userError "HDR exponent")
  let some word := w.toNat? | throw (IO.userError "HDR mantissa")
  let exp := (word >>> 52) % 2048
  let mant : ℕ := word % 2^52
  if exp == 2047 || word ≥ 2^64 then throw (IO.userError "nonfinite HDR")
  if exp == 0 && mant == 0 then return 0
  if shift.natAbs > 64000000 then throw (IO.userError "unbounded HDR exponent")
  let n : ℕ := if exp == 0 then mant else mant+2^52
  return (if word ≥ 2^63 then -(n:ℚ) else n) * 2^(shift + (max exp 1:ℕ) - 1075)

def readPasses (file : String) (period bits width : ℕ) : IO (Array Pass) := do
  let lines ← IO.FS.lines file
  if lines.size < 11 || (lines.size-2)%9 != 0 then
    throw (IO.userError "pass file shape")
  let header := lines[0]!.trimAscii.toString
  let legacy := header == s!"passes1 {period} {bits} {width}"
  let mode := header.splitOn " " |>.getLast?.getD ""
  if !legacy && (header != s!"passes2 {period} {bits} {width} {mode}" ||
      !(["auto","ntt","direct"].contains mode)) then
    throw (IO.userError "pass file selection, period, bits or limb width")
  let count := (lines.size-2)/9
  if lines.back!.trimAscii.toString != s!"end {count}" then throw (IO.userError "pass footer")
  let mut passes : Array Pass := #[]
  let mut last := none
  for i in [:count] do
    let j := 1+9*i
    let engine :: fields := lines[j]!.trimAscii.toString.splitOn " " | throw (IO.userError "pass")
    if !(if legacy then engine == "pass" else
        (engine == "direct" || engine == "ntt") && (mode == "auto" || mode == engine)) then
      throw (IO.userError s!"wrong engine in pass {i}")
    let direct := engine == "direct"
    let some [index,prec,storage,active,start,done,chunks,reuse,ns,tables,session,launch,progress,pub] :=
      fields.mapM String.toNat? | throw (IO.userError "measurement fields")
    let limbs := (prec+31)/32
    let activeExpected := max (storage/2+1) limbs
    -- A Direct pass neither consumes nor replaces the prepared transform.
    -- A forced engine must match exactly. Automatic can use a transform
    -- on a policy-eligible width if the cooperative plan does not fit.
    let warm := some (storage,active) == last
    let reused := !direct && warm
    if direct && (active > 4096 || active < 129 ||
        (mode == "auto" && !ColumnRouting.direct .newton active period (!warm))) then
      throw (IO.userError s!"ineligible direct pass {i}")
    if index != i || prec == 0 || prec > bits + 128 || Schedule.capacity limbs != some storage ||
        active != activeExpected || start != 0 || done != period || chunks != (period+1023)/1024 ||
        reuse != (if reused then 1 else 0) || launch == 0 ||
        tables+session+launch+progress+pub > ns then
      throw (IO.userError s!"inconsistent pass {i} in {file}")
    let point (offset : ℕ) : IO Parameter := do
      let x ← scalar width lines[j+offset]!
      let y ← scalar width lines[j+offset+1]!
      pure (⟨x,y⟩ : Parameter)
    passes := passes.push ⟨prec,active,← point 1,← point 3,← point 5,
      ⟨← hdr lines[j+7]!,← hdr lines[j+8]!⟩,ns,tables,launch,direct⟩
    if !direct then last := some (storage,active)
  return passes

-- Native timing and the instrumented pass file are different runs. Use
-- whole verified solves as the budget, borrowing *only* a suffix estimate
-- from the pass file. A separate sensitivity row discounts it by 25%.
structure Times where
  lo : ℕ
  mid : ℕ
  hi : ℕ
  deriving Repr

def summary (xs : Array ℕ) : IO Times := do
  if xs.size != 4 || xs.contains 0 then throw (IO.userError "need warmup + three timed samples")
  let ys := (xs.extract 1 4).qsort (· < ·)
  return ⟨ys[0]!,ys[1]!,ys[2]!⟩

structure Budget where
  gpu : Times
  check : Times
  mt : Times
  st : Times
  deriving Repr

def field (row name : String) : IO ℕ := do
  let [_,r] := row.splitOn (" " ++ name ++ "=") | throw (IO.userError s!"expected {name}")
  let some n := (r.splitOn " ").head!.toNat? | throw (IO.userError s!"invalid {name}")
  return n

def timings (path : String) (period goal : ℕ) : IO Budget := do
  let mut verify := #[]
  let mut gpu := #[]
  let mut mt := #[]
  let mut st := #[]
  let key := s!" period={period} bits={goal} "
  for line in ← IO.FS.lines path do
    let row := line.trimAscii.toString
    if row.contains ("Newton disk check" ++ key) then
      if (← field row "verified") != 1 || (← field row "recovery") != 0 ||
          verify.size != gpu.size then throw (IO.userError "unexpected GPU verification")
      verify := verify.push (1000 * (← field row "elapsed_us"))
    if row.contains ("Refinement" ++ key) then
      if (← field row "success") != 1 then throw (IO.userError "failed solve")
      let total := 1000 * (← field row "total_us")
      let fee := 1000 * (← field row "additional_check_us")
      match ← field row "backend" with
      | 0 =>
        if fee != 0 || verify.size != gpu.size + 1 || verify.back! ≥ total then
          throw (IO.userError "unpaired GPU solve")
        gpu := gpu.push total
      | 1 =>
        if fee == 0 || fee ≥ total then throw (IO.userError "MT certification")
        mt := mt.push total
      | 2 =>
        if fee == 0 || fee ≥ total then throw (IO.userError "ST certification")
        st := st.push total
      | _ => throw (IO.userError "backend")
  return ⟨← summary gpu, ← summary verify, ← summary mt, ← summary st⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.RootTrace
