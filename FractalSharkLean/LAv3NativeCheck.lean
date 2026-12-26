import FractalSharkProofs.ReferenceOrbit.LAv3ViewChecks
import FractalSharkProofs.ReferenceOrbit.LAv3Promotion
import FractalSharkProofs.ReferenceOrbit.LAv3Memory
import FractalSharkProofs.ReferenceOrbit.LAv3Warp
import FractalSharkProofs.ReferenceOrbit.LAv3SIMT

/-! Optional adaptive traversal comparison and View 5 regression on Win64 Bits32 Store2 caches. No files
are created. Integer coordinates are multiples of 2^-384. Representable native fields
are decoded exactly. Run lake exe la-v3-check with optional .met paths.
Use --memory for global access and Stage 0 fusion comparisons.
Use --locality all all [View5.met ...] for the profile-informed model.
Use --simt SHARD SHARDS View5.met for the default-limit HDR32 warp sample.
Combine all numeric output files with --simt-summary FILE ... .
Use --promotion for paired schedule and screen checks. Use --returns before the paths for the original full-period diagnostic. The simulated arithmetic uses separate rounded products. -/
open FractalSharkProofs.ReferenceOrbit.LAv3.Views

namespace Native

def requireData (b : Bool) (msg : String) : IO Unit := unless b do throw (IO.userError msg)

def word (b : ByteArray) (i n : Nat) : Nat := Id.run do
  let mut x := 0
  for k in [:n] do x := x + b[i+k]!.toNat * 256^k
  return x

def signed (n bits : Nat) : Int := if n ≥ 2^(bits-1) then (n:Int)-2^bits else n

def scalar (v width : Nat) (e : Int) : IO Int := do
  let f : Nat := if width == 4 then 23 else 52
  let bias : Nat := if width == 4 then 127 else 1023
  let m := v % 2^f
  let k := v / 2^f % (2*bias+2)
  if k == 0 && m == 0 then return 0
  requireData (k > 0 && k ≤ 2*bias) "unsupported mantissa"
  let shift := 384+e+(k:Int)-bias-f
  requireData (shift ≥ 0 && shift < 1024) "outside fixed point range"
  return (if v ≥ 2^(width*8-1) then -1 else 1) * (2^f+m:Int)*2^shift.toNat

def hdr (b : ByteArray) (i w : Nat) : IO Int :=
  scalar (word b i w) w (signed (word b (i+w) 4) 32)

def point (b : ByteArray) (i w : Nat) : IO Point := do
  let e := signed (word b (i+2*w) 4) 32
  return ⟨← scalar (word b i w) w e,← scalar (word b (i+w) w) w e⟩

def metadata (lines : List String) (label : String) : IO Point := do
  let some line := lines.find? (·.startsWith (label ++ ":")) | throw (IO.userError label)
  let nums ← ((line.splitOn "0x").drop 1).mapM fun part => do
    let mut n := 0
    for c in part.toList do
      if c == ' ' then break
      let some digit := "0123456789abcdef".toList.idxOf? c | throw (IO.userError label)
      n := 16*n+digit
    pure n
  match nums with
  | [x,y,e] => return ⟨← scalar x 8 (signed e 64), ← scalar y 8 (signed e 64)⟩
  | [x,e] => return ⟨← scalar x 8 (signed e 64),0⟩
  | _ => throw (IO.userError label)

def zero : Point := ⟨0,0⟩
instance : Inhabited Point := ⟨zero⟩
def sub (a b : Point) : Point := ⟨a.x-b.x,a.y-b.y⟩

-- Independent high precision recurrence. Every coordinate truncation
-- has magnitude below two units. Keep the reference separate from HDR.
def shadow : Array Point := Id.run do
  let c := anchor view5
  let mut z := zero
  let mut s := #[z]
  for _ in [:half] do
    z := (z.mul z).add c
    s := s.push z
  return s

structure Row where
  start : Nat
  len : Nat
  fallback : Nat
  a : Point
  b : Point
  p : Int
  q : Int
  deriving Inhabited

structure Data where
  prec : Nat
  ref : Array Point
  rows : Array (Array Row)
  intercept : Point
  slope : Point
  inverse : Point
  radius : Int
  threshold : Int

-- Reject captures from another center even when the first HDR entry
-- rounds to the same value (notably Views 5 and 28). The saved decimal
-- is much finer than the replay grid required for the view.
def coordinate (lines : List String) (label : String) : IO Int := do
  let some line := lines.find? (·.startsWith (label ++ ": ")) | throw (IO.userError label)
  let [_,value] := line.splitOn ": " | throw (IO.userError label)
  let [mantissa,e] := value.splitOn "e" | throw (IO.userError label)
  let [a,b] := mantissa.splitOn "." | throw (IO.userError label)
  let some digits := (a++b).toInt? | throw (IO.userError label)
  let some exponent := (e.replace "+" "").toInt? | throw (IO.userError label)
  let shift := exponent - b.length
  requireData (shift.natAbs ≤ 10000) "invalid coordinate exponent"
  return digits*unit*10^shift.toNat/10^(-shift).toNat

def headerNat (lines : List String) (label : String) : IO Nat := do
  let some line := lines.find? (·.startsWith (label ++ ": ")) | throw (IO.userError label)
  let some n := (line.drop (label.length+2)).toString.toNat? | throw (IO.userError label)
  return n

-- The renderer owns cache invalidation. Discard its first line before any
-- field lookup and check the representation used by this offline decoder.
-- Return the sample count, mantissa width in bytes and named fields.
private def orbitHeader : List String → Option (Nat × Nat × List String)
  | _ :: count :: "uint32_t" :: scalarType :: "PerturbExtras::Disable" :: fields => do
    let size ← count.toNat?
    guard (size > 1)
    let w ← match scalarType with
      | "HDRFloat<float>" => some 4
      | "HDRFloat<double>" => some 8
      | _ => none
    return (size, w, fields)
  | _ => none

#guard orbitHeader ["ignored", "2", "uint32_t", "HDRFloat<float>", "PerturbExtras::Disable"] ==
  some (2, 4, [])
#guard orbitHeader ["other", "2", "uint32_t", "HDRFloat<double>", "PerturbExtras::Disable"] ==
  some (2, 8, [])
#guard (orbitHeader ["short", "2", "uint32_t"]).isNone
#guard (orbitHeader ["ignored", "2", "uint64_t", "HDRFloat<float>", "PerturbExtras::Disable"]).isNone

def readFor (file : System.FilePath) (v : View) : IO Data := do
  let header := (← IO.FS.readFile file).replace "\r" "" |>.splitOn "\n"
  let some (size, w, lines) := orbitHeader header |
    throw (IO.userError "expected uncompressed HDR data with 32-bit indices")
  let levels ← headerNat lines "LAStageCount"
  let useAT := lines.contains "UseAT(bool): 1"
  requireData (levels > 0 && lines.contains "IsValid(bool): 1" &&
    (useAT || lines.contains "UseAT(bool): 0") &&
    (!useAT || lines.contains s!"StepLength: {size-1}"))
    "expected valid LA stages with AT disabled or a full-period transform"
  let center : Point := ⟨← coordinate lines "HighPrecisionReal",← coordinate lines "HighPrecisionImaginary"⟩
  let width := max (v.ux-v.lx) (v.uy-v.ly)*unit/v.den
  requireData ((sub center (anchor v)).cheb*108000 ≤ width) "wrong reference center"
  let raw ← IO.FS.readBinFile (file.withExtension "FullOrbit")
  let la ← IO.FS.readBinFile (file.withExtension "LAs")
  let stages ← IO.FS.readBinFile (file.withExtension "LAStages")
  let stride := 13*w+8
  requireData (raw.size == size*4*w && la.size%stride == 0 &&
    stages.size == levels*(8+2*w)) "layout mismatch"
  if v.id == 5 then
    requireData (size == half+1 && la.size == 4900*stride && levels == 5 && useAT) "View 5 fixture"
  let mut ref := #[]
  for k in [:size] do
    let i := k*4*w
    let x ← hdr raw i w
    let y ← scalar (word raw (i+3*w) w) w (signed (word raw (i+2*w) 4) 32)
    ref := ref.push (⟨x,y⟩ : Point)
  requireData ((sub ref[1]! (anchor v)).upper < unit/2^20) "wrong anchor"
  let mut rows : Array (Array Row) := #[]
  let mut index := 0
  for level in [:levels] do
    let st := level*(8+2*w)
    let n := word stages (st+4) 4
    requireData (word stages st 4 == index && n > 0 && index+n < la.size/stride &&
      (v.id != 5 || n == #[4185,557,143,9,1][level]!)) "stage"
    let mut cut := 0
    let mut rs := #[]
    for slot in [:n+1] do
      let i := index*stride
      index := index+1
      let z ← point la i w
      requireData (cut < size && (sub z ref[cut]!).cheb == 0) "row reference"
      if slot == n then break
      let length := word la (i+13*w) 4
      let j := word la (i+13*w+4) 4
      let q ← hdr la (i+11*w) w
      if slot == 0 then requireData (q == (← hdr stages (st+8) w)) "stage gate"
      requireData (length > 0 && (if level == 0 then j == cut else
        j < rows[level-1]!.size && (rows[level-1]!)[j]!.start == cut)) "fallback"
      rs := rs.push (⟨cut,length,j,← point la (i+3*w) w,← point la (i+6*w) w,
        ← hdr la (i+9*w) w,q⟩ : Row)
      cut := cut+length
    requireData (cut+1 == size) "coverage"
    rows := rows.push rs
  requireData (index*stride == la.size) "extra rows"
  if !useAT then return ⟨if w == 4 then 24 else 53,ref,rows,zero,zero,zero,0,0⟩
  requireData ((rows.back!)[0]!.len == size-1 &&
    (sub (← metadata lines "ZCoeff") (rows.back!)[0]!.a).cheb == 0) "AT origin"
  return ⟨if w == 4 then 24 else 53,ref,rows,← metadata lines "RefC",
    ← metadata lines "CCoeff",← metadata lines "InvZCoeff",
    (← metadata lines "SqrEscapeRadius").x,(← metadata lines "ThresholdC").x⟩


def readData (file : System.FilePath) : IO Data := readFor file view5

-- Separate scalar rounding, ties to even, on the fixed-point grid.
def rnd (p : Nat) (n : Int) : Int :=
  let u : Int := 2^(n.natAbs.log2+1-p)
  let k := n/u
  if n%u*2 > u || (n%u*2 == u && k%2 == 1) then (k+1)*u else k*u

def castPoint (p : Nat) (z : Point) : Point := ⟨rnd p z.x,rnd p z.y⟩

def prod (p : Nat) (z t : Point) : Point :=
  let mul := fun a b : Int => rnd p (a*b)/unit
  castPoint p ⟨mul z.x t.x - mul z.y t.y,mul z.x t.y + mul z.y t.x⟩

structure Summary where
  coeff : Fine
  peak : Weights
  last : Weights
  gain : Int
  safe : Bool

def pMax := unit/2^105
def qMax := unit/2^145

def summarize (r : Int) : Summary := Id.run do
  let mut f : Fine := {}
  let mut last : Weights := ⟨8,0,0,0⟩
  let mut peak := last
  let mut gain := unit
  let mut safe := true
  for k in [1:half+1] do
    let z := shadow[k]!
    let a := f.a.upper
    let b := f.b.upper
    let m := z.upper + up (a*pMax+b*qMax)
    safe := safe && decide (m+r < 2*unit)
    gain := max gain a
    if k == half then break
    last := last.next (2*m+r) a b
    peak := peak.join last
    f := f.extend z
  return ⟨f,peak,last,gain,safe⟩

def cost (w : Weights) (p q : Int) :=
  power w.f + up (power w.u * up (p*p)) + up (power w.v * up (q*q))

-- Post-hoc residual against the independent affine map includes the
-- stored coefficients, reference, input conversion and arithmetic.
def check (s : Summary) (r x : Int) (d q out : Point) : Option Int := do
  let t := d.mul d
  let gamma := up ((2*d.upper+x)*x)+2
  let p := t.upper+gamma
  guard (p ≤ pMax && q.upper ≤ qMax && s.safe)
  guard (cost s.peak p q.upper + up (power s.gain*gamma) ≤ r)
  let ideal := ((shadow[half]!).add (s.coeff.a.mul t)).add (s.coeff.b.mul q)
  let y := cost s.last p q.upper + up (power s.coeff.a.upper*gamma) +
    (sub out ideal).upper + 4
  guard (y ≤ r)
  return y

-- Number of consecutive returns meeting the budget, with no reset
-- of the incoming error. Optionally use transformed coordinates.
def returns (data : Data) (s : Summary) (r : Int) (q : Point) (mode : Nat) : Nat := Id.run do
  let p := data.prec
  let mul := prod p
  let add := fun a b : Point => castPoint p (a.add b)
  let off := castPoint p q
  let c := add (mul data.slope off) data.intercept
  let row := (data.rows[4]!)[0]!
  let mut w := zero
  let mut d := zero
  let mut x := 0
  -- 0: AT gates only. 1: checked AT. 2: checked AT then gated LA.
  -- 3: checked AT then certificate-only LA. 4: direct LA throughout.
  let mut active := mode != 4
  for k in [:8] do
    active := active && decide (w.sq ≤ data.radius*unit && off.cheb ≤ data.threshold)
    if !active && mode < 2 then return k
    w := if active then add (mul w w) c else zero
    let t := mul d d
    if !active && mode == 2 && (t.cheb ≥ row.p || off.cheb ≥ row.q) then return k
    let next := if active then mul w data.inverse else
      add data.ref[half]! (add (mul row.a t) (mul row.b off))
    if next.sq ≥ 4*unit*unit then return k
    let some y := (if mode == 0 then some 0 else check s r x d q next) | return k
    d := next
    x := y
  return 8


-- Synthetic controls use the same cut positions in both formats.
-- These fixed partitions are not claims about native stage construction.
def partitioned (p : Nat) (center : Point) (n : Nat) (irregular : Bool) : Data := Id.run do
  let mut z := zero
  let mut ref := #[zero]
  for _ in [:n] do
    z := (z.mul z).add center
    ref := ref.push (castPoint p z)
  let mut rows := #[]
  let mut child := 1
  for len in [4,32,256,4096] do
    if len > n then break
    let mut level := #[]
    -- Every coarse cut is a child boundary. Displace interior cuts by
    -- up to one child without changing row counts or the mean length.
    let cut := fun i => if !irregular || i == 0 || i == n/len then i*(len/child)
      else i*(len/child) + ((i*2654435761+len*12345)%65537)%3 - 1
    let startAt := fun j => if child == 1 || j == n/child then j*child
      else ((rows.back! : Array Row)[j]!).start
    for i in [:n/len] do
      let start := startAt (cut i)
      let width := startAt (cut (i+1))-start
      let mut f : Fine := {}
      for k in [1:width] do f := f.extend ref[start+k]!
      level := level.push (⟨start,width,cut i,castPoint p f.a,castPoint p f.b,
        rnd p f.p,rnd p f.c⟩ : Row)
    rows := rows.push level
    child := len
  return ⟨p,ref,rows,zero,zero,zero,0,0⟩


def synthetic (p : Nat) (center : Point) (n : Nat) := partitioned p center n false

-- Variants share the same transition loop and differ only in how they
-- decide that a logical probe fails. Trace storage is diagnostic-only.
inductive Fast where
  | original | scheduled | reuse | ideal | rounded | exponent | compact
  deriving DecidableEq, Repr

structure Event where
  iteration : Nat
  cursor : Nat
  level : Nat
  slot : Nat
  dx : Int
  dy : Int
  reset : Bool
  deriving DecidableEq, Inhabited

open FractalSharkProofs.ReferenceOrbit.LAv3.Promotion

def hints (data : Data) : ByteArray := Id.run do
  let mut bytes := ByteArray.empty
  for row in data.rows[0]! do bytes := bytes.push (pack row.len row.p)
  return bytes

-- Squared magnitudes have denominator unit². For the rounded screen
-- allow a 1/1024 relative discrepancy in each measured square and
-- cheb(exact) ≤ (1024*cheb(prepared)+4 grid units)/1023.
-- The ideal variant charges only the latter allowance.
def screenRow (fast : Fast) (z d : Point) (md ms threshold : Int) : Bool :=
  if threshold ≤ 0 || md ≤ 0 || ms < md then false
  else if fast == .ideal then
    decide (2*((1024*threshold+4)*unit)^2 ≤ 1023^2*d.sq*(z.add d).sq &&
      d.sq ≤ (z.add d).sq)
  else if fast == .rounded then
    let lower := 1023*md * max 0 (2*1023*ms-1025*md)
    decide (2*(1024*(1024*threshold+4)*unit)^2 ≤ 1023^2*lower)
  else
    -- Floor log2 of each squared numerator vs ceil log2 of T.
    -- The extra 768 removes the two excess factors of unit.
    let upper := if threshold == 1 then 0 else (threshold-1).toNat.log2+1
    md.toNat.log2+ms.toNat.log2 ≥ 2*upper+768+6

-- Offline assertions for every suppressed preparation. They validate
-- the sufficient hypotheses on these samples, including grid truncation.
def auditScreen (fast : Fast) (z d : Point) (md ms threshold : Int) (t : Point) : Bool :=
  let u := z.twice.add d
  let exact := max |d.x*u.x-d.y*u.y| |d.x*u.y+d.y*u.x|
  let s := (z.add d).sq
  if fast == .ideal || fast == .rounded then
    decide (1023*exact ≤ (1024*t.cheb+4)*unit &&
      (fast == .ideal || (1023*md ≤ 1024*d.sq && 1024*d.sq ≤ 1025*md && 1023*ms ≤ 1024*s)))
  else
    let upper := power threshold
    decide (3*md ≤ 4*d.sq && 4*d.sq ≤ 5*md && 3*ms ≤ 4*s &&
      8*exact ≤ (16*t.cheb+upper)*unit)

-- A round groups contiguous field requests by issue site.
structure Fetch where
  site : Nat
  addr : Nat
  bytes : Nat
  deriving Inhabited

abbrev Round := Array Fetch

-- Work includes the escaping scalar attempt. 'first' marks scalar
-- rounds already paid at the first successful recovery.
structure Stats where
  trace : Array Round := #[]
  fused : Nat := 0
  audits : Nat := 0
  trials : Array (Nat × Bool) := #[]
  scalar : Nat := 0
  probes : Nat := 0
  jumps : Nat := 0
  magnitude : Nat := 0
  terminal : Nat := 0
  retries : Nat := 0
  recovered : Nat := 0
  promoted : Nat := 0
  screens : Nat := 0
  first : Option Nat := none
  trapped : Nat := 0
  extra : Nat := 0
  atSteps : Nat := 0
  alignment : Nat := 0
  prepared : Nat := 0
  reused : Nat := 0
  avoided : Nat := 0
  quick : Nat := 0
  bytes : Nat := 0
  bypass : Nat := 0
  armed : Nat := 0
  events : Array Event := #[]
  deriving Inhabited

inductive Policy where
  | baseline | retry | filter | longest | promote | trap | relaxed | budget | transformed
  deriving DecidableEq, Repr

-- Slot zero at every level is aligned after a reset. The screen only
-- suppresses attempts. The full row test still handles ambiguous cases.
def restart (data : Data) (q : Point) (sq : Int) (fuel : Nat) (policy : Policy) :
    Nat × Nat := Id.run do
  let top := data.rows.size
  if policy == .retry then return (top,0)
  if policy == .filter then
    let r := (data.rows[0]!)[0]!
    return (if sq < 2*r.p*unit && q.cheb < r.q then top else 0,1)
  for j in [:top] do
    let r := (data.rows[top-1-j]!)[0]!
    if r.len ≤ fuel && q.cheb < r.q && sq < 2*r.p*unit then return (top-j,j+1)
  return (0,top)

-- Rounded square magnitude in scalar units squared. The arithmetic
-- models separate products on a dyadic grid, without FTZ or overflow.
def measure (p : Nat) (z : Point) :=
  rnd p (rnd p (z.x*z.x) + rnd p (z.y*z.y))

-- Offline specialization of advance_sound for a proposed additional
-- short jump. Reconstruct the affine path at the exact dyadic input.
-- Charge the measured one-step defects (including reference errors)
-- and the actual rounded commit, with zero local entry error. This
-- deliberately replays the row and is not a proposed GPU evaluator.
def localBudget (data : Data) (row : Row) (d input center output : Point) : Bool := Id.run do
  let limit := unit / 2^(if data.prec == 24 then 24 else 48)
  let mut delta := d
  let mut y := data.ref[row.start]!.add d
  let mut e : Int := 0
  for j in [:row.len] do
    let z := data.ref[row.start+j]!
    delta := ((if j == 0 then z.twice.add delta else z.twice).mul delta).add input
    let next := data.ref[row.start+j+1]!.add delta
    -- Floor division in Point.mul costs less than two grid units.
    let defect := (sub next (((y.mul y).add center).add input)).upper+2
    e := up ((2*y.upper+limit)*e)+defect
    if e > limit || next.upper+limit ≥ 2*unit then return false
    y := next
  return e+(sub output y).upper ≤ limit

-- Retain a single next-parent slot on descent. A deeper rejection
-- overwrites it. No reverse index or per-reference array is needed.
def traverse (data : Data) (center input : Point) (cap : Nat) (policy : Policy)
    (fast : Fast) (packed : ByteArray) (record : Bool) (memory : Bool := false) (merged : Array Bool := #[])
    (train : Bool := false) (minimum : Nat := 1) :
    Option (Nat × Stats) := Id.run do
  let p := data.prec
  let q := castPoint p input
  let mul := prod p
  let add := fun a b : Point => castPoint p (a.add b)
  let top := data.rows.size
  let last := data.ref.size-1
  let promote := [.promote,.trap,.relaxed,.budget,.transformed].contains policy
  let mut stats : Stats := {}
  -- An exact parameter tile at an exact zero entry (period_two).
  if [.trap,.relaxed,.budget].contains policy &&
      ((center.add input).add ⟨unit,0⟩).sq * 4096 ≤ unit*unit then
    return some (cap,{stats with trapped := 1})
  let mut count := 0
  let mut cursor := 0
  let mut d := zero
  let eligible := data.radius > 0 && q.cheb ≤ data.threshold
  let c := if eligible then add (mul data.slope q) data.intercept else zero
  if eligible then
    let mut w := zero
    for _ in [:cap/last] do
      if measure p w > data.radius*unit then break
      let trial := add (mul w w) c
      if measure p (mul trial data.inverse) ≥ 4*unit*unit then break
      w := trial
      count := count+last
      stats := {stats with atSteps := stats.atSteps+1}
    d := mul w data.inverse
  let mut level := top
  let mut slot := 0
  let mut parent := 0
  let mut sibling := 0
  let scheduled := fast != .original
  let cache := scheduled && fast != .scheduled
  let screening := cache && fast != .reuse
  let w := if p == 24 then 4 else 8
  let stride := 13*w+8
  let mut bases := #[]
  let mut base := 0
  for stage in data.rows do
    bases := bases.push base
    base := base+(stage.size+1)*stride
  let mut trace : Array Round := #[]
  let mut enter := true
  let mut events : Array Event := #[]
  let mut dueAt := last
  let mut ready : Option Point := none
  let mut retrying := false
  let mut promoting := false
  for _ in [:(cap+1)*(top+1)] do
    if count ≥ cap then return some (count,{stats with events, trace})
    let mut reset := false
    let mut mag := false
    let mut sq : Int := 0
    let mut deltaSq : Int := 0
    let oldLevel := level
    let oldSlot := slot
    if level == 0 then
      let z := data.ref[cursor]!
      if memory then
        let a := 2^32+cursor*4*w
        let r : Round := if enter then #[⟨0,a,4*w⟩] else #[]
        trace := trace.push (r.push ⟨1,a+4*w,4*w⟩)
      let next := add (mul d (add z.twice d)) q
      cursor := cursor+1
      let value := add data.ref[cursor]! next
      sq := measure p value
      stats := {stats with scalar := stats.scalar+1}
      if sq ≥ 4*unit*unit then return some (count,{stats with events, trace})
      count := count+1
      deltaSq := measure p next
      mag := sq < deltaSq
      reset := mag || cursor == last
      d := if reset then value else next
      slot := cursor
    else
      let rows := data.rows[level-1]!
      if slot ≥ rows.size then return none
      let row := rows[slot]!
      if row.start != cursor || row.len == 0 then return none
      let z := data.ref[cursor]!
      let t := match ready with
        | some previous => previous
        | none => mul d (add z.twice d)
      stats := {stats with
        probes := stats.probes+1
        prepared := stats.prepared + (if ready.isNone then 1 else 0)
        reused := stats.reused + (if ready.isSome then 1 else 0)}
      let gate := q.cheb < rows[0]!.q && q.cheb < row.q && t.cheb < row.p
      -- D isolates the ideal short-row omission screen. Any added jump
      -- is exploratory: a rounded endpoint charge is still required.
      let candidate := (policy == .relaxed || policy == .budget) && !gate && row.len ≤ 4 &&
        2*(t.cheb+q.cheb) ≤ unit / 2^(if p == 24 then 18 else 30) &&
        (List.range (row.len-1)).all (fun k => data.ref[cursor+k+1]!.sq < 4*unit*unit)
      let relaxed := candidate && (policy == .relaxed || Id.run do
        let next := add (mul row.a t) (mul row.b q)
        let value := add data.ref[cursor+row.len]! next
        let out := if value.cheb < next.cheb || cursor+row.len == last then value
                   else data.ref[cursor+row.len]!.add next
        return localBudget data row d input center out)
      let eligibleRow := row.len ≤ cap-count && (gate || relaxed)
      let combined := level == 1 && merged[slot]?.getD false
      -- Optimistic pricing excludes the offline certification oracle.
      let accepted := eligibleRow && (Id.run do
        let trial := add (mul row.a t) (mul row.b q)
        return decide (measure p (add data.ref[cursor+row.len]! trial) < 4*unit*unit)) &&
        (!combined || Id.run do
          let next := add (mul row.a t) (mul row.b q)
          let endRef := data.ref[cursor+row.len]!
          let value := add endRef next
          let out := if value.cheb < next.cheb || cursor+row.len == last then value
                     else endRef.add next
          return localBudget data row d input center out)
      if train && combined then stats := {stats with trials := stats.trials.push (slot,accepted)}
      if combined && eligibleRow then
        stats := {stats with audits := stats.audits+1, fused := stats.fused+accepted.toNat}
      if memory then
        let a := bases[level-1]!+slot*stride
        let mut r : Round := #[]
        if enter then
          r := r.push ⟨2,2^33+(level-1)*(8+2*w),8+2*w⟩
          -- LAThresholdC is already included in the stage descriptor.
        if q.cheb < rows[0]!.q then r := r.push ⟨4,a+11*w,2*w+4⟩
        if row.len ≤ cap-count && q.cheb < rows[0]!.q && q.cheb < row.q then
          if ready.isNone then r := r.push ⟨5,a,3*w⟩
          r := r.push ⟨6,a+9*w,2*w⟩
        if eligibleRow then
          r := r.push ⟨7,a+3*w,6*w⟩
          r := r.push ⟨8,a+stride,3*w⟩
        if !accepted && q.cheb < rows[0]!.q then r := r.push ⟨9,a+13*w+4,4⟩
        trace := trace.push r
      if !accepted then
        enter := true
        if cache && level > 1 then
          if !memory || (row.len ≤ cap-count && q.cheb < rows[0]!.q && q.cheb < row.q) then
            ready := some t
        else ready := none
        if scheduled then
          dueAt := cursor+row.len
          stats := {stats with armed := stats.armed+1}
        parent := level
        sibling := slot+1
        level := level-1
        slot := row.fallback
        promoting := false
        continue
      let next := add (mul row.a t) (mul row.b q)
      cursor := cursor+row.len
      count := count+row.len
      slot := slot+1
      let value := add data.ref[cursor]! next
      mag := value.cheb < next.cheb
      reset := mag || cursor == last
      d := if reset then value else next
      stats := {stats with
        jumps := stats.jumps+1,
        recovered := stats.recovered + (if retrying then 1 else 0),
        promoted := stats.promoted + (if promoting then 1 else 0),
        extra := stats.extra + (if gate then 0 else 1),
        first := if retrying || promoting || !gate then stats.first.orElse (fun _ => some stats.scalar)
                 else stats.first}
      retrying := false
      promoting := false
      if reset then sq := measure p d
    ready := none
    enter := reset && level == 0
    if record then
      events := events.push ⟨count,if reset then 0 else cursor,oldLevel,oldSlot,d.x,d.y,reset⟩
    if reset then
      dueAt := last
      stats := {stats with
        magnitude := stats.magnitude+(if mag then 1 else 0),
        terminal := stats.terminal+(if mag then 0 else 1)}
      cursor := 0
      slot := 0
      parent := 0
      -- Re-encode a live reset state, never call fresh initialization.
      -- One positive-length return per attempt, then resume at the top.
      if policy == .transformed && eligible && last ≤ cap-count then
        let w := mul (data.rows[top-1]!)[0]!.a d
        stats := {stats with screens := stats.screens+1}
        let trial := mul (add (mul w w) c) data.inverse
        if measure p w ≤ data.radius*unit && measure p trial < 4*unit*unit then
          d := trial
          count := count+last
          level := top
          stats := {stats with
            first := stats.first.orElse (fun _ => some stats.scalar)
            atSteps := stats.atSteps+1}
          continue
      if count < cap && policy != .baseline && (level == 0 || (promote && level < top)) then
        let (l,tests) := restart data q sq (cap-count) policy
        stats := {stats with screens := stats.screens+tests}
        if memory then
          for j in [:tests] do
            trace := trace.push #[⟨10,bases[top-1-j]!+9*w,4*w+4⟩]
        if l > level then
          enter := true
          if level == 0 then
            stats := {stats with retries := stats.retries+1}
            retrying := true
          else promoting := true
          level := l
    else if promote && parent == level+1 then
      -- The terminal cut is handled by reset above. Schedule from
      -- the rejected length, even if a deeper rejection replaces it.
      let rows := data.rows[parent-1]!
      if memory && !scheduled && sibling < rows.size then
        trace := trace.push #[⟨11,bases[parent-1]!+sibling*stride+13*w+4,4⟩]
      if !scheduled then stats := {stats with alignment := stats.alignment+1}
      let hit := if scheduled then cursor == dueAt
                 else sibling < rows.size && rows[sibling]!.fallback == slot
      if hit && minimum > 1 && count < cap then
        -- A short sibling may be bypassed only at its aligned start.
        -- Continue in the child and arm the following sibling.
        let len := rows[sibling]!.len
        if memory then trace := trace.push #[⟨11,bases[parent-1]!+sibling*stride+13*w,4⟩]
        if len < minimum then
          dueAt := cursor+len
          sibling := sibling+1
          continue
      if hit then
        if screening && level == 0 && count < cap then
          let compact := fast == .compact
          let byte := if compact then packed[sibling]! else 0
          let coded := span byte != 0
          let threshold := if coded then bound byte else rows[sibling]!.p
          stats := {stats with
            quick := stats.quick+1
            bytes := stats.bytes+(if compact then 1 else 0)}
          if memory then
            if compact then trace := trace.push #[⟨12,2^34+sibling,1⟩]
            if !coded then trace := trace.push #[⟨13,bases[parent-1]!+sibling*stride+9*w,4*w+4⟩]
          if screenRow fast data.ref[cursor]! d deltaSq sq threshold then
            let len := if coded then span byte else rows[sibling]!.len
            -- Validation only. These reads and the reference evaluation
            -- are excluded from the modeled fast path.
            let row := rows[sibling]!
            let z := data.ref[cursor]!
            let original := mul d (add z.twice d)
            if row.start != cursor || row.fallback != cursor || len != row.len ||
                row.p > threshold || original.cheb < threshold ||
                !auditScreen fast z d deltaSq sq threshold original then return none
            -- Fuse the promotion and its guaranteed rejection.
            dueAt := cursor+len
            sibling := sibling+1
            stats := {stats with
              probes := stats.probes+1
              avoided := stats.avoided+1
              armed := stats.armed+1
              bypass := stats.bypass+(if coded then 1 else 0)}
            continue
        enter := true
        level := parent
        slot := sibling
        parent := 0
        promoting := true
  return none

-- Independent direct recurrence at the same dyadic parameter. This
-- comparison detects disagreements but has no certified rounding bound.
def direct384 (c : Point) (cap : Nat) : Nat := Id.run do
  let mut z := zero
  for k in [:cap] do
    z := (z.mul z).add c
    if z.sq ≥ 4*unit*unit then return k
  return cap



-- Boundary tests use zero, exact cancellation, equality, rebase at
-- the terminal cut, and a cap inside the last child. Force stage zero
-- to reject so that the scheduled raw boundaries are exercised.
def edgeCases : IO Unit := do
  for p in [24,53] do
    let center : Point := ⟨-unit,0⟩
    let data := synthetic p center 32
    let fine := (data.rows[0]!).map fun r => {r with p := 0}
    let sample := {data with rows := #[fine]}
    let packed := hints sample
    for fast in [Fast.ideal,.rounded,.exponent,.compact] do
      requireData (!screenRow fast zero zero 0 0 unit) "zero input"
      let a : Point := ⟨unit,0⟩
      requireData (!screenRow fast center a.twice (4*unit*unit) (unit*unit) unit) "cancellation"
      requireData (!screenRow fast zero a (unit*unit) (unit*unit) unit) "ambiguous equality"
      requireData (screenRow fast zero a (unit*unit) (unit*unit) (unit/16)) "positive rejection"
    for cap in [0,3,4,5,31,32,33,67] do
      let some (k,t) := traverse sample center zero cap .promote .original packed true |
        throw (IO.userError "reference edge traversal")
      requireData (k == cap && t.scalar == cap && t.terminal == cap/32) "terminal reset"
      for fast in [Fast.scheduled,.reuse,.ideal,.rounded,.exponent,.compact] do
        let some (n,s) := traverse sample center zero cap .promote fast packed true |
          throw (IO.userError "scheduled edge traversal")
        requireData (n == k && s.events == t.events && s.probes == t.probes) "truncated traversal"

-- Paired runs use the existing 32-lane workloads. Keep only one reference
-- trace per lane. Work profiles vary preparation and memory costs in
-- sixteenths of a scalar round. The middle split preserves 1+3=4.
def comparePromotion (name : String) (data : Data) (center : Point)
    (offsets : Array Point) (cap : Nat) : IO Unit := do
  let packed := hints data
  let mut encoded := 0
  for i in [:packed.size] do
    let row := (data.rows[0]!)[i]!
    let b := packed[i]!
    if span b != 0 then
      requireData (span b == row.len && row.p ≤ bound b) "unsound byte"
      encoded := encoded+1
  IO.println s!"{name} p={data.prec} bytes={packed.size} encoded={encoded}"
  let mut gold : Array (Nat × Stats) := #[]
  for (policy,fast) in [(Policy.baseline,Fast.original),(.promote,.original),
      (.promote,.scheduled),(.promote,.reuse),(.promote,.ideal),(.promote,.rounded),
      (.promote,.exponent),(.promote,.compact)] do
    let mut sums := Array.replicate 13 (0 : Nat)
    let mut peak := sums
    let mut legacyTests := 0
    for i in [:offsets.size] do
      let some (n,s) := traverse data center offsets[i]! cap policy fast packed true |
        throw (IO.userError s!"{name} {repr fast} lane {i}: invalid schedule or arithmetic assumption")
      requireData (s.probes == s.prepared+s.reused+s.avoided) "probe accounting"
      if policy == .promote then
        if fast == .original then gold := gold.push (n,s)
        else
          let (k,t) := gold[i]!
          requireData (n == k && s.events == t.events && s.probes == t.probes &&
            s.scalar == t.scalar && s.promoted == t.promoted && s.atSteps == t.atSteps)
            s!"{name} {repr fast} lane {i}: changed trajectory"
      legacyTests := max legacyTests (s.alignment+s.screens)
      let counts := #[s.scalar,s.jumps+s.atSteps,s.probes,s.probes-s.bypass,s.prepared,
        s.reused,s.avoided,s.bytes,s.alignment,s.armed,s.quick,s.screens,s.promoted]
      for j in [:counts.size] do
        sums := sums.modify j (·+counts[j]!)
        peak := peak.modify j (max counts[j]!)
    let old := 16*(peak[0]!+peak[1]!)+4*peak[2]!+legacyTests
    -- A scheduled stop replaces the normal end check. Charge for arming
    -- it. Exact and rounded screens use products, unlike exponent screens.
    let testCost := if fast == .ideal || fast == .rounded then 4 else 1
    let shared := 16*(peak[0]!+peak[1]!)+peak[8]!+peak[9]!+peak[11]!+testCost*peak[10]!
    let work := fun load prep byte : Nat =>
      shared + load*peak[3]! + prep*peak[4]! + byte*peak[7]!
    IO.println s!"{repr policy}/{repr fast} {sums} old={old} split={work 1 3 1} memory={work 3 1 1} compute={work 1 6 1}"

-- One group of 32 samples. Maxima are warp-round proxies, not clocks.
def compare (name : String) (data : Data) (center : Point) (offsets : Array Point)
    (cap : Nat) : IO Unit := do
  let reference := offsets.map (fun q => direct384 (center.add q) cap)
  let mut baseline := #[]
  for policy in [Policy.baseline,.retry,.filter,.longest,.promote,.trap,.relaxed,.budget,.transformed] do
    let mut sums := Array.replicate 17 (0 : Nat)
    let mut worst := 0
    let mut maxProbe := 0
    let mut maxEval := 0
    let mut maxTests := 0
    let mut unavoidable := 0
    for lane in [:offsets.size] do
      let some (n,r) := traverse data center offsets[lane]! cap policy .original ByteArray.empty false |
        throw (IO.userError "unaligned traversal or exhausted progress bound")
      if policy == .baseline then baseline := baseline.push n
      let counts := #[r.scalar,r.probes,r.jumps,r.magnitude,r.terminal,r.retries,
        r.recovered,r.promoted,r.screens,r.trapped,r.extra,
        if n != baseline[lane]! then 1 else 0,if n < cap then 1 else 0,
        if r.first.isSome then 1 else 0,
        if n != reference[lane]! then 1 else 0,r.atSteps,r.alignment]
      maxProbe := max maxProbe r.probes
      maxEval := max maxEval (r.jumps+r.atSteps)
      maxTests := max maxTests (r.screens+r.alignment+
        (if [.trap,.relaxed,.budget].contains policy then 1 else 0)+
        (if policy == .relaxed || policy == .budget then r.probes else 0))
      for j in [:counts.size] do sums := sums.modify j (·+counts[j]!)
      worst := max worst r.scalar
      unavoidable := max unavoidable (r.first.getD r.scalar)
    -- Sensitivity model in sixteenths of a scalar round: full cost
    -- for an evaluation, quarter cost for a probe, 1/16 for a screen.
    let work := 16*(worst+maxEval)+4*maxProbe+maxTests
    IO.println s!"{name} p={data.prec} {repr policy} {sums} maxPT={worst} prefix={unavoidable} work16={work}"

def grid (pitch : Int) (shift : Int := 0) : Array Point :=
  ((List.range 32).map fun i => (⟨shift+((i%8:Int)-4)*pitch,(2-(i/8:Int))*pitch⟩ : Point)).toArray

-- One synchronous round per lane transition or auxiliary test. Within
-- a site coalesce 32-byte sectors, then update a direct-mapped 32 KiB
-- cache in site and lane order. All profiles include global hit latency.
def price (lanes : Array (Array Round)) : Array Nat := Id.run do
  let mut tags := Array.replicate 1024 0
  let mut groups := 0
  let mut sectors := 0
  let mut misses := 0
  let mut cold := 0
  let mut dep := 0
  let mut work := 0
  let mut requests := 0
  let mut sequential := 0
  let mut seqSectors := 0
  let mut sites : Array (Array Nat) := Array.replicate 14 #[]
  for i in [:lanes.foldl (fun n lane => max n lane.size) 0] do
    for lane in lanes do
      if h : i < lane.size then
        for f in lane[i] do
          requests := requests+1
          for k in [f.addr/32:(f.addr+f.bytes+31)/32] do
            sites := sites.modify f.site fun a => if a.contains k then a else a.push k
    for j in [:sites.size] do
      let xs := sites[j]!
      if xs.isEmpty then continue
      groups := groups+1
      sectors := sectors+xs.size
      -- Dependent descriptor, gate, fallback and promotion decisions.
      if [2,4,6,9,10,11,12,13].contains j then dep := dep+1
      if [1,4,5,7,10,11,12,13].contains j then work := work+1
      if j == 1 then
        sequential := sequential+1
        seqSectors := seqSectors+xs.size
      let prior := misses
      for k in xs do
        if tags[k%1024]! != k+1 then
          misses := misses+1
          tags := tags.set! (k%1024) (k+1)
      if misses > prior then cold := cold+1
      sites := sites.set! j #[]
  -- Base prices per issued group, extra sector, dependency. Hits
  -- cost a quarter. Sequential profile discounts PT successor reads.
  let score := FractalSharkProofs.ReferenceOrbit.LAv3.Memory.cost work groups sectors dep
  return #[requests,groups,sectors,dep,work,cold,misses,score,
    score-9*(groups-cold)-3*(sectors-misses),score-6*sequential-2*seqSectors]

-- Exercise the actual coalescer and hit discount with the same
-- 32 byte-sized requests, then force a second visit to each sector.
def memoryEdges : IO Unit := do
  for spacing in [0,32] do
    let lanes := (Array.range 32).map fun lane =>
      let r : Round := #[⟨12,lane*spacing,1⟩]
      #[r,r]
    let xs := price lanes
    let n := if spacing == 0 then 1 else 32
    requireData (xs[0]! == 64 && xs[1]! == 2 && xs[2]! == 2*n && xs[5]! == 1 &&
      xs[6]! == n && xs[7]! == 2*(21+4*n) && xs[8]! == xs[7]!-9-3*n) "sector pricing"

-- Replace consecutive Stage 0 rows only inside one parent. Leave the
-- first offset gate unchanged. Rebuild from the stored orbit so every
-- internal junction participates in the gate and coefficient recurrence.
def rebuild (data : Data) (width : Nat) (chosen : Array Nat := #[]) : Data × Array Bool := Id.run do
  if width == 1 || data.rows.size < 2 then return (data,#[])
  let old := data.rows[0]!
  let mut fine := #[]
  let mut flags := #[]
  let mut parents := #[]
  for parent in data.rows[1]! do
    parents := parents.push {parent with fallback := fine.size}
    let mut i := parent.fallback
    let stop := parent.start+parent.len
    for _ in [:parent.len] do
      if i ≥ old.size || old[i]!.start ≥ stop then break
      let r := old[i]!
      let mut j := i+1
      let span := chosen[i]?.getD width
      for _ in [1:span] do
        if i == 0 || j ≥ old.size || old[j]!.start ≥ stop then break
        j := j+1
      let len := old[j-1]!.start+old[j-1]!.len-r.start
      flags := flags.push (decide (j > i+1))
      if j == i+1 then fine := fine.push r
      else
        let mut f : Fine := {}
        for k in [1:len] do f := f.extend data.ref[r.start+k]!
        let p := data.prec
        fine := fine.push {r with
          len, a := castPoint p f.a, b := castPoint p f.b, p := rnd p f.p, q := rnd p f.c}
      i := j
  return ({data with rows := (data.rows.set! 0 fine).set! 1 parents},flags)

-- Train on separate half-pixel offsets. Price a single at one nominal
-- accepted row per training lane. Credit only witnessed successful
-- replacements, charging failed trials for the scalar span. Unobserved
-- candidates tie singles and lose the tie. The predictor is additive,
-- unlike the subsequent full warp replay.
def selectWidths (data : Data) (center : Point) (inputs : Array Point) (cap : Nat)
    (simt : Bool := false) :
    IO (Array Nat) := do
  let old := data.rows[0]!
  let mut indices := Array.replicate data.ref.size 0
  for i in [:old.size] do indices := indices.set! old[i]!.start i
  let mut prices : Array Int := Array.replicate (5*data.ref.size) 0
  -- Charge gate, preparation and delivery at the new per-issue prices
  -- during training. Evaluation on complete warps remains independent.
  let single := if simt then 27+53+90 else FractalSharkProofs.ReferenceOrbit.LAv3.Memory.cost 3 5 5 2
  let scalar := if simt then FractalSharkProofs.ReferenceOrbit.LAv3.SIMT.ptPrice
    else FractalSharkProofs.ReferenceOrbit.LAv3.Memory.cost 1 1 1 0
  for w in [2,4] do
    let (table,flags) := rebuild data w
    let hintsTable := hints table
    for x in inputs do
      let some (_,s) := traverse table center x cap .promote .exponent hintsTable false false flags true |
        throw (IO.userError "training alignment")
      for (slot,ok) in s.trials do
        let row := (table.rows[0]!)[slot]!
        let key := 5*row.start+w
        -- A three-child tail in the four-way table is never a candidate.
        let count := (old.extract indices[row.start]!
          (indices[row.start]!+w)).foldl (fun n r => n+r.len) 0
        let startIdx := indices[row.start]!
        let valid := count == row.len && decide (startIdx + w ≤ old.size)
        let adjustment : Int := if ok then -(Int.ofNat ((w-1)*single)) else Int.ofNat (scalar*row.len+single)
        prices := prices.modify key (fun x => if valid then x + adjustment else x)
  let mut widths := Array.replicate old.size 1
  for parent in data.rows[1]! do
    let start := parent.fallback
    let mut costs := #[0]
    let mut cuts := #[0]
    for n in [1:parent.len+1] do
      if start+n > old.size || old[start+n-1]!.start ≥ parent.start+parent.len then break
      let mut best := costs[n-1]!+single*inputs.size
      let mut choice := 1
      for w in [2,4] do
        if w > n then continue
        let key := 5*old[start+n-w]!.start+w
        let price := (Int.ofNat (single*inputs.size*w)+prices[key]!).toNat
        let total := costs[n-w]!+price
        if total < best then
          best := total
          choice := w
      costs := costs.push best
      cuts := cuts.push choice
    let mut n := cuts.size-1
    for _ in [:n] do
      if n == 0 then break
      let w := cuts[n]!
      n := n-w
      widths := widths.set! (start+n) w
  return widths

def compareMemory (name : String) (data : Data) (center : Point)
    (offsets : Array Point) (cap : Nat) : IO Unit := do
  let reference := offsets.map fun x => direct384 (center.add x) cap
  let mut baseline := #[]
  let halfPitch := (offsets[1]!.x-offsets[0]!.x)/2
  let training := #[0,10,21,31].map fun i => offsets[i]!.add ⟨halfPitch,halfPitch⟩
  let chosen ← selectWidths data center training cap
  for width in [1,2,4,0] do
    let (table,flags) := rebuild data width (if width == 0 then chosen else #[])
    -- Verify every rebuilt cut and every parent fallback even when no
    -- test pixel reaches that parent.
    let fine := table.rows[0]!
    let mut cursor := 0
    for row in fine do
      requireData (row.start == cursor && row.fallback == cursor && row.len > 0) "bad cut"
      cursor := cursor+row.len
    requireData (cursor+1 == table.ref.size && fine.size ≤ data.rows[0]!.size) "row coverage"
    for r in table.rows[1]! do requireData (fine[r.fallback]!.start == r.start) "fallback"
    let packed := hints table
    let mut expected := #[]
    for (policy,fast) in [(Policy.baseline,Fast.original),(.promote,.exponent),(.promote,.compact)] do
      if width != 1 && fast == .compact then continue
      let mut lanes := #[]
      let mut sums := Array.replicate 7 0
      for i in [:offsets.size] do
        let some (n,s) := traverse table center offsets[i]! cap policy fast packed (width == 1) true flags |
          throw (IO.userError "invalid memory traversal")
        if width == 1 then
          if policy == .baseline then baseline := baseline.push n
          else if fast == .exponent then expected := expected.push (n,s.events)
          else requireData (expected[i]! == (n,s.events)) "hint changed traversal"
        lanes := lanes.push s.trace
        let counts := #[s.scalar,s.jumps,s.probes,s.audits,s.fused,(n != baseline[i]!).toNat,
          (n != reference[i]!).toNat]
        for k in [:counts.size] do sums := sums.modify k (·+counts[k]!)
      IO.println s!"{name} {data.prec} x{width} rows={table.rows[0]!.size} {repr fast} {sums} {price lanes}"

-- Replay fixed pixel sets under different warp shapes. Each tile has
-- eight warps. The alternate ordering interleaves x and y bits.
def pixelOrder (width : Nat) (i : Nat) : Nat :=
  if width == 0 then
    8*(i/64) + i%2 + 2*(i/4%2) + 4*(i/16%2) +
      32*(i/2%2 + 2*(i/8%2) + 4*(i/32%2))
  else
    let h := 32/width
    let warp := i/32
    (warp%h)*width+i%width+32*((warp/h)*h+i%32/width)

-- The center and seven other regions are fixed independently of the
-- measured traversal. A separate four-pixel training grid drives cuts.
def neighborhood (v : View) (tile : Nat) : Array Point :=
  let (x,y) := #[(528,536),(32,32),(1008,1016),(256,808),(800,264),
    (528,264),(256,536),(800,808)][tile]!
  let pitch := max (v.ux-v.lx) (v.uy-v.ly)*unit/(1080*v.den)
  (Array.range 256).map fun i =>
    ⟨((x+i%32 : Nat)-540 : Int)*pitch,(540-((y+i/32 : Nat) : Int))*pitch⟩

-- Each layout retains the same fields. A split layout moves reference,
-- coefficients and gate records to independent aligned allocations.
-- Address spaces here are tags, not allocation padding.
def address (f : Fetch) (w : Nat) (split : Bool) : Nat :=
  if !split || f.addr ≥ 2^32 then f.addr else
    let stride := 13*w+8
    let i := f.addr/stride
    let k := f.addr%stride
    if k < 3*w then i*3*w+k
    else if k < 9*w then 2^29+i*6*w+(k-3*w)
    else 2^30+i*(4*w+8)+(k-9*w)

-- Count separately issued component loads, including the four observed
-- scalar successor loads. Only PT gets the proposed 16-byte loads.
-- HDR64 scalar fields are modeled as two words per HDR real.
def chunks (f : Fetch) (w : Nat) (vector : Bool) : Nat :=
  if f.site ≤ 1 then (if vector then w/4 else 4)
  else if f.site == 2 then 4
  else if f.site == 4 then 3
  else if f.site == 9 || f.site == 11 || f.site == 12 then 1
  else if f.site == 10 || f.site == 13 then 5
  else f.bytes/w

-- A saved reference expires after one transition. A match is possible
-- only at the identical row address. The trace contains no mutable data.
def carryTrace (xs : Array Round) : Array Round := Id.run do
  let mut next := none
  let mut result := #[]
  for r in xs do
    let mut kept := #[]
    let mut following := none
    for f in r do
      if f.site != 5 || next != some f.addr then kept := kept.push f
      if f.site == 8 then following := some f.addr
      if f.site == 9 then following := none
    next := following
    result := result.push kept
  return result

-- Tally component requests at each issue site. Components can share
-- sectors between lanes, but not across different instructions.
def localityCost (traces : Array (Array Round)) (w width : Nat) (vector split : Bool) :
    Array Nat := Id.run do
  let mut cache := Array.replicate 1024 0
  let mut loads := 0
  let mut sectors := 0
  let mut misses := 0
  let mut deps := 0
  let mut work := 0
  let mut active := 0
  let mut issues := 0
  let mut rowFanout := 0
  let mut probes := 0
  let mut sites : Array (Array Nat) := Array.replicate 14 #[]
  let mut fields : Array Fetch := Array.replicate 14 default
  for warp in [:traces.size/32] do
    let lanes := (Array.range 32).map fun i => traces[pixelOrder width (32*warp+i)]!
    for k in [:lanes.foldl (fun n lane => max n lane.size) 0] do
      for lane in lanes do
        if h : k < lane.size then
          for f in lane[k] do
            let a := address f w split
            -- Repeated reset screens in a lane are distinct instructions.
            -- Coalesce only equal scan depths across the warp. Sites 14
            -- onward are additional instances of the site-10 load.
            while sites.size ≤ f.site do
              sites := sites.push #[]
              fields := fields.push default
            if sites[f.site]!.isEmpty then
              fields := fields.set! f.site (if f.site ≥ 14 then {f with site := 10} else f)
            sites := sites.modify f.site fun xs => if xs.contains a then xs else xs.push a
            if f.site == 1 || f.site == 4 then active := active+1
      for index in [:sites.size] do
        let xs := sites[index]!
        if xs.isEmpty then continue
        let f := fields[index]!
        let j := f.site
        if j == 4 then
          probes := probes+1
          rowFanout := rowFanout+xs.size
        if j == 1 || j == 4 then issues := issues+1
        -- Non-load instruction estimates. A full PT pass is 222+4,
        -- a prepared probe 24+48+8, and delivery 81+9. Preparation
        -- is attached to the gate even when the reference is carried.
        work := work + #[0,222,15,0,24,0,48,81,0,5,12,4,4,10][j]!
        if [2,4,6,9,10,11,12,13].contains j then deps := deps+1
        let n := chunks f w vector
        loads := loads+n
        for part in [:n] do
          let mut seen := #[]
          for a in xs do
            let step := if j ≤ 1 && vector then 16 else if j == 2 && part < 2 then 4 else w
            let offset := if j == 2 && part ≥ 2 then 8+(part-2)*w else part*step
            let b := (a+offset)/32
            if seen.contains b then continue
            seen := seen.push b
            sectors := sectors+1
            if cache[b%1024]! != b+1 then
              misses := misses+1
              cache := cache.set! (b%1024) (b+1)
        sites := sites.set! index #[]
  let inst := work+loads
  -- Exposed penalties are sensitivities, not cycles. The profile
  -- scenario applies the observed global-load miss fraction uniformly.
  let expectedMiss := (sectors*43376567+2923935873)/2923935874
  return #[inst,loads,sectors,misses,deps,active,issues,rowFanout,probes,
    inst+expectedMiss*4+deps,inst+4*misses+deps,inst+16*misses+4*deps,
    FractalSharkProofs.ReferenceOrbit.LAv3.Memory.cost work loads sectors deps]

-- Exercise actual request aggregation. One aligned reference is shared
-- across all 32 lanes. Packing affects issue count even with a hot cache.
def localityEdges : IO Unit := do
  for w in [4,8] do
    let r : Round := #[⟨1,2^32,4*w⟩]
    let traces := Array.replicate 256 #[r,r]
    for vector in [false,true] do
      let x := localityCost traces w 16 vector false
      let loads := if vector then 4*w else 64
      requireData (x[0]! == 16*222+loads && x[1]! == loads && x[2]! == loads &&
        x[3]! == 1 && x[5]! == 512 && x[6]! == 16) "packed load pricing"
    let stride := 13*w+8
    let first : Round := #[⟨8,stride,3*w⟩]
    let next : Round := #[⟨5,stride,3*w⟩]
    let fallback := first.push ⟨9,stride-4,4⟩
    let reused := carryTrace #[first,next,next,fallback,next]
    requireData (reused[1]!.isEmpty && reused[2]!.size == 1 && reused[4]!.size == 1)
      "reference validity"

-- Eight tiles make 64 warps. Optional tile selection keeps independent
-- batches reproducible and bounds live trace memory to one tile.
def locality (args : List String) : IO Unit := do
  localityEdges
  let tile := args[0]?.bind String.toNat?
  let which := args[1]?.getD "all"
  requireData (args.length ≥ 2 && (tile.isSome || args[0]? == some "all") &&
    ["5","26","28","all"].contains which && (args.length == 2 || which == "5" || which == "all"))
    "use --locality <all|0..7> <all|5|26|28> [View5.met ...]"
  let mut jobs := #[]
  for file in args.drop 2 do
    let data ← readData file
    jobs := jobs.push (view5,data,6*half)
  for v in [view26,view28] do
    if which == "all" || which == toString v.id then
      for p in [24,53] do jobs := jobs.push (v,synthetic p (anchor v) 4096,8192)
  requireData (!jobs.isEmpty && tile.getD 0 < 8) "use --locality <all|0..7> <all|5|26|28> [View5.met ...]"
  for width in [16,32,8,4,0] do
    requireData (((Array.range 256).map (pixelOrder width)).qsort (· < ·) == Array.range 256) "pixel mapping"
  IO.println "view bits tile fusion minJump | PT probes commits skipped AT attempts fused changed directDiff | mapping layout | inst loads sectors misses dep active issues rows warpProbes profile warm adverse heavy"
  for (v,data,cap) in jobs do
    let c := anchor v
    let chosen ← selectWidths data c ((grid ((v.ux-v.lx)*unit/(8*v.den))).extract 0 4) cap
    for index in [:8] do
      if tile.isSome && tile != some index then continue
      let pixels := neighborhood v index
      let direct := pixels.map fun x => direct384 (c.add x) cap
      let mut base := #[]
      for fusion in [1,2,4,0] do
        let (table,flags) := rebuild data fusion (if fusion == 0 then chosen else #[])
        for minimum in [0,1,2,4,8] do
          if minimum > 1 && fusion != 1 then continue
          let policy := if minimum == 0 then Policy.baseline else .promote
          let fast := if minimum == 0 then Fast.original else .exponent
          let mut traces := #[]
          let mut sums := Array.replicate 9 0
          for i in [:pixels.size] do
            let some (n,s) := traverse table c pixels[i]! cap policy fast .empty false true flags false minimum |
              throw (IO.userError "locality traversal")
            if minimum == 0 && fusion == 1 then base := base.push n
            let counts := #[s.scalar,s.probes,s.jumps,n-s.scalar-s.atSteps*(data.ref.size-1),
              s.atSteps,s.audits,s.fused,(n != base[i]!).toNat,(n != direct[i]!).toNat]
            for j in [:counts.size] do sums := sums.modify j (·+counts[j]!)
            traces := traces.push s.trace
          let w := if data.prec == 24 then 4 else 8
          let carried := traces.map carryTrace
          for width in [16,32,8,4,0] do
            if width != 16 && (fusion != 1 || minimum > 1) then continue
            for layout in [0,1,2,3,4] do
              if layout != 0 && layout != 4 && (width != 16 || fusion != 1 || minimum > 1) then continue
              let xs := if layout == 1 || layout == 4 then carried else traces
              let costs := localityCost xs w width (layout == 2 || layout == 4) (layout ≥ 3)
              IO.println s!"{v.id} {data.prec} {index} {fusion} {minimum} {sums} {width} {layout} {costs}"

-- A warp round advances one scalar attempt or one table probe per live
-- lane. Optional jumps are proposed at the *next* round after a PT
-- rebase or a scheduled Stage 0 cut. Ordinary LA descent never votes.
structure WarpLane where
  enter : Bool := true
  q : Point
  d : Point
  count : Nat := 0
  cursor : Nat := 0
  level : Nat := 0
  slot : Nat := 0
  due : Nat := 0
  sibling : Nat := 0
  reset : Bool := false
  done : Bool := false
  deriving Inhabited

structure Rule where
  rebase : Bool
  scheduled : Bool
  minimum : Nat
  depth : Nat
  unanimous : Bool
  deriving Repr

def initialLane (data : Data) (input : Point) (cap : Nat) : WarpLane := Id.run do
  let p := data.prec
  let q := castPoint p input
  let last := data.ref.size-1
  let mut lane : WarpLane := {q,d := zero,level := data.rows.size,due := last}
  if data.radius > 0 && q.cheb ≤ data.threshold then
    let c := castPoint p ((prod p data.slope q).add data.intercept)
    let mut w := zero
    for _ in [:cap/last] do
      if measure p w > data.radius*unit then break
      let trial := castPoint p ((prod p w w).add c)
      if measure p (prod p trial data.inverse) ≥ 4*unit*unit then break
      w := trial
      lane := {lane with count := lane.count+last}
    lane := {lane with d := prod p w data.inverse}
  return {lane with done := lane.count ≥ cap}

structure Trial where
  accept : WarpLane
  decline : WarpLane
  offered : Bool := false
  passes : Bool := false
  reads : Round := #[]
  delivery : Round := #[]
  span : Nat := 0
  scalar : Bool := false
  mag : Bool := false
  terminal : Bool := false
  deriving Inhabited

open FractalSharkProofs.ReferenceOrbit.LAv3.Warp

-- The decline continuation never consumes fuel for an optional probe.
-- A failed mandatory probe instead descends through the stored fallback.
def trial (data : Data) (bases : Array Nat) (rule : Rule) (cap : Nat) (s : WarpLane) :
    Option Trial := do
  if s.done then return {accept := s, decline := s}
  let p := data.prec
  let w := if p == 24 then 4 else 8
  let stride := 13*w+8
  let last := data.ref.size-1
  let top := data.rows.size
  let add := fun x y : Point => castPoint p (x.add y)
  let z := data.ref[s.cursor]!
  let mut l := s.level
  let mut j := s.slot
  let mut no := {s with reset := false}
  let mut reads : Round := #[]
  let mut early := false
  if l == 0 then
    if s.reset && rule.rebase then
      let sq := measure p s.d
      for k in [:min top rule.depth] do
        let r := (data.rows[top-1-k]!)[0]!
        reads := reads.push ⟨if k == 0 then 10 else 13+k,bases[top-1-k]!+9*w,4*w+4⟩
        if eligible r.len (cap-s.count) rule.minimum (top-k) top rule.depth &&
            s.q.cheb < r.q && sq < 2*r.p*unit then
          l := top-k
          j := 0
          break
    else if rule.scheduled && s.due == s.cursor && top ≤ rule.depth then
      let some r := (data.rows[0]!)[s.sibling]? | none
      if r.start != s.cursor then none
      no := {no with due := s.cursor+r.len,sibling := s.sibling+1}
      reads := reads.push ⟨13,s.sibling*stride+9*w,4*w+4⟩
      if eligible r.len (cap-s.count) rule.minimum 1 top rule.depth then
        l := 1
        j := s.sibling
        early := screenRow .exponent z s.d (measure p s.d) (measure p (add z s.d)) r.p
    if l == 0 then
      let d := add (prod p s.d (add z.twice s.d)) s.q
      let i := s.cursor+1
      let value := add data.ref[i]! d
      let sq := measure p value
      let a := 2^32+s.cursor*4*w
      if s.enter then reads := reads.push ⟨0,a,4*w⟩
      reads := reads.push ⟨1,a+4*w,4*w⟩
      if sq ≥ 4*unit*unit then
        let endLane := {s with done := true}
        return {accept := endLane, decline := endLane, reads, scalar := true}
      let mag := decide (sq < measure p d)
      let reset := mag || i == last
      let next := {no with
        d := if reset then value else d
        count := s.count+1, done := s.count+1 ≥ cap
        cursor := if reset then 0 else i
        due := if reset then last else no.due
        slot := 1, reset, enter := reset}
      return {accept := next,decline := next,reads,scalar := true,mag,terminal := !mag && i == last}
  let optional := s.level == 0
  let rows := data.rows[l-1]!
  let some r := rows[j]? | none
  if r.start != s.cursor || r.len == 0 then none
  let a := bases[l-1]!+j*stride
  if optional || s.enter then reads := reads.push ⟨2,2^33+(l-1)*(8+2*w),8+2*w⟩
  if !optional then
    no := {no with
      enter := true, level := l-1, slot := if l == 1 then 0 else r.fallback
      sibling := j+1, due := s.cursor+r.len}
  if !early && s.q.cheb < rows[0]!.q then reads := reads.push ⟨4,a+11*w,2*w+4⟩
  if early || r.len > cap-s.count || s.q.cheb ≥ rows[0]!.q || s.q.cheb ≥ r.q then
    if !optional && s.q.cheb < rows[0]!.q then reads := reads.push ⟨9,a+13*w+4,4⟩
    return {accept := no,decline := no,offered := optional,reads}
  reads := (reads.push ⟨5,a,3*w⟩).push ⟨6,a+9*w,2*w⟩
  let t := prod p s.d (add z.twice s.d)
  if t.cheb ≥ r.p then
    if !optional then reads := reads.push ⟨9,a+13*w+4,4⟩
    return {accept := no,decline := no,offered := optional,reads}
  let d := add (prod p r.a t) (prod p r.b s.q)
  let i := s.cursor+r.len
  let value := add data.ref[i]! d
  if measure p value ≥ 4*unit*unit then
    return {accept := no,decline := no,offered := optional,reads}
  let mag := decide (value.cheb < d.cheb)
  let reset := mag || i == last
  let yes := {s with
    count := s.count+r.len,done := s.count+r.len ≥ cap
    d := if reset then value else d
    level := l, slot := if reset then 0 else j+1
    cursor := if reset then 0 else i
    due := last,reset := false,enter := false}
  return {
    accept := yes, decline := no, offered := optional, passes := true,
    reads, delivery := #[⟨7,a+3*w,6*w⟩,⟨8,a+stride,3*w⟩], span := r.len,
    mag, terminal := !mag && i == last}

-- Warp votes use the same pre-transition snapshot for all lanes.
-- Store traces by pixel, so localityCost replays the actual mapping.
def runWarp (data : Data) (pixels : Array Point) (cap width : Nat) (rule : Rule)
    (sample : Bool) :
    Option (Array Nat × Array Nat × Array Nat) := do
  let w := if data.prec == 24 then 4 else 8
  let mut bases := #[]
  let mut base := 0
  for rows in data.rows do
    bases := bases.push base
    base := base+(rows.size+1)*(13*w+8)
  let mut traces : Array (Array Round) := Array.replicate pixels.size #[]
  let mut results := Array.replicate pixels.size 0
  let mut totals := Array.replicate 10 0
  for warp in [:(if sample then 1 else pixels.size/32)] do
    let ids := (Array.range 32).map fun i => pixelOrder width (warp*32+i)
    let mut lanes := ids.map fun i => initialLane data pixels[i]! cap
    for _ in [:(cap+1)*(data.rows.size+2)] do
      if lanes.all (·.done) then break
      let ts ← lanes.mapM (trial data bases rule cap)
      let mut agree := true
      for i in [:32] do
        if !lanes[i]!.done && !(ts[i]!.offered && ts[i]!.passes) then agree := false
      -- One participation ballot per round, plus acceptance when a
      -- proposal exists. No implicit free negative votes.
      if rule.unanimous then
        totals := totals.modify 9 (· + if ts.any (·.offered) then 2 else 1)
      for i in [:32] do
        let t := ts[i]!
        let s := lanes[i]!
        if s.done then continue
        let go := if t.offered then approve rule.unanimous agree (!s.done) t.passes else t.passes
        let next := if go then t.accept else t.decline
        if next.count > cap || (go && next.count ≤ s.count) then none
        let reads := if go then t.reads ++ t.delivery else t.reads
        traces := traces.modify ids[i]! (·.push reads)
        lanes := lanes.set! i next
        let counts := #[t.scalar.toNat,t.offered.toNat,(go && t.offered).toNat,
          (if go && t.offered then t.span else 0),go.toNat,
          ((go || t.scalar) && t.mag).toNat,((go || t.scalar) && t.terminal).toNat,
          (t.offered && t.passes && !go).toNat,(t.offered && s.reset && go).toNat]
        for k in [:counts.size] do totals := totals.modify k (·+counts[k]!)
    if !lanes.all (·.done) then none
    for i in [:32] do results := results.set! ids[i]! lanes[i]!.count
  return (results,totals,localityCost traces w width false false)

-- Tile and policy selectors allow independent bounded batches. Group
-- names are base, reset, sibling, both. Depth zero means all stages.
def warpReport (args : List String) (sample : Bool) : IO Unit := do
  let tile := args[0]?.bind String.toNat?
  let which := args[1]?.getD ""
  let mode := args[2]?.getD ""
  let minimum := args[3]?.bind String.toNat?
  let depth := args[4]?.bind String.toNat?
  let width := args[5]?.bind String.toNat?
  let unanimous := args[6]? == some "vote"
  requireData (tile.getD 8 < 8 && ["base","reset","sibling","both"].contains mode &&
    minimum.isSome && depth.isSome && [16,4].contains (width.getD 0) &&
    ["vote","solo"].contains (args[6]?.getD "")) "warp TILE VIEW MODE MIN DEPTH WIDTH vote|solo [MET]"
  let v := if which == "5" then view5 else if which == "26" then view26 else view28
  let cap := if v.id == 5 then 6*half else 8192
  let pixels := neighborhood v tile.get!
  -- The sample is the first physical warp, not the first raster row.
  -- Empty traces in the other seven warps have zero cost.
  let ids := (Array.range (if sample then 32 else pixels.size)).map fun i =>
    if sample then pixelOrder width.get! i else i
  let mut jobs := #[]
  if v.id == 5 then
    for file in args.drop 7 do jobs := jobs.push (← readData file)
  else
    requireData (which == "26" || which == "28") "unknown view"
    for p in [24,53] do jobs := jobs.push (synthetic p (anchor v) 4096)
  requireData (!jobs.isEmpty) "supply native View 5 .met paths"
  for data in jobs do
    let rule : Rule := ⟨mode == "reset" || mode == "both",mode == "sibling" || mode == "both",
      minimum.get!,if depth.get! == 0 then data.rows.size else depth.get!,unanimous⟩
    let some (results,t,costs) := runWarp data pixels cap width.get! rule sample |
      throw (IO.userError "invalid warp state")
    let votes := t[9]!
    let prices := #[4,8,16,32].map fun price => costs[9]!+votes*price
    IO.println s!"{v.id} {data.prec} {tile.get!} {mode} {minimum.get!} {depth.get!} {width.get!} {unanimous} {t} {costs} {prices}"
    IO.println s!"counts {ids.map fun i => results[i]!}"
    -- Cross-check the unmodified path on one warp per tile.
    if mode == "base" then
      for lane in [:32] do
        let i := pixelOrder width.get! lane
        let some (n,_) := traverse data (anchor v) pixels[i]! cap .baseline .original .empty false |
          throw (IO.userError "baseline replay")
        requireData (n == results[i]!) "independent traversal mismatch"
      IO.println s!"direct {ids.map fun i => direct384 ((anchor v).add pixels[i]!) cap}"

namespace Replay

open FractalSharkProofs.ReferenceOrbit.LAv3.SIMT

def limit : Nat := 4718592

-- A warp covers two adjacent rows of a 16 x 8 block. Stratify in
-- physical warp space (68 columns by 540 bands), including the partial
-- right edge. Integer jitter makes the same 512 warps portable.
def location (index : Nat) : Nat × Nat :=
  let seed := (1664525*(index+1)+1013904223)%2^32
  let x := (1664525*seed+1013904223)%2^32
  let y := (1664525*x+1013904223)%2^32
  ((index%32*2^32+x)*68/(32*2^32), (index/32*2^32+y)*540/(16*2^32))

def pixels (index : Nat) : Array Point := Id.run do
  let (col,band) := location index
  let v := view5
  let pitch := max (v.ux-v.lx) (v.uy-v.ly)*unit/(1080*v.den)
  let step := rnd 24 pitch
  let center := rnd 24 (540*pitch)
  let mut xs := #[]
  for lane in [:32] do
    let x := 16*col+lane%16
    let y := 2*band+lane/16
    if x < 1080 then
      xs := xs.push (⟨rnd 24 (x*step)-center,center-rnd 24 (y*step)⟩ : Point)
  return xs

-- Keep only run lengths and sparse control events. Each PT run reads
-- successive orbit entries starting just after the recorded cursor.
structure Run where
  cursor : Nat
  attempts : Nat
  deriving Inhabited

structure Event where
  ordinal : Nat
  offset : Nat
  elapsed : Nat
  level : Nat
  probe : Nat
  site : Nat
  deriving Inhabited

structure Trace where
  runs : Array Run := #[]
  events : Array Event := #[]
  count : Nat := 0
  deriving Inhabited

def trace (data : Data) (bases : Array Nat) (reenter : Bool) (input : Point) :
    Option Trace := do
  let rule : Rule := ⟨reenter,false,1,3,false⟩
  let mut s := initialLane data input limit
  let mut runs : Array Run := #[]
  let mut events : Array Event := #[]
  let mut cursor := 0
  let mut offset := 0
  let mut elapsed := 0
  let mut probe := 0
  for _ in [:(limit+1)*(data.rows.size+2)] do
    if s.done then break
    let t ← trial data bases rule limit s
    let next := if t.passes then t.accept else t.decline
    if next.count > limit || (t.passes && next.count ≤ s.count) then none
    -- A failed screen can share a trial with the next scalar update.
    -- Its issue point still belongs to the preceding reset.
    if !t.scalar || (reenter && s.reset) then
      let endAt := if runs.isEmpty then 0 else runs.back!.attempts
      -- Each outer stage loop rejoins before descending. A speculative
      -- probe is the first row at its selected level. The reset screen
      -- has already fetched the descriptor and checked the row gate.
      let depth := t.reads.countP fun f => f.site == 10 || f.site ≥ 14
      let level := if t.offered then data.rows.size+1-depth else s.level
      let recordSite := fun site => Event.mk runs.size endAt elapsed
        (if site == 10 || site ≥ 14 then 0 else level) probe site
      for f in t.reads do
        if t.offered && (f.site == 2 || f.site == 4) then continue
        if [2,4,6,9,10,14,15].contains f.site then events := events.push (recordSite f.site)
      if t.passes then events := events.push (recordSite 7)
      if t.offered && t.passes then events := events.push (recordSite 11)
      probe := if t.passes then probe+1 else 0
    if t.scalar then
      if offset == 0 then cursor := s.cursor
      offset := offset+1
      elapsed := elapsed+1
      if next.reset && !next.done then
        runs := runs.push ⟨cursor,offset⟩
        events := events.push ⟨runs.size,offset,elapsed,0,0,0⟩
        offset := 0
        probe := 0
    s := next
  if !s.done then none
  if offset > 0 then runs := runs.push ⟨cursor,offset⟩
  return ⟨runs,events,s.count⟩

-- Before the outer backedge, separate reset paths are issued at
-- different offsets of a segment. The persistent counterfactual instead
-- aligns by cumulative PT time. Never pool all resets of one ordinal.
def eventCounts (xs : Array Trace) (split : Bool) : Array Nat × Array Nat := Id.run do
  let mut seen : Std.HashSet (Nat × Nat × Nat × Nat × Nat) := {}
  let mut warp := Array.replicate 32 0
  let mut lane := Array.replicate 32 0
  for x in xs do
    for e in x.events do
      let key := (if split then e.ordinal else 0,if split then e.offset else e.elapsed,
        e.level,e.probe,e.site)
      let k := if e.ordinal == 0 then e.site else e.site+16
      lane := lane.modify k (·+1)
      if !seen.contains key then
        seen := seen.insert key
        warp := warp.modify k (·+1)
  return (warp,lane)

-- For e = 1, 2 or 4 entries per aligned 32-byte sector, split time
-- into residue classes t = e*u+r. The successor sector is then
-- u + floor((cursor+1-start+r)/e). Fields in the same record touch
-- the same sectors. Count each field's instruction separately.
def successorSectors (xs : Array Trace) (starts : Array Nat) (split : Bool)
    (entries fields : Nat) : Nat := Id.run do
  let mut intervals : Array (Nat × Int × Nat × Nat) := #[]
  for x in xs do
    let mut elapsed := 0
    for j in [:x.runs.size] do
      let run := x.runs[j]!
      let start := if split then starts[j]! else elapsed
      for parity in [:entries] do
        let a := (start+entries-1-parity)/entries
        let b := (start+run.attempts+entries-1-parity)/entries
        if a < b then
          let delta := (run.cursor : Int)+1-start+parity
          let off := delta/(entries : Int)
          intervals := intervals.push (parity,off,a,b)
      elapsed := elapsed+run.attempts
  let mut last := none
  let mut stop := 0
  let mut total := 0
  let sorted := intervals.qsort fun (p,x,i,_) (q,y,j,_) =>
    if p != q then p < q else if x != y then x < y else i < j
  for (parity,off,a,b) in sorted do
    if last != some (parity,off) then stop := 0
    total := total + (b - max stop a)
    stop := max stop b
    last := some (parity,off)
  return fields*total

def scalarSectors (xs : Array Trace) (starts : Array Nat) (split : Bool)
    (wide : Bool := false) : Nat :=
  successorSectors xs starts split (if wide then 1 else 2) 4

-- Compare the interval union against direct sector enumeration for
-- ragged and partial warps, including a run starting at an odd time.
def sectorEdges : IO Unit := do
  let xs : Array Trace := #[{runs := #[⟨0,1⟩,⟨0,4⟩]}, {runs := #[⟨1,3⟩,⟨0,2⟩]},
    {runs := #[⟨0,3⟩]}, {}]
  let starts := #[0,3]
  for split in [false,true] do
    for entries in [1,2,4] do
      let mut seen : Std.HashSet (Nat × Nat) := {}
      for x in xs do
        let mut pos := 0
        for j in [:x.runs.size] do
          if split then pos := starts[j]!
          let run := x.runs[j]!
          for k in [:run.attempts] do
            seen := seen.insert (pos+k,(run.cursor+k+1)/entries)
          pos := pos+run.attempts
      requireData (successorSectors xs starts split entries 4 == 4*seen.size) "sector union"

def traversal (w : Array Nat) (i : Nat) : Traversal :=
  ⟨w[i+2]!,w[i+4]!,w[i+6]!,w[i+7]!,w[i+9]!⟩

def columns (t : Traversal) : List Nat :=
  [t.stages,t.gates,t.prepares,t.deliveries,t.fallbacks]

def report (data : Data) (index : Nat) : IO Unit := do
  let mut bases := #[]
  let mut base := 0
  for rows in data.rows do
    bases := bases.push base
    base := base+(rows.size+1)*60
  let inputs := pixels index
  let mut baseline := #[]
  for reenter in [false,true] do
    let some xs := inputs.mapM (trace data bases reenter) | throw (IO.userError "invalid trace")
    let results := xs.map (·.count)
    if !reenter then baseline := results
    let diff := (results.zip baseline).countP fun (a,b) => a != b
    let r : Runs := fun i j => ((xs[i]!.runs[j]?).getD default).attempts
    let m := xs.foldl (fun a t => max a t.runs.size) 0
    let attempts := (Array.range xs.size).foldl (fun a i => a+laneTotal r m i) 0
    let starts := xs.countP fun x => !x.runs.isEmpty
    let mut offsets := #[0]
    for j in [:m] do offsets := offsets.push (offsets.back!+peak r xs.size j)
    let flat := persistent r xs.size m
    let segmented := nested r xs.size m
    requireData (flat ≤ segmented && segmented == offsets.back! && segmented ≤ attempts &&
      attempts ≤ xs.size*flat) "invalid PT schedule"
    for split in [false,true] do
      let (w,l) := eventCounts xs split
      let passes := if split then segmented else flat
      let sectors := scalarSectors xs offsets split
      requireData (4*passes ≤ sectors && sectors ≤ 4*attempts &&
        (!reenter || l[26]! == l[16]!)) "invalid sector count or missing reset"
      let workspaces := if split then m else (starts != 0).toNat+w[16]!
      -- Numeric rows allow independent shards to be combined without
      -- retaining a PT trace. Order matches the summary reader below.
      let row := [index,2*reenter.toNat+split.toNat,xs.size,diff,starts,attempts,
        passes,workspaces,w[16]!,l[16]!,w[26]!,w[26]!+w[30]!+w[31]!,
        l[27]!,l[7]!,l[23]!,sectors] ++ columns (traversal w 0) ++ columns (traversal w 16)
      IO.println (String.intercalate " " (row.map toString))

def sample (args : List String) : IO Unit := do
  let [shard,total,file] := args | throw (IO.userError "--simt SHARD SHARDS View5.met")
  let some i := shard.toNat? | throw (IO.userError "shard")
  let some n := total.toNat? | throw (IO.userError "shards")
  requireData (i < n && n ≤ 512) "expected 0 ≤ shard < shards ≤ 512"
  let data ← readData file
  requireData (data.prec == 24) "expected HDR32"
  sectorEdges
  for j in [:512] do
    if j%n == i then report data j

def phaseTotals (warps : Nat) (a : Array Nat) : Phases :=
  let block := fun i => Traversal.mk a[i]! a[i+1]! a[i+2]! a[i+3]! a[i+4]!
  ⟨warps,a[6]!,a[7]!,a[10]!,a[11]!,block 16,block 21⟩

-- Aggregate raw counts before taking ratios. Each of eight interleaved
-- groups spans all sixteen vertical strata. Their spread describes
-- sensitivity to sample selection, not a statistical confidence bound.
def summarizeFiles (files : List String) : IO Unit := do
  let mut seen : Std.HashSet (Nat × Nat) := {}
  let mut sums : Array (Array Nat) := Array.replicate 36 (Array.replicate 26 0)
  for file in files do
    for line in (← IO.FS.readFile file).splitOn "\n" do
      if line.trimAscii.isEmpty then continue
      let some cols := (line.trimAscii.toString.splitOn " ").mapM String.toNat? |
        throw (IO.userError "invalid SIMT row")
      let a := cols.toArray
      requireData (a.size == 26) "wrong SIMT field count"
      let i := a[0]!
      let p := a[1]!
      requireData (i < 512 && p < 4 && !seen.contains (i,p) &&
        a[2]! == (if (location i).1 == 67 then 16 else 32)) "duplicate or invalid warp"
      seen := seen.insert (i,p)
      for k in [p,4+4*((i%32+i/32)%8)+p] do
        sums := sums.modify k fun b => Array.zipWith (·+·) a b
  requireData (seen.size == 512*4) "missing SIMT rows"
  let expected := #[View5.baseline,View5.splitOnly,View5.candidate,View5.current]
  let expectedSectors := #[View5.baselineSectors,29217908,View5.candidateSectors,View5.currentSectors]
  let mut matchesFixture := true
  IO.println "order: v2, nested without LA reentry, persistent reentry, nested reentry"
  for group in [:9] do
    let n := if group == 0 then 512 else 64
    let mut prices := #[]
    for p in [:4] do
      let a := sums[4*group+p]!
      let t := phaseTotals n a
      prices := prices.push t.instructions
      if group == 0 then
        let attempts := if p < 2 then View5.originalAttempts else View5.reentryAttempts
        matchesFixture := matchesFixture && t == expected[p]! && a[5]! == attempts &&
          a[15]! == expectedSectors[p]! && a[3]! == (if p < 2 then 0 else 629)
        IO.println s!"{p} lanes={a[2]!} changed={a[3]!} PTstarts={a[4]!} attempts={a[5]!}"
        IO.println s!"reset warp/lane={a[8]!}/{a[9]!} hits={a[12]!} initial/resumed rows={a[13]!}/{a[14]!}"
        IO.println s!"{repr t}"
        IO.println s!"loads={t.loads} successor sectors={a[15]!} other={t.other} instructions={t.instructions}"
        let times := #[9500,10000,10500].map fun rate =>
          forecastNs View5.baselineNs prices[0]! t.instructions rate
        IO.println s!"ns at 95/100/105 percent issue throughput={times}"
    IO.println s!"group {group} instruction ratios (bp)={prices.map fun x => x*10000/prices[0]!}"
  IO.println s!"matches frozen View 5 aggregates: {matchesFixture}"

end Replay
end Native
def fullReturns (args : List String) : IO Unit := do
  if args.isEmpty then throw (IO.userError "supply View 5 .met files")
  for file in args do
    let data ← Native.readData file
    let pitch := (view5.ux-view5.lx)*unit/(8*view5.den)
    for bits in [48,80,96,112] do
      let r := unit/2^bits
      let s := Native.summarize r
      for mode in [0,1,2,3,4] do
        let mut counts : Array Nat := Array.replicate 9 0
        for i in [:8] do
          for j in [:8] do
            let k := Native.returns data s r ⟨(i-4:Int)*pitch,(4-j:Int)*pitch⟩ mode
            counts := counts.modify k (·+1)
        let mut total := 0
        for k in [:counts.size] do total := total + k*counts[k]!
        IO.println s!"{data.prec} 2^-{bits} mode={mode} returns={total} {counts}"


open Native
def legacyMain (args : List String) : IO Unit := do
  if args.head? == some "--simt" then return ← Replay.sample args.tail
  if args.head? == some "--simt-summary" then return ← Replay.summarizeFiles args.tail
  if args.head? == some "--locality" then return ← locality args.tail
  if args.head? == some "--warp" then return ← warpReport args.tail false
  if args.head? == some "--warp-sample" then return ← warpReport args.tail true
  if args.head? == some "--returns" then return ← fullReturns args.tail
  let focused := args.head? == some "--promotion"
  let memory := args.head? == some "--memory"
  let args := if focused || memory then args.tail else args
  let report := if memory then compareMemory else if focused then comparePromotion else compare
  if memory then
    memoryEdges
    IO.println "x0 = trained, original = v2, exponent/compact = v3"
    IO.println "PT jumps probes audits fused changed directDiff | requests groups sectors dependencies local missGroups misses cold cached sequential"
  else if focused then
    edgeCases
    IO.println "Totals: PT eval probes rowLoads prepare reuse reject bytes align arm tests restart promoted"
  else IO.println "Totals: PT probes jumps magnitude end retries recovered promoted screens trapped extra changed escaped firstHits directDiff AT align"
  for file in args do
    let data ← readData file
    let pitch := (view5.ux-view5.lx)*unit/(8*view5.den)
    report "native5" data (anchor view5) (grid pitch) (6*half)
  for p in [24,53] do
    for v in [view26,view28] do
      let data := synthetic p (anchor v) 4096
      report s!"prefix{v.id}" data (anchor v) (grid ((v.ux-v.lx)*unit/(8*v.den))) 8192
    let center : Point := ⟨-unit,0⟩
    let data := synthetic p center 32
    report "period2" data center (grid (unit/512)) 512
    report "exterior" data center (grid (unit/512) (2*unit)) 512
