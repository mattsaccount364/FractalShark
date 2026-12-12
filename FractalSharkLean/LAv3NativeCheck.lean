import FractalSharkProofs.ReferenceOrbit.LAv3ViewChecks
import FractalSharkProofs.ReferenceOrbit.LAv3Promotion

/-! Optional adaptive traversal comparison and View 5 regression on Win64 Bits32 Store2 caches. No files
are created. Integer coordinates are multiples of 2^-384. Representable native fields
are decoded exactly. Run lake exe la-v3-check with optional .met paths.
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

def readData (file : System.FilePath) : IO Data := do
  let lines := (← IO.FS.readFile file).replace "\r" "" |>.splitOn "\n"
  let w := if lines[3]! == "HDRFloat<float>" then 4 else 8
  requireData (lines[0]! == "0.546" && lines[1]! == "16046" && lines[2]! == "uint32_t" &&
    (w == 4 || lines[3]! == "HDRFloat<double>") && lines[4]! == "PerturbExtras::Disable" &&
    ["UseAT(bool): 1","StepLength: 16045","IsValid(bool): 1","LAStageCount: 5"].all
      (lines.contains ·)) "expected current uncompressed View 5 CPU HDR data"
  let raw ← IO.FS.readBinFile (file.withExtension "FullOrbit")
  let la ← IO.FS.readBinFile (file.withExtension "LAs")
  let stages ← IO.FS.readBinFile (file.withExtension "LAStages")
  let stride := 13*w+8
  requireData (raw.size == 16046*4*w && la.size == 4900*stride &&
    stages.size == 5*(8+2*w)) "layout mismatch"
  let mut ref := #[]
  for k in [:16046] do
    let i := k*4*w
    let x ← hdr raw i w
    let y ← scalar (word raw (i+3*w) w) w (signed (word raw (i+2*w) 4) 32)
    ref := ref.push (⟨x,y⟩ : Point)
  requireData ((sub ref[1]! shadow[1]!).upper < unit/2^20) "wrong anchor"
  let mut rows : Array (Array Row) := #[]
  let mut index := 0
  for level in [:5] do
    let st := level*(8+2*w)
    let n := word stages (st+4) 4
    requireData (word stages st 4 == index && n == #[4185,557,143,9,1][level]!) "stage"
    let mut cut := 0
    let mut rs := #[]
    for slot in [:n+1] do
      let i := index*stride
      index := index+1
      let z ← point la i w
      requireData (cut ≤ half && (sub z ref[cut]!).cheb == 0) "row reference"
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
    requireData (cut == half) "coverage"
    rows := rows.push rs
  requireData ((sub (← metadata lines "ZCoeff") (rows[4]!)[0]!.a).cheb == 0) "AT origin"
  return ⟨if w == 4 then 24 else 53,ref,rows,← metadata lines "RefC",
    ← metadata lines "CCoeff",← metadata lines "InvZCoeff",
    (← metadata lines "SqrEscapeRadius").x,(← metadata lines "ThresholdC").x⟩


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
    safe := safe && decide (m+r ≤ 16*unit)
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
    let some y := (if mode == 0 then some 0 else check s r x d q next) | return k
    d := next
    x := y
  return 8


-- Synthetic controls use the same cut positions in both formats.
-- These fixed partitions are not claims about native stage construction.
def synthetic (p : Nat) (center : Point) (n : Nat) : Data := Id.run do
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
    for i in [:n/len] do
      let start := len*i
      let mut f : Fine := {}
      for k in [1:len] do f := f.extend ref[start+k]!
      level := level.push (⟨start,len,start/child,castPoint p f.a,castPoint p f.b,
        rnd p f.p,rnd p f.c⟩ : Row)
    rows := rows.push level
    child := len
  return ⟨p,ref,rows,zero,zero,zero,0,0⟩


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

-- Work units count attempts, including the escaping scalar attempt.
-- 'first' marks scalar rounds already paid at the first successful recovery.
structure Stats where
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
    if e > limit || next.upper+limit > 16*unit then return false
    y := next
  return e+(sub output y).upper ≤ limit

-- Retain a single next-parent slot on descent. A deeper rejection
-- overwrites it. No reverse index or per-reference array is needed.
def traverse (data : Data) (center input : Point) (cap : Nat) (policy : Policy)
    (fast : Fast) (packed : ByteArray) (record : Bool) :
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
      w := add (mul w w) c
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
  let mut events : Array Event := #[]
  let mut dueAt := last
  let mut ready : Option Point := none
  let mut retrying := false
  let mut promoting := false
  for _ in [:(cap+1)*(top+1)] do
    if count ≥ cap then return some (count,{stats with events})
    let mut reset := false
    let mut mag := false
    let mut sq : Int := 0
    let mut deltaSq : Int := 0
    let oldLevel := level
    let oldSlot := slot
    if level == 0 then
      let z := data.ref[cursor]!
      let next := add (mul d (add z.twice d)) q
      cursor := cursor+1
      let value := add data.ref[cursor]! next
      sq := measure p value
      stats := {stats with scalar := stats.scalar+1}
      if sq > 256*unit*unit then return some (count,{stats with events})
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
        (List.range (row.len-1)).all (fun k => data.ref[cursor+k+1]!.sq ≤ 4*unit*unit)
      let relaxed := candidate && (policy == .relaxed || Id.run do
        let next := add (mul row.a t) (mul row.b q)
        let value := add data.ref[cursor+row.len]! next
        let out := if value.cheb < next.cheb || cursor+row.len == last then value
                   else data.ref[cursor+row.len]!.add next
        return localBudget data row d input center out)
      if row.len > cap-count || !(gate || relaxed) then
        if cache && level > 1 then ready := some t else ready := none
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
        if measure p w ≤ data.radius*unit then
          d := mul (add (mul w w) c) data.inverse
          count := count+last
          level := top
          stats := {stats with
            first := stats.first.orElse (fun _ => some stats.scalar)
            atSteps := stats.atSteps+1}
          continue
      if count < cap && policy != .baseline && (level == 0 || (promote && level < top)) then
        let (l,tests) := restart data q sq (cap-count) policy
        stats := {stats with screens := stats.screens+tests}
        if l > level then
          if level == 0 then
            stats := {stats with retries := stats.retries+1}
            retrying := true
          else promoting := true
          level := l
    else if promote && parent == level+1 then
      -- The terminal cut is handled by reset above. Schedule from
      -- the rejected length, even if a deeper rejection replaces it.
      let rows := data.rows[parent-1]!
      if !scheduled then stats := {stats with alignment := stats.alignment+1}
      let hit := if scheduled then cursor == dueAt
                 else sibling < rows.size && rows[sibling]!.fallback == slot
      if hit then
        if screening && level == 0 && count < cap then
          let compact := fast == .compact
          let byte := if compact then packed[sibling]! else 0
          let coded := span byte != 0
          let threshold := if coded then bound byte else rows[sibling]!.p
          stats := {stats with
            quick := stats.quick+1
            bytes := stats.bytes+(if compact then 1 else 0)}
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
    if z.sq > 256*unit*unit then return k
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
def main (args : List String) : IO Unit := do
  if args.head? == some "--returns" then return ← fullReturns args.tail
  let focused := args.head? == some "--promotion"
  let args := if focused then args.tail else args
  let report := if focused then comparePromotion else compare
  if focused then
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
