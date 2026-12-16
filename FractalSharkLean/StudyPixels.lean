import FractalSharkProofs.ReferenceOrbit.LAv3Viewport
import FractalSharkProofs.ReferenceOrbit.LAv3Jet
import Std.Data.HashMap
import FractalSharkProofs.ReferenceOrbit.GPU.Research.View
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RepairCosts

/-! Independent square-raster check for TestLACudaRender.DirectEscapes.
Read exact preset decimals. All coordinates and recurrence steps use integers.
The norm enclosure is rounded outward, including at dyadic boundaries. -/

open FractalSharkProofs.ReferenceOrbit
open FractalSharkProofs.ReferenceOrbit.GPU.Research.View
open PrecisionEstimate (Parameter)

namespace PixelStudy
open GPU.Research.BuilderAccuracy

-- The direct audit and the row diagnostic must refer to precisely the
-- same five observations. A duplicated control cannot replace a failure.
def witnesses : List (ℕ × ℕ × ℕ) :=
  [(185,10,490099),(96,61,515592),(185,245,492389),(96,194,528596),(0,0,484125)]

def preset := FractalSharkProofs.ReferenceOrbit.LAv3.Viewport.preset

def corners := preset 11

def coordinate (a : Array ℚ) (x y : Nat) : Parameter :=
  let w := max (a[2]!-a[0]!) (a[3]!-a[1]!)
  ⟨(a[0]!+a[2]!)/2 + (x/256 - 1/2 : ℚ)*w,
   (a[1]!+a[3]!)/2 - (y/256 - 1/2 : ℚ)*w⟩

-- The two component truncations lose less than two norm units.
-- floor(sqrt(...)) loses less than one further unit.
def lower (s : Nat) (z : Point) : Nat :=
  Nat.sqrt ((z.x.natAbs >>> s)^2 + (z.y.natAbs >>> s)^2)

def replay (c : Parameter) (p stop : Nat) : IO (Nat × Nat × Nat × Nat) := do
  if p < 80 then throw (IO.userError "grid")
  let k := encode p c
  let mut z := zero
  let mut lo := 0
  let mut s := 0
  let mut r := 0
  let mut peak := 0
  let mut old := stop
  let mut uncertain := stop
  for i in [:stop] do
    -- Euclidean radius in units of 2^-p. The upward rounding of the
    -- multiplier and one final unit cover both integer divisions.
    r := (((2*((lo+3) <<< s)+r)*r) >>> p)+5
    peak := max peak r.log2
    z := update p k z
    -- Small returns can erase thousands of bits of accumulated
    -- error. Absolute truncation at a fixed scale hides that contraction.
    s := (size z).log2 - 80
    lo := lower s z
    let low := lo <<< s
    let high := (lo+3) <<< s
    if old == stop then
      if low ≥ (2 <<< p)+r then old := i
      else if high+r ≥ (2 <<< p) then uncertain := min uncertain i
    if low > (16 <<< p)+r then return (old,i,uncertain,peak)
    if high+r > (16 <<< p) then uncertain := min uncertain i
    if r.log2 > p+8 then return (old,stop,uncertain,peak)
  return (old,stop,uncertain,peak)

-- Pair observations by physical lane. Check both files independently of
-- their timing fields. Counts are the number of committed safe advances.
def lanes (path : String) (budget entries : Nat) : IO (Array (Nat × Nat × Nat)) := do
  let mut result := #[]
  let h ← IO.FS.Handle.mk path .read
  let ["raster","128","128",cap,"1","1",length] := (← h.getLine).trimAscii.toString.splitOn " "
    | throw (IO.userError "expected 128 square raster")
  unless cap.toNat? == some budget && length.toNat? == some entries do
    throw (IO.userError "wrong budget or reference length")
  for i in [:16384] do
    let ["lane",a,b,_,_,k,_] := (← h.getLine).trimAscii.toString.splitOn " "
      | throw (IO.userError "lane layout")
    let some [x,y,n] := [a,b,k].mapM String.toNat? | throw (IO.userError "lane numbers")
    if x != i/32%8*16+i%16 || y != i/256*2+i/16%2 || n > budget then
      throw (IO.userError "coordinate or count")
    result := result.push (x,y,n)
  return result

-- Compute one independent critical return q + a*u²/h + b*dc/h.
-- h=2^-k bounds each argument. The two coefficients are stored after
-- multiplication by h, so the same absolute grid works for all three.
-- No AT coefficients, LA rows or rendered reference values enter here.
structure Return where
  q : Point
  a : Point
  b : Point
  err : Nat

def upperPoint (z : Point) : Nat :=
  let s := (size z).log2-80
  (lower s z+3) <<< s

def cmul (a b : Point) : Point :=
  ⟨a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x⟩

def buildReturn (p k period : Nat) (center : Point) : IO Return := do
  let h : Int := 1 <<< (p-k)
  let mut q := center
  let mut a : Point := ⟨h,0⟩
  let mut b := a
  -- q + dc equals the floored pixel parameter on the first step.
  -- Its distance from the exact preset pixel is at most two grid units.
  let mut e := 2
  for i in [1:period] do
    let dev := upperPoint a + upperPoint b + e
    -- Three complex floors, the pixel parameter's two floor units,
    -- and one upward unit on the combined error numerator.
    e := ((2*upperPoint q*e + dev*dev) >>> p) + 9
    if e.log2 > p then throw (IO.userError s!"return disk exceeded at {i}")
    a := narrow (p-1) (cmul q a)
    let d := narrow (p-1) (cmul q b)
    b := ⟨d.x+h,d.y⟩
    q := update p center q
  IO.println s!"return p={p} k={k} q={size q |>.log2} a={size a |>.log2} e={e.log2}"
  (← IO.getStdout).flush
  return ⟨q,a,b,e⟩

-- A rejected jump leaves both the starting point and error intact.
-- Window.safePrefix lets a *certified* inside endpoint cover the jump.
-- Fall back to the physical recurrence to identify the first escape.
def iterateReturn (p k period stop : Nat) (center c : Point) (r : Return) : IO (Nat × Nat) := do
  let dc : Point := ⟨c.x-center.x,c.y-center.y⟩
  let mut x := zero
  let mut e := 0
  let mut n := 0
  let limit : Nat := 16 <<< p
  while n+period ≤ stop do
    let u := upperPoint x
    if (u+e)^2 > (1 <<< (2*p-k) : Nat) || upperPoint dc > (1 <<< (p-k) : Nat) then break
    let a := narrow (2*p-k) (cmul r.a (cmul x x))
    let b := narrow (p-k) (cmul r.b dc)
    let next : Point := ⟨r.q.x+a.x+b.x,r.q.y+a.y+b.y⟩
    let err := r.err + ((upperPoint r.a*(2*u+e)*e) >>> (2*p-k)) + 5
    if upperPoint next + err > limit then break
    x := next
    e := err
    n := n+period
  IO.println s!"safePrefix={n} remaining={stop-n} radiusBits={e.log2}"
  (← IO.getStdout).flush
  -- An uninformative return model cannot justify an unbounded scalar run.
  -- Report a missing witness separately from a resolved direct count.
  let checked := min stop (n+6*period)
  for i in [n:checked] do
    e := (((2*upperPoint x+e)*e) >>> p)+5
    x := update p c x
    if upperPoint x+e > limit then
      let s := (size x).log2 - 80
      if (lower s x <<< s) > limit+e then return (i,stop)
      return (stop,i)
  -- The first unchecked index cannot certify an entire requested cap.
  return (stop,checked)

-- Builder witnesses use a 256-square raster and AA1. Their expected
-- answers come from independent physical iteration, never either table.
-- Rechecking a new build still visits these pixels even if both tables
-- silently converge to the same wrong count.
def builderCases (view : Nat) : List (Nat × Nat × Nat × Verdict) :=
  match view with
  | 5 => [(64,10,99,.escaped 81468),(32,112,131,.escaped 2714762)]
  | 11 => [(64,85,250,.escaped 496096),(32,118,146,.escaped 2488535)]
  | 14 => [(64,154,149,.capped),(32,102,134,.escaped 192318805)]
  | _ => []

-- Keep the traversal fixed at CurrentRows and exchange only the builder.
-- Reject mismatched grids, source lengths and caps before comparing lanes.
def builders (dir : String) (view bits entries cap x y : Nat) : IO (Nat × Nat) := do
  let plane := fun (version : Nat) => do
    let path := s!"{dir}/v{version}-raster-{view}-1-{bits}-0.txt"
    let f ← IO.FS.Handle.mk path .read
    let ["upload_ns",_,"entries",n,"limit",budget,"AT",atFlag] :=
      (← f.getLine).trimAscii.toString.splitOn " " | throw (IO.userError path)
    unless n.toNat? == some entries && budget.toNat? == some cap && ["0","1"].contains atFlag do
      throw (IO.userError s!"inconsistent raster {path}")
    for _ in [:65536] do discard f.getLine
    return f
  let left ← plane 2
  let right ← plane 3
  let mut changed := 0
  let mut caps := 0
  -- Full raster reordered into physical 16 by 2 render warps. Also
  -- retain the linear 32 by 1 layout used by ReplayPixels in the test.
  let mut render := Array.replicate 2048 false
  let mut replayGroups := Array.replicate 2048 false
  let mut durations := Array.replicate 2048 0
  let mut high := 0
  let mut worst := (0,0)
  let mut named := none
  for i in [:65536] do
    let lane := fun (f : IO.FS.Handle) => do
      let some [1,u,v,init,handoff,cursor,old,e] :=
        ((← f.getLine).trimAscii.toString.splitOn " ").mapM String.toNat?
        | throw (IO.userError "expected CurrentRows")
      unless u == i%256 && v == i/256 && init ≤ handoff && handoff ≤ e && e ≤ cap &&
          old ≤ cap && cursor < entries do throw (IO.userError "invalid lane")
      return e
    let a ← lane left
    let b ← lane right
    if i == y*256+x then named := some (a,b)
    let group := (i/256/2)*16+(i%256)/16
    durations := durations.set! group (max durations[group]! (max a b))
    if a != b then
      changed := changed+1
      render := render.set! group true
      replayGroups := replayGroups.set! (i/32) true
    if (a == cap) != (b == cap) then caps := caps+1
    let d := ((a:Int)-b).natAbs
    if d > high then
      high := d
      worst := (i%256,i/256)
  IO.println s!"v={view} bits={bits} changed={changed} capChanges={caps} max={high} at={worst}"
  -- Disagreement is only a workload proxy. It misses common errors.
  -- As a stress test, price replay of each affected warp at the longer
  -- observed lifetime. The denominator is a full restart of *all* warps.
  let mut restarts := 0
  for cost in durations, dirty in render do
    if dirty then restarts := restarts+cost
  let dirty := (render.filter id).size
  let weight := 10000*restarts/durations.sum
  let trial := GPU.Research.RepairCosts.ceiling durations.sum ⟨restarts,0,0,0,0,0,render.size,0⟩ 0
  IO.println s!"  disagreementWarps16x2={dirty}/2048 test32x1={(replayGroups.filter id).size}/2048 restartWorkBP={weight} otherStepsPerWarpAt5%={trial}"
  let some pair := named | throw (IO.userError "missing witness")
  return pair

-- A witness originally found in one builder/format is also an
-- independent control for all the others. Match the exact row-major
-- coordinates to the native buffers already CRC-checked by StudyAutoLA.
def compareFormats (dir : String) (view cap x y direct : Nat) : IO Unit := do
  let stem := s!"{dir}/native-{view}-256-{cap}-GpuHDRx"
  for v in [2,3] do
    let mut results := #[]
    for scalar in ["32","2x32","64"] do
      let bytes ← IO.FS.readBinFile s!"{stem}{scalar}PerturbedLAv{v}.bin"
      if bytes.size != 256*256*8 || x ≥ 256 || y ≥ 256 then throw (IO.userError "native geometry")
      let mut count := 0
      for i in [:8] do count := count + (bytes[8*(256*y+x)+i]!.toNat <<< (8*i))
      if count > cap then throw (IO.userError "native counter")
      results := results.push count
    let [a,b,c] := results.toList | throw (IO.userError "formats")
    IO.println s!"  native v{v} 32/2x32/64={a}/{b}/{c} direct={direct} wideAgreeButWrong={b == c && b != direct}"

def checkBuilders (view p : Nat) (folder native : Option String) (strict : Bool) : IO Unit := do
  let cases := builderCases view
  let (entries,cap,minBits) := match view with
    | 5 => (16046,4718592,896)
    | 11 => (52860,2880000,3008)
    | 14 => (116695,2147483646,23104)
    | _ => (0,0,0)
  if cases.isEmpty || p < minBits then throw (IO.userError "unsupported view or insufficient grid")
  let box ← preset view
  let center := encode p (coordinate box 128 128)
  let scale := 18200
  let mut model := none
  if view == 14 then model := some (← buildReturn p scale (entries-1) center)
  let mut failures := 0
  for (bits,x,y,expected) in cases do
    let c := coordinate box x y
    let (count,clear) ← match model with
      | some r => iterateReturn p scale (entries-1) cap center (encode p c) r
      | none => do
        let (_,n,u,_) ← replay c p cap
        pure (n,u)
    let verdict := classify cap cap count clear
    IO.println s!"view={view} grid={p} pixel=({x},{y}) direct={repr verdict}"
    unless verdict == expected do throw (IO.userError "missing independent witness")
    if let some dir := native then compareFormats dir view cap x y count
    if let some dir := folder then
      let (a,b) ← builders dir view bits entries cap x y
      IO.println s!"  v2={a} v3={b} v2Correct={a == count} v3Correct={b == count}"
      if a != count then failures := failures+1
    (← IO.getStdout).flush
  if strict && failures > 0 then throw (IO.userError s!"LA v2 failed {failures} direct checks")

def compareRaster (dir : String) (id p budget : Nat) : IO Unit := do
  let box ← preset id
  let entries := if id == 14 then 116695 else if id == 11 then 52860 else 16046
  let a ← lanes s!"{dir}/la1/raster-{id}-1-64-0.txt" budget entries
  let b ← lanes s!"{dir}/laPair1/raster-{id}-1-2x32-0.txt" budget entries
  let center := encode p (coordinate box 128 128)
  let period := entries-1
  let k := 18200
  let mut model := none
  if id == 14 then
    if p < 22000 then throw (IO.userError "use at least 22000 bits for View 14")
    model := some (← buildReturn p k period center)
  let mut stats := #[0,0,0,0]
  for (x,y,m) in a, (u,v,n) in b do
    unless x == u && y == v do throw (IO.userError "lane order")
    if n == m then continue
    -- Leave several full returns beyond the larger observation. A
    -- budget exhaustion is never interpreted as an escape.
    let stop := if id == 14 then budget else min budget (max m n + 4096)
    let target := coordinate box (2*x) (2*y)
    let (k,uncertain) ← match model with
      | some r => iterateReturn p k period stop center (encode p target) r
      | none => do
        let (_,i,u,_) ← replay target p stop
        pure (i,u)
    let decision := classify budget stop k uncertain
    let verdict := if decision == .unresolved then 3 else if k == m then 0
                   else if k == n then 1 else 2
    stats := stats.set! verdict (stats[verdict]!+1)
    let direct := repr decision
    IO.println s!"{x},{y} f64={m} pair={n} direct={direct} stop={stop} class={verdict}"
    (← IO.getStdout).flush
  IO.println s!"view={id} grid={p} [64,pair,neither,unresolved]={stats}"

open FractalSharkProofs.DirectPrecision.ReturnMap
local instance : Inhabited Parameter := ⟨⟨0,0⟩⟩

-- Test-only arithmetic diagnostics. The local tolerance is a screen for
-- malformed operands, not an error budget for a long chaotic trajectory.
def mag (a : Parameter) := max |a.x| |a.y|
def close (x y : Parameter) (source : ℚ) : Bool :=
  decide (mag (sub x y) * 2^45 ≤ source)

def numbers (line : String) : IO (String × Array ℤ) := do
  let tag :: args := line.trimAscii.toString.splitOn " " | throw (IO.userError "empty event")
  let some ns := args.mapM String.toInt? | throw (IO.userError s!"malformed {tag}")
  return (tag,ns.toArray)

def scalar (v : Array ℤ) (i : ℕ) : ℚ := v[i]! * (2:ℚ)^v[i+1]!
def pair (v : Array ℤ) (i : ℕ) : Parameter := ⟨scalar v i,scalar v (i+2)⟩

structure Cut where
  n : ℕ
  cursor : ℕ
  δ : Parameter
  idealRow : Option Parameter := none
  deriving Inhabited

-- The stored HDR reference has already lost low bits of the absolute
-- coordinate. Rebuild the high-precision reference from z0, then add the
-- captured *relative* delta. This preserves tiny differences near returns.
def resumeAt (refs : Array Point) (k : Point) (p stop : ℕ) (cut : Cut) : ℕ := Id.run do
  let r := refs[cut.cursor]!
  let d := encode p cut.δ
  let mut z : Point := ⟨r.x+d.x,r.y+d.y⟩
  for i in [cut.n:stop] do
    z := update p k z
    if square z > (256 <<< (2*p) : ℕ) then return i
  return stop

-- Compare the ordinary row with its quadratic correction and a scalar
-- control, all starting at the same archived row entry. The variables
-- of the expansion are the post-prepare delta and parameter offset.
def rebuild (refs : Array Point) (dc : Parameter) (p : ℕ) (before after : Cut) :
    Parameter × Parameter × Parameter := Id.run do
  let round := fun v => decode p (encode p v)
  let mut d := before.δ
  let mut corr : Parameter := ⟨0,0⟩
  let mut full := d
  for i in [before.cursor:after.cursor] do
    let u := two (decode p refs[i]!)
    let factor := if i == before.cursor then add u d else u
    if i != before.cursor then corr := round (add (mul corr u) (mul d d))
    full := round (add (mul full (add u full)) dc)
    d := round (add (mul d factor) dc)
  return (d,add d corr,full)

-- Re-run exactly the captured intervals with high-precision references.
-- Never change a reset, a cut, or the scalar suffix when changing the row
-- arithmetic. With keepAT=false the AT intervals become ordinary rows of
-- the same length. This is a counterfactual trajectory, not an AT emulator.
inductive Method where
  | linear | split (width : ℕ) | quadratic | scalar
  deriving BEq, Repr

def plus (a b : Point) : Point := ⟨a.x+b.x,a.y+b.y⟩

def repairTrial (refs : Array Point) (dc target : Point) (cuts : Array Cut)
    (p atEnd stop : ℕ) (keepAT : Bool) (method : Method) : IO (Option ℕ) := do
  let mut delta := zero
  let mut cursor := 0
  let mut completed := 0
  for cut in cuts do
    let span := cut.n-completed
    let finish := cursor+span
    unless span > 0 && finish < refs.size && (cut.cursor == 0 || cut.cursor == finish) do
      throw (IO.userError "discontinuous interval")
    if keepAT && cut.n ≤ atEnd then
      delta := encode p cut.δ
    else
      -- The first Prepare retains the square. Subsequent terms of degree
      -- two in the prepared input and parameter offset accumulate in q.
      let width := match method with
        | .split w => w
        | .scalar => 1
        | _ => span
      let mut q := zero
      for j in [:span] do
        let z := refs[cursor+j]!
        let prepare := j % width == 0
        let linear := narrow (p-1) (cmul z delta)
        if !prepare && method == .quadratic then
          q := plus (narrow (p-1) (cmul z q)) (narrow p (cmul delta delta))
        let next := if prepare then plus linear (narrow p (cmul delta delta)) else linear
        delta := plus next dc
        -- Do not propagate an unbounded state through a stale itinerary.
        if size delta > (32 <<< p) || size q > (32 <<< p) then return none
      delta := plus delta q
      if cut.cursor == 0 then delta := plus refs[finish]! delta
    completed := cut.n
    cursor := cut.cursor
  let result := resumeAt refs target p stop ⟨completed,cursor,decode p delta,none⟩
  return if result < stop then some result else none

-- Build the coefficients once per distinct (cursor,length), including
-- the entire return interval used by AT. This is a storage-sensitivity
-- study on an archived itinerary. It does not predict changed resets.
structure Coefficients where
  a : Point
  b : Point
  xx : Point
  xy : Point
  yy : Point
  deriving Inhabited

def rowCoefficients (refs : Array Point) (p start span : Nat) : Coefficients := Id.run do
  let one : Point := ⟨scale p,0⟩
  let mut r : Coefficients := ⟨one,one,zero,zero,zero⟩
  for i in [start+1:start+span] do
    let project := fun x => narrow (p-1) (cmul refs[i]! x)
    r := ⟨project r.a,plus (project r.b) one,
      plus (project r.xx) (narrow p (cmul r.a r.a)),
      plus (project r.xy) (narrow (p-1) (cmul r.a r.b)),
      plus (project r.yy) (narrow p (cmul r.b r.b))⟩
  return r

-- The three bits of a mask select the x², xy and y² monomials.
-- Test all submasks with exactly the same recorded traversal. No
-- decisions about row eligibility or table construction use the oracle.
def mask (i : Nat) : LAv3.Jet.Mask := ⟨i.testBit 0,i.testBit 1,i.testBit 2⟩

def alternatives : List (Nat × Nat) :=
  [(0,0),(7,0),(0,7),(7,7),(0,1),(0,2),(0,4),(0,3),(0,5),(0,6)]

def trim (keep : Nat) (z : Point) : Point :=
  ⟨LAv3.Jet.trim keep z.x,LAv3.Jet.trim keep z.y⟩

-- Independently vary reference loads, offset, the two original
-- coefficients, the extra coefficient and the arithmetic/state grid.
structure Widths where
  reference : Nat
  offset : Nat
  linear : Nat
  quadratic : Nat
  arithmetic : Nat

def uniform (n : Nat) : Widths := ⟨n,n,n,n,n⟩

def combinations : List Widths :=
  let one := uniform 24
  let two := uniform 53
  [one,two,{two with reference := 24},{two with offset := 24},
    {two with linear := 24},{two with quadratic := 24},{two with arithmetic := 24},
    {one with reference := 53},{one with offset := 53},{one with linear := 53},
    {one with quadratic := 53},{one with arithmetic := 53},
    {two with reference := 24,quadratic := 24},
    {two with offset := 24,quadratic := 24},
    {two with linear := 24,quadratic := 24},
    {two with quadratic := 16},{two with quadratic := 12},{two with quadratic := 8}] ++
  [28,32,36,40,44,48].map uniform

def jump (p : Nat) (w : Widths) (m : LAv3.Jet.Mask) (r : Coefficients) (z delta dc : Point) :=
  let round := trim w.arithmetic
  let mulQ := fun a b => round (narrow p (cmul a b))
  let addQ := fun a b => round (plus a b)
  let u := mulQ delta (addQ (plus (trim w.reference z) (trim w.reference z)) delta)
  let ax := if m.xx then addQ (trim w.linear r.a) (mulQ (trim w.quadratic r.xx) u) else trim w.linear r.a
  let a := if m.xy then addQ ax (mulQ (trim w.quadratic r.xy) dc) else ax
  let b := if m.yy then addQ (trim w.linear r.b) (mulQ (trim w.quadratic r.yy) dc) else trim w.linear r.b
  addQ (mulQ a u) (mulQ b dc)

-- Opaque controls and the exact decimal input are kept separate. The
-- suffix always uses the high-precision reference, even on a miss.
def jetTrial (refs : Array Point) (target dc : Point) (cuts : Array Cut)
    (coeffs : Array Coefficients) (p stop : Nat) (w : Widths) (policy : Nat × Nat) :
    Option (Nat × Nat) := Id.run do
  let mut delta := zero
  let mut cursor := 0
  let mut completed := 0
  let mut charged := 0
  for cut in cuts, row in coeffs do
    let finish := cursor+(cut.n-completed)
    let m := mask (if cursor == 0 && finish+1 == refs.size then policy.1 else policy.2)
    charged := charged + m.cells
    delta := jump p w m row refs[cursor]! delta (trim w.offset dc)
    if size delta > (32 <<< p) then return none
    if cut.cursor == 0 then delta := trim w.arithmetic (plus (trim w.reference refs[finish]!) delta)
    cursor := cut.cursor
    completed := cut.n
  let result := resumeAt refs target p stop ⟨completed,cursor,decode p delta,none⟩
  return if result < stop then some (result,charged) else none

def jets (refs : Array Point) (p stop expected : Nat) (mixed : Bool) (cuts : Array Cut)
    (k native exactOffset : Point) (saved : Std.HashMap (Nat × Nat) Coefficients) :
    IO (Std.HashMap (Nat × Nat) Coefficients) := do
  let mut coeffs := #[]
  let mut cursor := 0
  let mut completed := 0
  let mut cache := saved
  for cut in cuts do
    let span := cut.n-completed
    let key := (cursor,span)
    if span == 0 || cursor+span ≥ refs.size || (cut.cursor != 0 && cut.cursor != cursor+span) then
      throw (IO.userError "invalid jump interval")
    if !cache.contains key then cache := cache.insert key (rowCoefficients refs p cursor span)
    coeffs := coeffs.push cache[key]!
    cursor := cut.cursor
    completed := cut.n
  IO.println s!"  visits={cuts.size} uniqueThroughPixel={cache.size} masks(period,inner)={alternatives}"
  if mixed then
    for w in combinations do
      let trial := fun (m : Nat) =>
        (jetTrial refs k native cuts coeffs p stop w (0,m)).map (·.1)
      let a := trial 0
      let b := trial 1
      IO.println s!"  ref/dc/lin/square/eval={w.reference}/{w.offset}/{w.linear}/{w.quadratic}/{w.arithmetic} linear={a} square={b} match={a == some expected}/{b == some expected}"
    (← IO.getStdout).flush
    return cache
  for keep in [24,48,53,64,96,0] do
    for recorded in [true,false] do
      let dc := if recorded then native else exactOffset
      let mut results := #[]
      let mut charges := #[]
      for policy in alternatives do
        let ans := jetTrial refs k dc cuts coeffs p stop (uniform keep) policy
        results := results.push (ans.map (·.1))
        charges := charges.push (ans.map (·.2))
      let matchesDirect := results.map (· == some expected)
      IO.println s!"  keep={keep} nativeDc={recorded} results={results} matches={matchesDirect} products={charges}"
    (← IO.getStdout).flush
  return cache

inductive RowMode where
  | summary | deep | strict | repair | jet | mix
  deriving BEq

def checkRows (path : String) (p : ℕ) (mode : RowMode) : IO Unit := do
  let f ← IO.FS.Handle.mk path .read
  let (tag,h) ← numbers (← f.getLine)
  unless tag == "rows1" && h.size == 4 && h[0]! == 256 && h[1]! == 256 && h[2]! > 1 &&
      h[2]! ≤ 1000000 && h[3]! > 0 && h[3]! < 2^32 do throw (IO.userError "row header")
  let entries := h[2]!.toNat
  let cap := h[3]!.toNat
  let box ← corners
  let ref := coordinate box 128 128
  let center := encode p ref
  let mut refs := #[zero]
  let mut d := zero
  for _ in [1:entries] do
    d := deriv p refs.back! d
    refs := refs.push (update p center refs.back!)
  IO.println s!"{path} grid={p}"
  let mut cache : Std.HashMap (Nat × Nat) Coefficients := {}
  for (x,y,expected) in witnesses do
    let (kind,v) ← numbers (← f.getLine)
    unless kind == "pixel" && v.size == 6 && v[0]! == x && v[1]! == y do
      throw (IO.userError "pixel identity")
    let c := coordinate box x y
    let dc := pair v 2
    let exact := sub c ref
    unless close dc exact (mag exact) do throw (IO.userError s!"coordinate {x} {y}")
    let mut n : ℕ := 0
    let mut cursor : ℕ := 0
    let mut delta : Parameter := ⟨0,0⟩
    let mut reference : Parameter := ⟨0,0⟩
    let mut cuts : Array Cut := #[]
    let mut rows := 0
    let mut tail := false
    let mut escaped := false
    let mut atEnd := 0
    repeat
      let (event,a) ← numbers (← f.getLine)
      unless a.size > 0 && a[0]! == n && n ≤ cap && (!escaped || event == "end") do
        throw (IO.userError s!"discontinuous event {event} at {n}")
      match event with
      | "at" =>
        unless !tail && rows == 0 && a.size == 6 && a[1]! > 0 do throw (IO.userError "AT")
        n := n+a[1]!.toNat
        delta := pair a 2
        atEnd := n
        -- In exact arithmetic the initial AT return is Z + D*dc.
        -- Later returns depend on the rounded state in transformed space.
        let first := if cuts.isEmpty && n+1 == entries then
            some (add (decode p refs.back!) (mul (decode p d) dc)) else none
        cuts := cuts.push ⟨n,0,delta,first⟩
      | "row" =>
        unless !tail && a.size == 42 && a[1]! > 0 && a[2]! ≥ 0 && a[3]! ≥ 0 && a[3]! < a[4]!
            do throw (IO.userError "row layout")
        let start := pair a 9
        let finish := pair a 13
        let coeff := pair a 17
        let offset := pair a 21
        let input := pair a 25
        let prepared := pair a 29
        let result := pair a 33
        let z := pair a 37
        let prep := mul input (add (two start) input)
        let out := add (mul prepared coeff) (mul dc offset)
        let reset := mag z < mag result || a[3]!+1 ≥ a[4]!
        let allowed := mag dc < scalar a 7 && mag prepared < scalar a 5
        unless allowed && mag (sub delta input) == 0 && a[41]! == (if reset then 1 else 0) &&
            close prepared prep (mag input*(2*mag start+mag input)) &&
            close result out (mag prepared*mag coeff+mag dc*mag offset) &&
            close z (add result finish) (mag finish+mag result) do
          throw (IO.userError s!"invalid LA decision or operands at {n}")
        cursor := cursor+a[1]!.toNat
        unless cursor < entries && close start reference (mag start+mag reference) &&
            close finish (decode p refs[cursor]!) (mag finish) do
          throw (IO.userError s!"reference discontinuity at {n} cursor={cursor}")
        n := n+a[1]!.toNat
        rows := rows+1
        if reset then cursor := 0
        reference := if reset then ⟨0,0⟩ else finish
        delta := if reset then z else result
        let exactRow := add (mul prep coeff) (mul dc offset)
        cuts := cuts.push ⟨n,cursor,delta,some (if reset then add exactRow finish else exactRow)⟩
      | "tail" =>
        unless !tail && a.size == 10 && a[1]! == cursor && mag (sub (pair a 2) delta) == 0 &&
            mag (sub (pair a 6) reference) == 0 do throw (IO.userError s!"handoff {n}")
        tail := true
      | "step" =>
        unless tail && a.size == 20 && n < cap && cursor+1 < entries && a[1]! == cursor+1 do
          throw (IO.userError s!"scalar cursor {n}")
        let nextRef := pair a 2
        let result := pair a 6
        let z := pair a 10
        let norm := scalar a 14
        let diff := scalar a 16
        let out := add (mul delta (add (two reference) delta)) dc
        escaped := norm > 256
        let reset := !escaped && n+1 < cap && (norm < diff || cursor+1 ≥ entries-1)
        unless a[18]! == (if reset then 1 else 0) && a[19]! == (if escaped then 1 else 0) &&
            close result out (mag delta*(2*mag reference+mag delta)+mag dc) &&
            close z (add nextRef result) (mag nextRef+mag result) &&
            close nextRef (decode p refs[cursor+1]!) (mag nextRef) &&
            |norm - normSq z| * 2^45 ≤ norm && |diff - normSq result| * 2^45 ≤ diff do
          throw (IO.userError s!"invalid scalar decision or operands at {n}")
        if !escaped then n := n+1
        cursor := if reset then 0 else cursor+1
        reference := if reset then ⟨0,0⟩ else nextRef
        delta := if reset then z else result
      | "end" =>
        unless tail && a.size == 1 && (escaped || n == cap) && !cuts.isEmpty do
          throw (IO.userError "premature termination")
        break
      | _ => throw (IO.userError s!"unknown event {event}")
    let k := encode p c
    -- A continuation that cannot resolve within the extra budget
    -- is a miss. Do not use the independently checked count to stop.
    let stop := min cap (n+512)
    let resumed := resumeAt refs k p stop cuts.back!
    IO.println s!"{x},{y} AT={atEnd} rows={rows} handoff={cuts.back!.n} count={n} exactTail={resumed} direct={expected}"
    (← IO.getStdout).flush
    if mode == .strict && n != expected then throw (IO.userError s!"wrong count at ({x},{y})")
    if mode == .jet || mode == .mix then
      cache ← jets refs p stop expected (mode == .mix) cuts k (encode p dc) (encode p exact) cache
    if mode == .repair then
      for keep in [true,false] do
        for method in [Method.linear,.split 64,.quadratic,.scalar] do
          -- Keep the four other pixels as negative controls for the
          -- proposed correction, including previously matching counts.
          if n == expected && (keep || (method != .quadratic && method != .scalar)) then continue
          let result ← repairTrial refs (encode p dc) k cuts p atEnd stop keep method
          IO.println s!"  keepAT={keep} {repr method} continuation={result} directMatch={result == some expected}"
          (← IO.getStdout).flush
    if mode == .deep && n != expected then
      let shifted := encode p (add ref dc)
      let dcOnly := resumeAt refs shifted p stop ⟨0,0,⟨0,0⟩,none⟩
      let mut prev := expected
      let mut before := cuts[0]!
      IO.println s!" rounded dc only={dcOnly}"
      for cut in cuts do
        let result := resumeAt refs k p stop cut
        if result != prev then
          let exactRow := cut.idealRow.map fun v => resumeAt refs k p stop {cut with δ := v}
          let rebuilt := if cut.cursor > before.cursor &&
              cut.cursor-before.cursor == cut.n-before.n then
            let (linear,quadratic,scalar) := rebuild refs dc p before cut
            let test := fun v => resumeAt refs k p stop {cut with δ := v}
            some (test linear,test quadratic,test scalar)
            else none
          IO.println s!" at={cut.n} cursor={cut.cursor} continuation={result} idealRow={exactRow} linear,quadratic,scalar={rebuilt}"
          (← IO.getStdout).flush
        prev := result
        before := cut
  unless (← f.readToEnd).trimAscii.isEmpty do throw (IO.userError "trailing events")

end PixelStudy

def main (args : List String) : IO Unit := do
  if let mode :: view :: bits :: rest := args then
    if ["--witnesses","--builders","--require-v2","--formats"].contains mode then
      let some [v,p] := [view,bits].mapM String.toNat? | throw (IO.userError "arguments")
      unless rest.length == (if mode == "--witnesses" then 0 else if mode == "--formats" then 2 else 1) do
        throw (IO.userError "expected --witnesses VIEW GRID or --builders|--require-v2 VIEW GRID DIR or --formats VIEW GRID REPLAY NATIVE")
      PixelStudy.checkBuilders v p rest.head? rest[1]? (mode == "--require-v2")
      return
  if let ["--paired",dir,view,bits,cap] := args then
    let some [v,p,n] := [view,bits,cap].mapM String.toNat? | throw (IO.userError "arguments")
    unless [5,11,14].contains v && p ≥ 128 && n > 0 do throw (IO.userError "preset or grid")
    PixelStudy.compareRaster dir v p n
    return
  if let ["--require-correct",path] := args then
    PixelStudy.checkRows path 3008 .strict
    return
  if let [opt,path,bits] := args then
    if opt == "--jets" || opt == "--mix" then
      let some p := bits.toNat? | throw (IO.userError "grid")
      if p < 2752 || p > 16384 then throw (IO.userError "grid out of range")
      PixelStudy.checkRows path p (if opt == "--mix" then .mix else .jet)
      return
  if let ["--repair",path,bits] := args then
    let some p := bits.toNat? | throw (IO.userError "grid")
    if p < 2752 || p > 16384 then throw (IO.userError "grid out of range")
    PixelStudy.checkRows path p .repair
    return
  if let "--rows" :: dir :: rest := args then
    let some p := (rest.headD "3008").toNat? | throw (IO.userError "grid")
    if p < 2752 || p > 16384 then throw (IO.userError "grid out of range")
    for guard in [0,8,16] do
      for builder in ["v3","v2"] do
        PixelStudy.checkRows s!"{dir}/rows-{builder}-{guard}.txt" p (if guard == 0 then .deep else .summary)
    return
  let path :: rest := args | throw (IO.userError "direct-raster-11-1-64-0.txt [rows]")
  let a ← PixelStudy.corners
  let lines := (← IO.FS.readFile path).trimAscii.toString.splitOn "\n"
  let some count := (rest.headD "5").toNat? | throw (IO.userError "row count")
  if rest.length > 1 || count == 0 || count > PixelStudy.witnesses.length ||
      lines.length != PixelStudy.witnesses.length then throw (IO.userError "expected five witnesses")
  for l in lines.take count, witness in PixelStudy.witnesses do
    let some [x,y,p,old,new,old2,new2] := (l.trimAscii.toString.splitOn " ").mapM String.toNat?
      | throw (IO.userError "witness")
    if p != 2752 || (x,y,new) != witness || old != old2 || new != new2 then
      throw (IO.userError "inconsistent MPIR pair")
    for g in [p,p+256] do
      let stop := new+32
      let (u,v,uncertain,peak) ← PixelStudy.replay (PixelStudy.coordinate a x y) g stop
      let ok := u == old && v == new && uncertain == stop
      IO.println s!"{x},{y} p={g} old={u}/{old} current={v}/{new} firstAmbiguous={if uncertain == stop then none else some uncertain} peakBits={peak} match={ok}"
      (← IO.getStdout).flush
      if !ok then throw (IO.userError "unresolved pixel")
