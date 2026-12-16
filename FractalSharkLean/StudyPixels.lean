import FractalSharkProofs.ReferenceOrbit.LAv3Viewport
import FractalSharkProofs.ReferenceOrbit.LAv3SavedGrid
import FractalSharkProofs.ReferenceOrbit.LAv3Attribution
import FractalSharkProofs.ReferenceOrbit.LAv3Jet
import FractalSharkProofs.ReferenceOrbit.LAv3JetRoute
import FractalSharkProofs.ReferenceOrbit.LAv3Rebuild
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
  (LAv3.Attribution.panel view).map fun (w,x,y,n) =>
    (w,x,y,if n == 2147483646 then .capped else .escaped n)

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

-- The independent reference and critical return are shared across all
-- four geometries. The reference remains the preset center. Each pixel
-- argument is floored independently, including after a saved-box swap.
def locations (file native : String) (p : Nat) : IO Unit := do
  let (saved,_,cap) ← LAv3.SavedGrid.read file true
  if cap != 2147483646 || p < 23104 then throw (IO.userError "need View 14 and ≥23104 bits")
  let a ← preset 14
  let base : LAv3.Viewport.Box :=
    ⟨(a[0]!+a[2]!)/2,(a[1]!+a[3]!)/2,max (a[2]!-a[0]!) (a[3]!-a[1]!)/2⟩
  if |saved.radius-base.radius| * 2^50 ≥ base.radius ||
      (|saved.x-base.x|+|saved.y-base.y|)*2^160 ≥ base.radius then
    throw (IO.userError "unexpected saved location")
  let center := encode p (coordinate a 128 128)
  let scale := 18200
  let period := 116694
  let model ← buildReturn p scale period center
  let stem := s!"{native}/native-14-256-{cap}-GpuHDRx64PerturbedLAv"
  let left ← IO.FS.readBinFile (stem++"2.bin")
  let right ← IO.FS.readBinFile (stem++"3.bin")
  if left.size != 65536*8 || right.size != left.size then throw (IO.userError "frame size")
  let count := fun (b : ByteArray) i => Id.run do
    let mut n := 0
    for j in [:8] do n := n+(b[8*i+j]!.toNat <<< (8*j))
    return n
  let mut changed := 0
  let mut resolved := 0
  for (x,y) in LAv3.SavedGrid.panel do
    let v2 := count left (y*256+x)
    let v3 := count right (y*256+x)
    if v2 == v3 || max v2 v3 > cap then throw (IO.userError "changed corpus")
    let mut values := #[]
    for box in [base,saved,LAv3.SavedGrid.cross base saved,LAv3.SavedGrid.cross saved base] do
      let (u,v) := LAv3.Viewport.location box ((x:ℚ)/128-1) (1-(y:ℚ)/128)
      let c : Parameter := ⟨u,v⟩
      if box == base && (u != (coordinate a x y).x || v != (coordinate a x y).y) then
        throw (IO.userError "inconsistent normalization")
      let (done,clear) ← iterateReturn p scale period cap center (encode p c) model
      let verdict := classify cap cap done clear
      if verdict == .unresolved then throw (IO.userError s!"unresolved geometry {x},{y} at {clear}")
      values := values.push done
      resolved := resolved+1
    if values[0]! != values[1]! then changed := changed+1
    IO.println s!"geometry x={x} y={y} reloadIsThird={LAv3.SavedGrid.third.contains (x,y)} v2={v2} v3={v3} preset/saved/radiusOnly/centerOnly={values}"
    (← IO.getStdout).flush
  IO.println s!"geometry cases={resolved} physicalChanges={changed}"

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

namespace Branch
open LAv3.JetRoute

-- The trace contains accepted rows, not an entire table. Index their
-- union by physical cursor and level. A missing row can *only* force
-- a descent. In particular no decision looks at a future pixel state.
structure Row where
  span : Nat
  last : Bool
  threshold : Nat
  thresholdC : Nat
  start : Point
  finish : Point
  coeff : Point
  offset : Point
  exact : Coefficients
  deriving Inhabited

structure Archive where
  levels : Nat := 0
  rows : Std.HashMap (Nat × Nat) Row := {}
  rawSteps : Nat := 0
  sourceSteps : Nat := 0
  deriving Inhabited

def scalarGrid (p : Nat) (x : ℚ) : Nat := (encode p ⟨x,0⟩).x.toNat

def remember (book : Archive) (refs : Array Point) (p cursor : Nat) (a : Array Int) : IO Archive := do
  let span := a[1]!.toNat
  let level := a[2]!.toNat+1
  let key := (cursor,level)
  let last := a[3]!+1 == a[4]!
  let z := scalarGrid p (scalar a 5)
  let c := scalarGrid p (scalar a 7)
  let start := encode p (pair a 9)
  let finish := encode p (pair a 13)
  let coeff := encode p (pair a 17)
  let offset := encode p (pair a 21)
  if z == 0 || c == 0 || span == 0 || cursor+span ≥ refs.size then
    throw (IO.userError "bad threshold, span or grid too coarse")
  let books := {book with sourceSteps := book.sourceSteps+span}
  if let some old := book.rows[key]? then
    let same := fun (x y : Point) => x.x == y.x && x.y == y.y
    if old.span != span || old.last != last || old.threshold != z || old.thresholdC != c ||
        !same old.start start || !same old.finish finish || !same old.coeff coeff ||
        !same old.offset offset then throw (IO.userError "row identity changes across pixels")
    return books
  let row : Row := ⟨span,last,z,c,start,finish,coeff,offset,rowCoefficients refs p cursor span⟩
  return {books with
    levels := max level book.levels
    rows := book.rows.insert key row
    rawSteps := book.rawSteps+span-1}

structure Seed where
  x : Nat
  y : Nat
  initialCount : Nat
  initialDelta : Point
  observed : Point
  exact : Point
  itinerary : Array (Nat × Nat × Bool)

inductive Mode | linear | square | select | widen | refuse
  deriving BEq, Repr

structure Plan where
  label : String
  bits : Nat
  mode : Mode
  threshold : Nat := 0
  squareBits : Nat := 0
  rebuild : Bool := false
  reload : Bool := false
  geometric : Bool := false
  accurateTail : Bool := false

-- Offset, reference, coefficient construction and state rounding are
-- varied independently. Width 48 represents a bit budget only. It does
-- not emulate the orders of arithmetic in an actual 2x32 kernel.
-- Cross all three independent substitutions with and without the
-- prepared-square term. Keep the source arithmetic on every other axis.
def factorial : List Plan :=
  (List.range 8).flatMap fun k =>
    [Mode.linear,.square].map fun m =>
      {label := s!"cross{k}q{(m == .square).toNat}", bits := 53, mode := m,
       squareBits := 8, rebuild := k.testBit 0, reload := k.testBit 1, geometric := k.testBit 2}

def selective : List Plan :=
  [16,24,32,40,48,56,64,72,80].flatMap fun b =>
    [Mode.select,.widen,.refuse].map fun m =>
      {label := s!"risk{b}-{if m == .widen then "wide" else if m == .refuse then "split" else "square"}",
       bits := if m == .widen then 24 else 53, mode := m, threshold := b, squareBits := 8,
       rebuild := true, reload := true, geometric := true}

def plans : List Plan :=
  [⟨"source53",53,.linear,0,0,false,false,false,false⟩,
   {label := "offset", bits := 53, mode := .linear, geometric := true},
   {label := "reference", bits := 53, mode := .linear, reload := true},
   {label := "rebuilt", bits := 53, mode := .linear, rebuild := true},
   {label := "tail", bits := 53, mode := .linear, accurateTail := true},
   {label := "fullGrid", bits := 0, mode := .linear, geometric := true,
     reload := true, rebuild := true, accurateTail := true},
   {label := "gridSquare", bits := 0, mode := .square, geometric := true,
     reload := true, rebuild := true, accurateTail := true},
   {label := "refuse32", bits := 53, mode := .refuse, threshold := 32},
   {label := "retry32", bits := 24, mode := .widen, threshold := 32}] ++
  [24,44,48,53].flatMap (fun n =>
    [{label := s!"linear{n}", bits := n, mode := .linear, rebuild := true, geometric := true, reload := true},
     {label := s!"square{n}", bits := n, mode := .square, squareBits := 8, rebuild := true,
       geometric := true, reload := true}]) ++
  [8,16,53].map (fun b =>
    {label := s!"storedQ{b}", bits := 53, mode := .square, squareBits := b}) ++
  [16,24,32,40,48,56].map (fun b =>
    {label := s!"select{b}", bits := 53, mode := .select, threshold := b, squareBits := 8})

def prepare (p bits : Nat) (z delta : Point) : Point :=
  let r := trim bits
  let a := r z
  r (narrow p (cmul delta (r (plus (plus a a) delta))))

structure Trial where
  outcome : Option Nat
  usage : Ledger
  resets : Nat
  missing : Nat
  rejected : Nat
  decisions : Array (Nat × Nat × Bool)
  deriving Inhabited

-- Candidate thresholds are tested on their own prepared inputs. The
-- original cursor/delta remain live until the winning evaluation commits.
def trial (p cap : Nat) (refs : Array Point) (book : Archive) (seed : Seed)
    (startAtCapture : Bool) (plan : Plan) : Trial := Id.run do
  let src := if plan.geometric then seed.exact else seed.observed
  let dc := trim plan.bits src
  let mut delta := if startAtCapture then trim plan.bits seed.initialDelta else zero
  let mut pos : Position := ⟨if startAtCapture then seed.initialCount else 0,0,book.levels⟩
  let mut used : Ledger := default
  let mut missing := 0
  let mut rejected := 0
  let mut resets := 0
  let mut decisions := #[]
  while pos.level > 0 && pos.count < cap do
    let some row := book.rows[(pos.cursor,pos.level)]?
      | missing := missing+1
        pos := descend pos
        continue
    used := {used with probes := used.probes+1}
    let z := if plan.reload then refs[pos.cursor]! else row.start
    let finish := if plan.reload then refs[pos.cursor+row.span]! else row.finish
    let cz := if plan.rebuild then row.exact.a else row.coeff
    let cc := if plan.rebuild then row.exact.b else row.offset
    let coeff := {row.exact with a := cz, b := cc}
    let w := {uniform plan.bits with quadratic := plan.squareBits}
    let u := prepare p plan.bits z delta
    if !ready pos cap refs.size row.span || size dc ≥ row.thresholdC || size u ≥ row.threshold then
      rejected := rejected+1
      pos := descend pos
      continue
    let linear := jump p w (mask 0) coeff z delta dc
    let risk := !small p plan.threshold (size coeff.xx) (size u) (size linear)
    if risk && plan.mode == .refuse then
      rejected := rejected+1
      pos := descend pos
      continue
    let wide := plan.mode == .widen && risk
    let sq := plan.mode == .square || (plan.mode == .select && risk) || wide
    let width := if wide then 53 else plan.bits
    let offset := if wide then trim 53 src else dc
    if wide then
      used := {used with wide := used.wide+1}
      if size offset ≥ row.thresholdC || size (prepare p 53 z delta) ≥ row.threshold then
        rejected := rejected+1
        pos := descend pos
        continue
    let out := if sq then jump p (if wide then uniform 53 else w) (mask 1) coeff z delta offset else linear
    let complete := trim width (plus (trim width finish) out)
    let reset := row.last || size complete < size out
    delta := if reset then complete else out
    decisions := decisions.push (pos.count,row.span,reset)
    pos := commit pos row.span reset
    if reset then resets := resets+1
    used := {used with accepted := used.accepted+1, squares := used.squares+sq.toNat}
  -- A limited suffix is deliberately unresolved if it cannot reach
  -- either a strict escape or the true frame cap. It never re-enters LA.
  let bits := if plan.accurateTail then 0 else plan.bits
  let offset := if plan.accurateTail then seed.exact else dc
  let mut count := pos.count
  let mut cursor := pos.cursor
  let mut escaped := false
  let stop := min cap (count+refs.size)
  while count < stop do
    if cursor+1 ≥ refs.size then break
    let step := trim bits (plus (prepare p bits refs[cursor]! delta) offset)
    let z := trim bits (plus (trim bits refs[cursor+1]!) step)
    used := {used with tail := used.tail+1}
    if square z > (256 <<< (2*p) : Nat) then
      escaped := true
      break
    count := count+1
    if count < cap && (cursor+2 ≥ refs.size || square z < square step) then
      cursor := 0
      delta := z
    else
      cursor := cursor+1
      delta := step
  let outcome := if escaped || count == cap then some count else none
  return ⟨outcome,used,resets,missing,rejected,decisions⟩

-- These are scalar-equivalent sensitivity units. One scalar attempt
-- costs four quarter units. Extra builds are charged separately since
-- the trace cannot identify the full table's fan-out or resident bytes.
def report (book : Archive) (refs : Array Point) (p cap : Nat)
    (seeds : Array (Seed × Nat)) : IO Unit := do
  IO.println s!"dynamic distinct={book.rows.size} buildSteps={book.rawSteps} acceptedSpan={book.sourceSteps} levels={book.levels}"
  if book.rows.isEmpty || seeds.size != witnesses.length then throw (IO.userError "incomplete dynamic sample")
  for captured in [true,false] do
    let mut base := #[]
    let mut first : Ledger := default
    for plan in plans ++ factorial ++ selective do
      let mut used : Ledger := default
      let mut changed := 0
      let mut historical := 0
      let mut resets := 0
      let mut missing := 0
      let mut reject := 0
      let mut exact := 0
      let mut unresolved := 0
      let mut values := #[]
      for (seed,truth) in seeds, i in [:seeds.size] do
        let t := trial p cap refs book seed captured plan
        used := LAv3.JetRoute.add used t.usage
        if plan.label == "source53" then base := base.push t.decisions
        if t.decisions != base[i]! then changed := changed+1
        if captured && t.decisions != seed.itinerary then historical := historical+1
        resets := resets+t.resets
        missing := missing+t.missing
        reject := reject+t.rejected
        if t.outcome == some truth then exact := exact+1
        if t.outcome.isNone then unresolved := unresolved+1
        values := values.push (t.outcome.getD (cap+1))
      -- An absent archived row still required a lookup. Charge the
      -- exponent selector at one additional probe for every available
      -- row on a guarded route, even if a threshold could reject first.
      -- Keep the original counts visible separately for recalibration.
      let guarded := plan.mode == .select || plan.mode == .widen || plan.mode == .refuse
      let checks := if guarded then used.probes else 0
      let billed := LAv3.JetRoute.priced used missing checks
      if plan.label == "source53" then first := billed
      let rates : List Ledger := [⟨1,4,2,4,4⟩,⟨2,6,8,12,4⟩]
      let ratios := rates.map fun r =>
        (1000*charge r billed + charge r first - 1)/(max 1 (charge r first))
      let room := rates.map fun r =>
        deadline (charge r first) (charge {r with squares := 0} billed) used.squares
      IO.println s!"branch startAT={captured} plan={plan.label} matches={exact} unknown={unresolved} pathChanges={changed} archivedChanges={historical} reset={resets} absent={missing} reject={reject} probes={used.probes} commits={used.accepted} squares={used.squares} wide={used.wide} tail={used.tail} checks={checks} billedProbes={billed.probes} permille={ratios} maxSquare={room} values={values}"
      (← IO.getStdout).flush

-- Freeze the selection and plans before computing any new direct
-- targets. The disagreement stratum excludes both the archived pixels
-- and all previously published builder witnesses. The other stratum
-- samples a 4 by 2 lattice independently of either renderer.
def disjoint (x y : Nat) :=
  !(witnesses.any (fun (a,b,_) => x == a && y == b) ||
    (LAv3.Attribution.panel 11).any (fun (_,a,b,_) => x == a && y == b))

def heldPlans := (plans ++ selective).filter fun q =>
  ["source53","storedQ8","linear53","square53","risk24-square","risk24-split",
    "risk24-wide","square24"].contains q.label

def holdout (source : String) (book : Archive) (refs : Array Point) (p cap : Nat) : IO Unit := do
  let stem := s!"{source}/native-11-256-{cap}-GpuHDRx64PerturbedLAv"
  let a ← IO.FS.readBinFile (stem++"2.bin")
  let b ← IO.FS.readBinFile (stem++"3.bin")
  if a.size != 65536*8 || b.size != a.size then throw (IO.userError "control frames")
  let read := fun (v : ByteArray) (i : Nat) => Id.run do
    let mut x := 0
    for j in [:8] do x := x+(v[8*i+j]!.toNat <<< (8*j))
    return x
  let mut changed := #[]
  for i in [:65536] do
    if read a i != read b i && disjoint (i%256) (i/256) then changed := changed.push i
  let controls := (Array.range 8).map fun i => (64+128*(i/4))*256+32+64*(i%4)
  if heldPlans.length != 8 || changed.size != 16 ||
      controls.any (fun i => changed.contains i || !disjoint (i%256) (i/256)) then
    throw (IO.userError "holdout population changed")
  let box ← preset 11
  let ref := coordinate box 128 128
  for indices in [changed,controls] do
    let mut scores := Array.replicate heldPlans.length 0
    let mut unknown := scores
    let mut usage : Array Ledger := Array.replicate heldPlans.length default
    let mut native := (0,0)
    for i in indices do
      let x := i%256
      let y := i/256
      let c := coordinate box x y
      let exact := encode p (sub c ref)
      -- No archived AT or DC exists for these controls. All trials
      -- begin at z0 and derive their own finite-precision offset.
      let seed : Seed := ⟨x,y,0,zero,exact,exact,#[]⟩
      let runs := heldPlans.map (trial p cap refs book seed false)
      let (_,n,u,_) ← replay c p cap
      if classify cap cap n u == .unresolved then throw (IO.userError s!"unclear pixel {x},{y}")
      let left := read a i
      let right := read b i
      native := (native.1+(left == n).toNat,native.2+(right == n).toNat)
      for r in runs, j in [:runs.length] do
        scores := scores.modify j (·+(r.outcome == some n).toNat)
        unknown := unknown.modify j (·+r.outcome.isNone.toNat)
        usage := usage.modify j (LAv3.JetRoute.add r.usage)
      IO.println s!"held x={x} y={y} v2/v3={left}/{right} direct={n} proposals={runs.map (·.outcome.getD (cap+1))}"
      (← IO.getStdout).flush
    IO.println s!"held n={indices.size} native={native}"
    for q in heldPlans, j in [:heldPlans.length] do
      let s := usage[j]!
      IO.println s!"  strategy={q.label} hits={scores[j]!} unresolved={unknown[j]!} probes={s.probes} rows={s.accepted} corrections={s.squares} scalar={s.tail}"
    (← IO.getStdout).flush

namespace Reconstruction

-- The recorded hierarchy supplies intervals and thresholds. Only the
-- coefficients are replaced. Each real/imaginary component is truncated
-- independently after a complex product and after an addition. Widths
-- are precision budgets, not emulations of hardware FMA or double-float.
structure Format where
  input : Nat
  arithmetic : Nat
  leaf : Nat
  deriving Repr

-- Width zero uses all grid bits. The first configuration is the serial
-- high-precision control. The last group varies only the cut order.
def formats : List Format :=
  [⟨0,0,0⟩,⟨24,24,0⟩,⟨44,44,0⟩,⟨48,48,0⟩,⟨53,53,0⟩,⟨53,64,0⟩,⟨53,80,0⟩,
   ⟨64,53,0⟩,⟨64,64,0⟩,⟨80,80,0⟩,⟨0,53,0⟩,⟨53,0,0⟩,⟨0,0,64⟩,⟨53,53,64⟩,
   ⟨53,53,1024⟩,⟨64,64,64⟩,⟨80,80,64⟩]

def leaf (refs : Array Point) (p bits cursor length : Nat) : Coefficients := Id.run do
  let one : Point := ⟨scale p,0⟩
  let round := trim bits
  let mut a := one
  let mut b := one
  let mut q := zero
  for i in [cursor+1:cursor+length] do
    let times := fun v => round (narrow (p-1) (cmul refs[i]! v))
    q := round (plus (times q) (round (narrow p (cmul a a))))
    b := round (plus (times b) one)
    a := times a
  return ⟨a,b,q,zero,zero⟩

def merge (p bits : Nat) (l : Coefficients) (z : Point) (r : Coefficients) : Coefficients :=
  let round := trim bits
  let times := fun x => round (narrow (p-1) (cmul z x))
  let prod := fun x y => round (narrow p (cmul x y))
  let add := fun x y => round (plus x y)
  let a := times l.a
  let q := add (times l.xx) (prod l.a l.a)
  ⟨prod r.a a,add (prod r.a (times l.b)) r.b,
    add (prod r.a q) (prod r.xx (prod a a)),zero,zero⟩

structure Shape where
  row : Coefficients
  joins : Nat
  linearSpan : Nat
  squareSpan : Nat

-- A physical span n has n-1 reference multiplies after Prepare.
-- The split reference belongs to Composite, not to either child's Step.
def combine (refs : Array Point) (p bits blockSize : Nat) : Nat → Nat → Nat → Shape
  | 0, start, n => ⟨leaf refs p bits start n,0,2*(n-1),4*(n-1)⟩
  | depth+1, start, n =>
    if n ≤ blockSize || blockSize == 0 || n ≤ 1 then
      ⟨leaf refs p bits start n,0,2*(n-1),4*(n-1)⟩
    else
      let mid := n/2
      let l := combine refs p bits blockSize depth start mid
      let r := combine refs p bits blockSize depth (start+mid) (n-mid)
      ⟨merge p bits l.row refs[start+mid]! r.row, l.joins+r.joins+1,
       max l.linearSpan r.linearSpan+4,max l.squareSpan r.squareSpan+9⟩

-- Observations are supplied separately and only used for scoring. A
-- held observation must have the same direct count on two grids, a
-- different pixel from the five archived seeds and no duplicate record.
def labels (path : String) : IO (Nat × Array (Nat × Nat × Nat)) := do
  let lines ← IO.FS.lines path
  let some header := lines[0]? | throw (IO.userError "empty holdout")
  let [_,s] := header.trimAscii.toString.splitOn " grid=" | throw (IO.userError "holdout header")
  let some bits := s.toNat? | throw (IO.userError "holdout precision")
  let mut rows := #[]
  for line in lines do
    if !line.startsWith "held x=" then continue
    let ["held",x,y,_,n] := (line.splitOn " proposals=").head!.splitOn " "
      | throw (IO.userError "holdout fields")
    let some [i,j,k] := [x,y,n].mapM (fun v => (v.splitOn "=").getLast?.bind String.toNat?)
      | throw (IO.userError "holdout numbers")
    if !x.startsWith "x=" || !y.startsWith "y=" || !n.startsWith "direct=" ||
        i ≥ 256 || j ≥ 256 || k > 2880000 || !disjoint i j ||
        rows.any (fun t : Nat × Nat × Nat => (t.1,t.2.1) == (i,j)) then
      throw (IO.userError "holdout control")
    rows := rows.push (i,j,k)
  if rows.size != 24 || bits < 3008 then throw (IO.userError "incomplete holdout")
  return (bits,rows)

def run (book : Archive) (refs : Array Point) (p cap : Nat)
    (labels : Array (Nat × Nat × Nat)) : IO Unit := do
  if cap != 2880000 || book.rows.isEmpty then throw (IO.userError "wrong reconstruction frame")
  let coords ← preset 11
  let center := coordinate coords 128 128
  let make := fun ((x,y,k) : Nat × Nat × Nat) =>
    let dc := encode p (sub (coordinate coords x y) center)
    (Seed.mk x y 0 zero dc dc #[],k)
  let panel := (witnesses.toArray ++ labels).map make
  let plans := heldPlans.filter (fun q => ["linear53","risk24-square"].contains q.label)
  if plans.length != 2 then throw (IO.userError "missing reconstruction plan")
  let same := fun (x y : Point) => x.x == y.x && x.y == y.y
  for fmt in formats do
    let inputs := refs.map (trim fmt.input)
    let mut rows := book.rows
    let mut joins := 0
    let mut span := (0,0)
    let mut diff := (0,0,0)
    for ((cursor,level),r) in book.rows.toList do
      let t := combine inputs p fmt.arithmetic fmt.leaf (r.span.log2+1) cursor r.span
      joins := joins+t.joins
      span := (max span.1 t.linearSpan,max span.2 t.squareSpan)
      let c := t.row
      let lost := fun n a b => (!same (trim n a) (trim n b)).toNat
      diff := (diff.1+lost 53 c.a r.exact.a,diff.2.1+lost 53 c.b r.exact.b,
               diff.2.2+lost 8 c.xx r.exact.xx)
      if fmt.input+fmt.arithmetic+fmt.leaf == 0 &&
          !(same c.a r.exact.a && same c.b r.exact.b && same c.xx r.exact.xx) then
        throw (IO.userError "linear and sparse rebuild disagree")
      rows := rows.insert (cursor,level) {r with exact := c}
    let work := (2*book.rawSteps+2*joins,4*book.rawSteps+5*joins)
    for plan in plans do
      let mut hits := (0,0,0)
      let mut unresolved := 0
      let mut ledger : Ledger := default
      for (seed,target) in panel, i in [:panel.size] do
        let r := trial p cap refs {book with rows := rows} seed false plan
        let h := (r.outcome == some target).toNat
        if i < 5 then hits := (hits.1+h,hits.2)
        else if i < 21 then hits := (hits.1,hits.2.1+h,hits.2.2)
        else hits := (hits.1,hits.2.1,hits.2.2+h)
        unresolved := unresolved+r.outcome.isNone.toNat
        ledger := LAv3.JetRoute.add ledger r.usage
      IO.println s!"rebuild ref={fmt.input} calc={fmt.arithmetic} block={fmt.leaf} variant={plan.label} hits={hits} unknown={unresolved} changed={diff} rows={rows.size} internal={book.rawSteps} joins={joins} work={work} span={span} probes={ledger.probes} applications={ledger.accepted} squares={ledger.squares} tail={ledger.tail}"
      (← IO.getStdout).flush

end Reconstruction

end Branch

inductive RowMode where
  | summary | deep | strict | repair | jet | mix | branch | holdout (native : String)
  | construction (labels : Array (Nat × Nat × Nat))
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
  let collect := match mode with
    | .branch | .holdout _ | .construction _ => true
    | _ => false
  let mut book : Branch.Archive := {}
  let mut seeds : Array (Branch.Seed × Nat) := #[]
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
    let mut atDelta := zero
    let mut itinerary := #[]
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
        if mode == .branch then atDelta := encode p delta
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
        if collect then
          book ← Branch.remember book refs p cursor a
          itinerary := itinerary.push (n,a[1]!.toNat,reset)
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
    if mode == .branch then
      let seed : Branch.Seed := ⟨x,y,atEnd,atDelta,encode p dc,encode p exact,itinerary⟩
      seeds := seeds.push (seed,expected)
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
  if mode == .branch then Branch.report book refs p cap seeds
  if let .holdout input := mode then Branch.holdout input book refs p cap
  if let .construction labels := mode then Branch.Reconstruction.run book refs p cap labels

end PixelStudy

def main (args : List String) : IO Unit := do
  if let ["--construction",folder,bits,left,right] := args then
    let some p := bits.toNat? | throw (IO.userError "grid")
    if p < 3008 || p > 16384 then throw (IO.userError "grid out of range")
    let (a,x) ← PixelStudy.Branch.Reconstruction.labels left
    let (b,y) ← PixelStudy.Branch.Reconstruction.labels right
    if a == b || x != y then throw (IO.userError "need two agreeing grids")
    for builder in ["v2","v3"] do
      for guard in [0,8,16] do
        let controls := if guard == 0 then x else #[]
        PixelStudy.checkRows s!"{folder}/rows-{builder}-{guard}.txt" p (.construction controls)
    return
  if let ["--holdout",rows,native,bits] := args then
    let some p := bits.toNat? | throw (IO.userError "grid")
    if p < 3008 || p > 16384 then throw (IO.userError "holdout grid")
    PixelStudy.checkRows rows p (.holdout native)
    return
  if let ["--dynamic",folder,bits] := args then
    let some p := bits.toNat? | throw (IO.userError "grid")
    if p < 2752 || p > 16384 then throw (IO.userError "grid out of range")
    for builder in ["v2","v3"] do
      for guard in [0,8,16] do
        PixelStudy.checkRows s!"{folder}/rows-{builder}-{guard}.txt" p .branch
    return
  if let ["--locations",file,native,bits] := args then
    let some p := bits.toNat? | throw (IO.userError "grid")
    PixelStudy.locations file native p
    return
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
