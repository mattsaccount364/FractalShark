import FractalSharkProofs.ReferenceOrbit.LAv3Publication
import FractalSharkProofs.ReferenceOrbit.LAv3PairArithmetic
import FractalSharkProofs.ReferenceOrbit.LAv3Attribution
import Std.Data.HashMap

/-! Compare the paired 4K count planes against the independent CPU disk
oracle. Require two complete passes and preserve the three strata. Audit
host HDR64 replay and the integer fields of both LA tables separately. -/
namespace PublicationStudy
open FractalSharkProofs.ReferenceOrbit.LAv3.Publication
open FractalSharkProofs.ReferenceOrbit.GPU.Research.WindowPublication (distance)

def limit := 2147483646
def width := 3840
def height := 2160
def ensure (p : Bool) (s : String) : IO Unit :=
  unless p do throw (IO.userError s)

def nat (s : String) : IO Nat := do
  let some n := s.toNat? | throw (IO.userError s!"invalid natural {s}")
  return n

def rows (path : System.FilePath) (count : Nat) : IO (Array (Array String)) := do
  let file ← IO.FS.lines path
  ensure (file.size > 1) "empty input"
  (file.extract 1 file.size).mapM fun s => do
    let a := (s.trimAscii.toString.splitOn " ").toArray
    ensure (a.size == count) s!"malformed line {s}"
    return a

def word (a : ByteArray) (i : Nat) : Nat := Id.run do
  let mut v := 0
  for k in [:8] do
    v := v*256+a[8*i+7-k]!.toNat
  return v

structure Count where
  tag : String
  st : Nat
  direct : Nat
  truth : Nat
  deriving Inhabited, BEq

abbrev Samples := Std.HashMap Nat Count

/-- Recreate the host stratification from both complete count planes.
Keep only unmatched entries and the ordinals of selected controls.
Every cap crossing must occur, even if one were omitted in both passes. -/
def selection (st direct : ByteArray) (records : Samples) (cap : Nat) : IO Unit := do
  let mut equal := 0
  let mut control := #[]
  let mut different := #[]
  let mut crosses := 0
  for i in [:width*height] do
    let a := word st i
    let b := word direct i
    unless a ≤ cap && b ≤ cap do throw (IO.userError s!"invalid count at {i}")
    if a == b then
      if records.contains i then control := control.push equal
      equal := equal+1
    else if max a b == cap then
      ensure (records.contains i) s!"missing cap crossing at {i}"
      crosses := crosses+1
    else
      different := different.push (min a b,i)
  let strata := 32
  let escapes := min strata different.size
  ensure (equal ≥ strata && control.size == strata &&
    records.size == strata+escapes+crosses) "incomplete sample coverage"
  let ranked := different.qsort fun a b => a.1 < b.1 || a.1 == b.1 && a.2 < b.2
  for i in [:strata] do
    ensure (control[i]! == i*(equal-1)/(strata-1)) "incorrect control stratum"
  -- A corrected producer can remove all count differences. Require every
  -- remaining difference when fewer than 32 remain, including a singleton.
  for i in [:escapes] do
    let rank := if ranked.size < strata then i else i*(ranked.size-1)/(strata-1)
    ensure (records.contains ranked[rank]!.2) "incorrect disagreement stratum"
  IO.println s!"4K counts {width*height}, disagreements {different.size+crosses}, crossings {crosses}"

inductive Comparison where
  | publication
  | hierarchy (view : Nat)
  | transform (view : Nat)
  deriving BEq

structure Setup where
  cap : Nat
  grid : Nat
  schedule : Array (Nat × Nat)
  left : String
  right : String
  file : String
  labels : String
  finalLabel : String

def setup (kind : Comparison) : IO Setup := do
  let deep := #[(160,0),(640,0),(1280,0),(1536,0)]
  match kind with
  | .publication =>
    return ⟨limit,23872,deep,"st-v3.bin","direct-v3.bin","publication-oracle.txt","st direct","ms"⟩
  | .hierarchy view | .transform view =>
    let (cap,grid,schedule) ← match view with
      | 5 => pure (4718592,2368,#[(1920,0),(2176,0),(2368,0)])
      | 11 => pure (2880000,4544,#[(3200,0),(3840,0),(4544,0)])
      | 14 => pure (limit,23872,deep)
      | 28 => pure (1658880000,2368,#[(160,4),(640,6),(1280,8),(1536,10)])
      | _ => throw (IO.userError "expected a native view 5, 11, 14 or 28")
    let atStudy := kind == .transform view
    let report := if atStudy then s!"frame-{view}-transform.txt" else s!"frame-{view}-oracle.txt"
    return ⟨cap,grid,schedule,s!"frame-{view}-2.bin",s!"frame-{view}-3.bin",
      report,if atStudy then "on off" else "v2 v3","degree"⟩

-- Reconstruct both strata from the actual TestLAPair transitions. A
-- common hierarchy and identical encoded offsets are required before
-- assigning a change to the AT switch. An AT-only cap lacks a tail record.
structure Handoff where
  index : Nat
  count : Nat
  size : Nat
  offset : Array String
  deriving Inhabited

def transformSelection (dir : System.FilePath) (view cap grid : Nat)
    (v2 v3 : ByteArray) : IO Samples := do
  let mut on : Array Handoff := #[]
  let mut off : Array Handoff := #[]
  let stride := 4093
  for line in ← IO.FS.lines (dir / s!"steps-{view}.txt") do
    let r := (line.trimAscii.toString.splitOn " ").toArray
    ensure ((r.size == 60 || r.size == 16) && r[0]! == "3" && r[1]! == "3" &&
      (r[2]! == "0" || r[2]! == "1")) "bad AT sample record"
    let enabled := r[2]! == "1"
    let index ← nat r[3]!
    let size ← nat r[5]!
    let after ← nat r[6]!
    let rowsDone ← nat r[7]!
    let count ← nat r[9]!
    ensure (index == (if enabled then on.size else off.size)*stride && index < width*height &&
      r[4]! == toString cap && size > 0 && after ≤ rowsDone && rowsDone ≤ count && count ≤ cap &&
      (enabled || after == 0) && (!enabled || word v3 index == count) &&
      (rowsDone == cap) == (r.size == 16)) "incomplete AT handoff"
    if r.size == 60 then
      for i in [16,19] do
        let some e := r[i]!.toInt? | throw (IO.userError "HDR exponent")
        for j in [i+1,i+2] do
          let some x := FractalSharkProofs.ReferenceOrbit.LAv3.PairArithmetic.decode (← nat r[j]!)
            | throw (IO.userError "nonfinite offset")
          ensure (x == 0 || (e ≤ 3 && 149 ≤ (grid:Int)+e)) "offset grid is too coarse"
    let record : Handoff := ⟨index,count,size,r.extract 16 22⟩
    if enabled then on := on.push record else off := off.push record
  ensure (on.size == off.size && on.size == (width*height+stride-1)/stride) "missing handoff"
  let mut shared := #[]
  let mut different := #[]
  let mut control := #[]
  for i in [:on.size] do
    let x := on[i]!
    let y := off[i]!
    ensure (x.index == y.index && x.size == y.size && x.offset == y.offset) "unpaired handoff"
    if x.offset.isEmpty then
      ensure (x.count == cap && y.count == cap) "missing scalar input"
    else if x.count == y.count then
      if x.count < cap then control := control.push i
    else if word v2 x.index == x.count then shared := shared.push i
    else different := different.push i
  IO.println s!"AT changes {shared.size+different.size}/{on.size}, shared by v2 and v3 {shared.size}"
  let mut selected : Samples := {}
  for (group,maximum,label) in [(shared,32,"shared"),(different,32,"different"),(control,8,"control")] do
    let n := min group.size maximum
    for j in [:n] do
      let i := group[j*(group.size-1)/(n-1)]!
      let x := on[i]!
      let y := off[i]!
      selected := selected.insert x.index ⟨label,x.count,y.count,0⟩
      selected := selected.insert (x.index+width*height) ⟨"pair-"++label,x.count,y.count,0⟩
  return selected

/-- Check coverage of the actual 4K planes independently of the export.
An overlap or a timeout only consumes a precision tier. Require two
distinct completed tiers on every pixel, in the declared order. -/
def load (path planes : System.FilePath) (kind : Comparison) : IO Samples := do
  let spec ← setup kind
  let cap := spec.cap
  let left ← IO.FS.readBinFile (planes / spec.left)
  let right ← IO.FS.readBinFile (planes / spec.right)
  ensure (left.size == width*height*8 && right.size == left.size) "unexpected 4K layout"
  let expected ← match kind with
    | .transform v => some <$> transformSelection planes v cap spec.grid left right
    | _ => pure none
  let file := path / spec.file
  let header := s!"group index x y {spec.labels} accuracy grid verdict prefix scalar blocks longest rebases errorExp {spec.finalLabel}"
  let raw ← IO.FS.lines file
  ensure (raw.size > 1 && raw[0]!.trimAscii.toString == header) "incorrect comparison or report header"
  let mut samples : Samples := {}
  let mut confirmed : Samples := {}
  let mut consumed : Std.HashMap Nat Nat := {}
  let mut overlaps := 0
  for r in ← rows file 16 do
    let i ← nat r[1]!
    let x ← nat r[2]!
    let y ← nat r[3]!
    ensure (x < width && y < height && y*width+x == i) "pixel coordinate mismatch"
    let a ← nat r[4]!
    let b ← nat r[5]!
    let p ← nat r[6]!
    let n ← nat r[9]!
    let key := if r[0]!.startsWith "pair-" then i+width*height else i
    let attempt := consumed.getD key 0
    let some (precision,degree) := spec.schedule[attempt]? | throw (IO.userError "extra attempt")
    let last ← nat r[15]!
    ensure (p == precision && (kind == .publication || last == degree) &&
      !confirmed.contains key && r[14]!.toInt?.isSome) "wrong precision, degree or repeated result"
    consumed := consumed.insert key (attempt+1)
    let tag := r[0]!
    if let some pairs := expected then
      ensure (pairs[key]? == some ⟨tag,a,b,0⟩) "unexpected transform comparison"
    else
      ensure (key == i && a == word left i && b == word right i &&
        tag == (if a == b then "control" else if max a b == cap then "crossing" else "escape"))
        "wrong plane counts or stratum"
    let status := r[8]!
    ensure (a ≤ cap && b ≤ cap &&
      r[7]! == toString spec.grid &&
      ["escaped","capped","budget","overlap"].contains status &&
      (if status == "capped" then n == cap else n < cap)) "invalid report row"
    let scalar ← nat r[10]!
    let blocks ← nat r[11]!
    let longest ← nat r[12]!
    let rebases ← nat r[13]!
    let steps := n + (status == "escaped" || status == "overlap").toNat
    if kind == .hierarchy 5 || kind == .hierarchy 11 ||
        kind == .transform 5 || kind == .transform 11 then
      ensure (scalar == steps && blocks == 0 && longest == 0 && rebases == 0) "non-scalar replay"
    else if kind == .hierarchy 28 || kind == .transform 28 then
      ensure (scalar+16045*blocks == steps && rebases == 0 &&
        longest == (if blocks == 0 then 0 else 16045)) "incorrect critical return count"
    else
      ensure (scalar+2*blocks ≤ steps && steps ≤ scalar+longest*blocks &&
        rebases ≤ scalar+blocks && (if blocks == 0 then longest == 0
        else 2 ≤ longest && longest ≤ 116694 && longest == 2^longest.log2))
        "impossible block, scalar or reset counters"
    if status == "overlap" || status == "budget" then
      overlaps := overlaps+1
      continue
    let v : Count := ⟨tag,a,b,n⟩
    if let some first := samples[key]? then
      ensure (first == v) s!"oracle disagreement at pixel {i}"
      confirmed := confirmed.insert key v
    else
      samples := samples.insert key v
  ensure (confirmed.size == consumed.size && confirmed.size > 0) "incomplete checks"
  if let some pairs := expected then
    ensure (pairs.size == confirmed.size) "incomplete transform strata"
  else
    selection left right confirmed cap
  IO.println s!"two completed checks per pixel, {overlaps} inconclusive passes"
  return confirmed

def summary (samples : Samples) (cap : Nat) (requireCrossings : Bool) : IO Unit := do
  let atStudy := samples.toList.any (fun (i,_) => i ≥ width*height)
  let groups := if atStudy then ["shared","different","control","pair-shared","pair-different","pair-control"]
    else ["control","escape","crossing"]
  if atStudy then
    let changed := samples.toList.filter fun (i,r) =>
      i < width*height && samples[i+width*height]!.truth != r.truth
    IO.println s!"Escape count changed by quantizing the offset {changed.length}/{samples.size/2}"
  for group in groups do
    let a := samples.toList.map Prod.snd |>.filter (·.tag == group)
    if a.isEmpty && (atStudy || (!requireCrossings && group != "control")) then continue
    ensure (!a.isEmpty) "missing sample group"
    let total := fun (f : Count → Bool) => (a.filter f).length
    let bounded := total (·.truth == cap)
    let first := total (fun r => r.st == r.truth)
    let second := total (fun r => r.direct == r.truth)
    let neither := total (fun r => r.st != r.truth && r.direct != r.truth)
    let cs := total (fun r => (r.st == cap) == (r.truth == cap))
    let cg := total (fun r => (r.direct == cap) == (r.truth == cap))
    let ls := total (fun r => distance r.st r.truth < distance r.direct r.truth)
    let lg := total (fun r => distance r.direct r.truth < distance r.st r.truth)
    IO.println s!"{group} n {a.length} cap {bounded} exact {first}/{second} neither {neither} cap decision {cs}/{cg} closer {ls}/{lg}"

def projections (path : System.FilePath) : IO (List String) := do
  let legacy := ["truncate","canonical","window","nearest"]
  if ← (path / "published.fields").pathExists then
    return legacy ++ ["published"]
  return legacy

def phases (path : System.FilePath) (data : Samples) : IO Unit := do
  let mut prev : Std.HashMap Nat (Array Nat) := {}
  for name in ← projections path do
    let mut current : Std.HashMap Nat (Array Nat) := {}
    let mut matchesTruth := 0
    let mut capMatches := 0
    let mut closer := 0
    let mut farther := 0
    let mut first := 0
    let mut atEnd := 0
    let mut la := 0
    let mut changed := 0
    for row in ← rows (path / s!"{name}-hdr64-phases.txt") 21 do
      let r ← row.mapM nat
      let i := r[0]!
      let some q := data[i]? | throw (IO.userError "missing pixel")
      ensure (!current.contains i && q.st == r[1]! && q.direct == r[2]! && r[20]! == 1 &&
        r[3]! ≤ r[8]! && r[8]! ≤ r[13]! && r[13]! ≤ r[19]! && r[19]! ≤ limit)
        "bad handoff, duplicate or incomplete replay"
      if r[19]! == q.truth then matchesTruth := matchesTruth+1
      if (r[19]! == limit) == (q.truth == limit) then capMatches := capMatches+1
      if let some old := prev[i]? then
        if distance r[19]! q.truth < distance old[19]! q.truth then closer := closer+1
        if distance r[19]! q.truth > distance old[19]! q.truth then farther := farther+1
        if old.extract 3 8 != r.extract 3 8 then first := first+1
        if old.extract 8 13 != r.extract 8 13 then atEnd := atEnd+1
        if old.extract 13 19 != r.extract 13 19 then la := la+1
        if old[19]! != r[19]! then changed := changed+1
      current := current.insert i r
    ensure (current.size == data.size) "partial phase export"
    if name == "canonical" || name == "published" then
      ensure (first+atEnd+la+changed == 0) "encoding-only control changed"
    IO.println s!"{name} HDR64 exact {matchesTruth} changed first/AT/LA/count {first}/{atEnd}/{la}/{changed}"
    IO.println s!"{name} HDR64 cap agreement {capMatches}/{data.size} closer/farther {closer}/{farther}"
    prev := current

def ties (path : System.FilePath) : IO Unit := do
  let mut seen : Std.HashMap (Nat × String) Bool := {}
  for r in ← rows (path / "projection.txt") 6 do
    let i ← nat r[0]!
    let x ← nat r[2]!
    let y ← nat r[3]!
    let z ← nat r[4]!
    let key := (i,r[1]!)
    ensure (!seen.contains key && (r[1]! == "x" || r[1]! == "y") && x == y &&
      y%2 == 0 && y+1 == z && z < 2^64 && r[5]!.toInt?.isSome) "expected even midpoint"
    seen := seen.insert key true
  IO.println s!"midpoint components {seen.size}"
  let checks := path / "tail-checks.txt"
  if ← checks.pathExists then
    let summary ← rows checks 4
    ensure (summary.size == 1) "expected one tail summary"
    let counts ← summary[0]!.mapM nat
    ensure (counts[0]! == 2*116695 && counts[1]! ≤ counts[0]! &&
      counts[2]! ≤ counts[1]! && counts[2]! == seen.size && counts[3]! == 0)
      "tail guard disagrees with the complete projection"
    IO.println s!"tails inspected {counts[1]!}/{counts[0]!}, repaired {counts[2]!}, residual {counts[3]!}"

-- Express each finite mantissa in units of its smallest subnormal.
-- Comparing head+tail in binary64 would discard a sufficiently small
-- tail, even if a particular file happened to contain no such pair.
def coefficient (raw mant fields : Nat) : Option Int := do
  let unit := 2^mant
  let e := raw/unit % fields
  guard (e+1 != fields)
  let m := if e == 0 then raw%unit else (unit+raw%unit)*2^(e-1)
  return if raw/unit < fields then (m:Int) else -(m:Int)

def value (pair : Bool) (raw : Nat) : Option Int := do
  if !pair then return ← coefficient raw 52 2048
  return (← coefficient (raw%2^32) 23 256) + (← coefficient (raw/2^32) 23 256)

def signedExp (w : Nat) : Int :=
  if w < 2^63 then w else (w:Int)-2^64

def equivalent (a b : Array Nat) (i : Nat) (pair : Bool) : IO Bool := do
  if a[i]! == b[i]! && a[i+1]! == b[i+1]! then return true
  let some x := value pair a[i]! | throw (IO.userError "nonfinite mantissa")
  let some y := value pair b[i]! | throw (IO.userError "nonfinite mantissa")
  if x == 0 || y == 0 then return x == y
  let d := signedExp a[i+1]! - signedExp b[i+1]!
  -- A finite nonzero decoded coefficient is smaller than 2^2100.
  if d.natAbs > 2100 then return false
  return x*2^d.toNat == y*2^(-d).toNat

def tables (path : System.FilePath) (pair : Bool) : IO Unit := do
  let mut prev : Array Nat := #[]
  let mut priorMeta := ""
  for source in ← projections path do
    let name := if pair then source ++ "-pair" else source
    let f ← IO.FS.readBinFile (path / (name ++ ".fields"))
    let atInfo ← IO.FS.readFile (path / (name ++ ".metadata"))
    ensure (f.size ≥ 16) "short logical table"
    let stages := word f 0
    let count := word f 1
    let base := 2+4*stages
    ensure (f.size == 8*(base+18*count) && count > 0) "invalid table extent"
    let a := (Array.range (f.size/8)).map (word f)
    if !prev.isEmpty then
      ensure (prev.size == a.size && prev[0]! == stages && prev[1]! == count) "row shape"
      let mut raw := 0
      let mut numeric := 0
      let mut thresholds := 0
      for i in [:stages] do
        let j := 2+4*i
        ensure (prev[j]! == a[j]! && prev[j+1]! == a[j+1]!) "stage links changed"
        if !(← equivalent prev a (j+2) pair) then thresholds := thresholds+1
      for i in [:count] do
        let j := base+18*i
        ensure (prev[j+16]! == a[j+16]! && prev[j+17]! == a[j+17]!) "row links changed"
        if prev.extract j (j+16) != a.extract j (j+16) then
          raw := raw+1
          for col in [:8] do
            if !(← equivalent prev a (j+2*col) pair) then
              numeric := numeric+1
              break
      if source == "published" then
        -- Check the raw alignment exponents too. A numerically equivalent
        -- frexp encoding can still change a later paired cancellation.
        ensure (a == prev && priorMeta == atInfo) "stored table differs from nearest-even"
      else if source == "canonical" then
        ensure (thresholds+numeric == 0 && priorMeta == atInfo) "numerical encoding mismatch"
      IO.println s!"{name} rows {count} changed raw {raw} numeric {numeric} stages {thresholds} metadata {priorMeta != atInfo}"
    prev := a
    priorMeta := atInfo

/-- The header describes a transfer, not a trace of attempted device
reads. Every sample after the final waypoint would require a guard
during a complete sequential traversal, independent of the counter width. -/
def waypoints (dir : System.FilePath) : IO Unit := do
  let data ← rows (dir / "compressed-tail.txt") 8
  let mut seen := #[]
  let mut gap := 0
  for r in data do
    let a ← r.mapM nat
    let key := (a[0]!,a[1]!,a[2]!,a[3]!)
    let stored := a[4]!
    let entries := a[5]!
    let last := a[6]!
    let missed := a[7]!
    ensure (!seen.contains key && 0 < stored && stored ≤ last+1 &&
      last+1+missed == entries && entries < 2^a[1]!) "bad waypoint transfer"
    seen := seen.push key
    if a[2]! == 0 then
      ensure ([5,11,14,28].contains a[0]! && a[1]! == 32 && [24,53].contains a[3]!)
        "unexpected full length case"
    else
      ensure (a[0]! == 5 && [32,64].contains a[1]! && a[2]! == 1024 &&
        a[3]! == 53 && entries == a[2]!+1 && missed > 0 &&
        (gap == 0 || missed == gap)) "missing capped tail counterexample"
      gap := missed
    IO.println s!"view {key} stored {stored}/{entries}, last {last}, final gap {missed}"
  ensure (seen.size == 10) "incomplete waypoint matrix"

-- AT metadata stores a common exponent. The paired mantissas are
-- widened to binary64 in the file, so their *integer* sum at 2^-1074
-- preserves all bits, including cancellation and subnormals.
def hex (s : String) : IO Nat := do
  ensure (s.startsWith "0x" && 2 < s.length && s.length ≤ 18) "malformed field"
  let mut x := 0
  for c in s.toList.drop 2 do
    let d := "0123456789abcdef".toList.idxOf c
    ensure (d < 16) "invalid bit pattern"
    x := 16*x+d
  return x

def readField (source : Array String) (label : String) (pair : Bool) : IO (Int × Int × Int) := do
  let rows := source.filter (·.startsWith (label++": "))
  ensure (rows.size == 1) "missing transform coefficient"
  let a := (rows[0]!.trimAscii.toString.splitOn " ").toArray
  let stride := if pair then 4 else 2
  ensure (a.size == 3+2*stride && a[a.size-2]! == "exp2(base16):") "coefficient layout"
  let part := fun (i : Nat) => do
    let some x := coefficient (← hex a[i]!) 52 2048 | throw (IO.userError "nonfinite field")
    return x
  let coord := fun (i : Nat) => do
    let x ← part i
    if !pair then return x
    return x+(← part (i+2))
  let e := signedExp (← hex a[a.size-1]!)
  ensure (e.natAbs < 2368) "coefficient outside View 28 grid"
  return (← coord 2,← coord (2+stride),e)

def fieldWidths := [48,53,64,80,96]

-- Each reported coordinate is a signed integer on the 2^-grid lattice.
-- The 96-bit result supplies a second, narrower interval. Require that
-- even the endpoints of that interval select the coarser word uniquely.
def spacing (z width : Nat) : IO Nat := do
  ensure (width ≤ z.log2+1) "coefficient has insufficient grid resolution"
  let unit := 2^(z.log2+1-width)
  ensure (z%unit == 0 && z/unit > 2^(width-1)) "missing bits or binade boundary"
  return unit

def controls (dir : System.FilePath) (key : String) : IO (Int × Int × Nat) := do
  let data ← rows (dir / "frame-28-fields.txt") 5
  ensure (data.size == 3*fieldWidths.length) "coefficient matrix"
  let mut seen : Std.HashMap Nat (Int × Int) := {}
  for row in data do
    if row[2]! != key then continue
    let precision ← nat row[0]!
    let some x := row[3]!.toInt? | throw (IO.userError "real coefficient")
    let some y := row[4]!.toInt? | throw (IO.userError "imaginary coefficient")
    ensure (row[1]! == "2368" && fieldWidths.contains precision && !seen.contains precision)
      "coefficient precision or duplicate"
    seen := seen.insert precision (x,y)
  ensure (seen.size == fieldWidths.length) "missing coefficient"
  let (a,b) := seen[96]!
  for w in fieldWidths do
    let (x,y) := seen[w]!
    for (z,t) in [(x,a),(y,b)] do
      let unit ← spacing z.natAbs w
      let fine ← spacing t.natAbs 96
      if w != 96 then
        ensure (2*(z-t).natAbs + fine < unit) "rounded controls disagree"
  return (a,b,2368)

def accuracy (x y u v : Int) : IO String := do
  let gap := max (x-u).natAbs (y-v).natAbs
  let top := max x.natAbs y.natAbs
  ensure (0 < top && gap < top) "invalid coefficient difference"
  return if gap == 0 then "equal" else s!"{(top/gap).log2} bits"

def fieldComparison (dir : System.FilePath) : IO Unit := do
  let metadata := fun (name : String) => do
    let data ← IO.FS.lines (dir / ("order28-"++name++".metadata"))
    for key in ["StepLength: 16045","UseAT(bool): 1","IsValid(bool): 1"] do
      ensure (data.contains key) "wrong transform"
    return data
  let original ← metadata "double"
  let pair ← metadata "pair"
  for key in ["RefC","CCoeff","InvZCoeff"] do
    let (x,y,e) ← readField original key false
    let (u,v,g) ← readField pair key true
    let (p,q,grid) ← controls dir key
    ensure (1074 ≤ (grid:Int)+e && 1074 ≤ (grid:Int)+g) "coefficient scaling"
    let align := fun (z k : Int) => z*2^((grid:Int)+k-1074).toNat
    let a := align x e
    let b := align y e
    let c := align u g
    let d := align v g
    let conversion ← accuracy a b c d
    let builder ← accuracy p q a b
    let converted ← accuracy p q c d
    IO.println s!"{key} relative bits in maximum norm, conversion {conversion}, vs 96-bit builder {builder}, pair {converted}"

/-- Replay the *same* number of critical returns as the device. Only the suffix
after a synthetic prefix uses the true recurrence. In particular a modeled
overshoot cannot be interpreted as a measured single-step escape time. -/
structure Modeled where
  index : Nat
  order : String
  status : String
  count : Nat
  observed : Count

def orderStudy (planes report modeled : System.FilePath) : IO Unit := do
  let samples ← load report planes (.transform 28)
  let spec ← setup (.transform 28)
  let period := 16045
  let mut handoffs : Std.HashMap Nat Nat := {}
  let mut past := 0
  for line in ← IO.FS.lines (planes / "steps-28.txt") do
    let f := (line.trimAscii.toString.splitOn " ").toArray
    if f[2]! != "1" then continue
    let index ← nat f[3]!
    let some r := samples[index+width*height]? | continue
    let step ← nat f[6]!
    let done ← nat f[9]!
    let lane : FractalSharkProofs.ReferenceOrbit.LAv3.Attribution.Lane :=
      ⟨step,← nat f[7]!,← nat f[8]!,done,done⟩
    ensure (done == r.st && step % period == 0 && !handoffs.contains index)
      "unmatched return count"
    handoffs := handoffs.insert index step
    if FractalSharkProofs.ReferenceOrbit.LAv3.Attribution.boundary lane r.truth = .transform then
      past := past+1
  ensure (handoffs.size*2 == samples.size && handoffs.size > 0) "missing device offset"
  IO.println s!"AT already past first escape on {past}/{handoffs.size} device inputs"
  fieldComparison modeled
  let orders := ["linear","uu","quadratic","builder","pair"] ++
    fieldWidths.map fun w => s!"round{w}"
  let data ← rows (modeled / "frame-28-order.txt") 8
  ensure (data.size == 2*orders.length*handoffs.size) "missing model evidence"
  let mut results : Array Modeled := #[]
  let mut done : Std.HashMap (Nat × String) (String × Nat) := {}
  for f in data do
    let index ← nat f[0]!
    let some handoff := handoffs[index]? | throw (IO.userError "unknown handoff")
    let model := f[2]!
    let bits ← nat f[3]!
    let status := f[4]!
    let n ← nat f[5]!
    let scalar ← nat f[6]!
    let blocks ← nat f[7]!
    ensure (handoff == (← nat f[1]!) && orders.contains model) "wrong handoff or model"
    if status == "outside" then
      ensure (n > 0 && n ≤ handoff && n % period == 0 && scalar == 0 && blocks == 0)
        "invalid return outside the disk"
    else
      ensure ((status == "escaped" && n < spec.cap || status == "capped" && n == spec.cap) &&
        handoff ≤ n && handoff + scalar + period*blocks == n + (status == "escaped").toNat &&
        (status != "escaped" || scalar > 0)) "invalid suffix"
    let key := (index,model)
    if bits == 704 then
      ensure (!done.contains key) "duplicate model"
      done := done.insert key (status,n)
    else
      ensure (bits == 1344 && done[key]? == some (status,n)) "model checks disagree"
      done := done.insert key ("checked",n)
      results := results.push ⟨index,model,status,n,samples[index+width*height]!⟩
  ensure (done.size == orders.length*handoffs.size && results.size == done.size)
    "unconfirmed model"
  for control in [false,true] do
    let label := if control then "control" else "changed"
    let stored := results.filter fun r =>
      r.order == "builder" && (r.observed.tag == "pair-control") == control
    let mut same := 0
    let mut missed := 0
    for r in stored do
      let some p := results.find? fun q => q.index == r.index && q.order == "pair"
        | throw (IO.userError "missing pair encoding")
      if r.status == p.status && r.count == p.count then
        same := same+1
        if r.status != "outside" && r.count != r.observed.truth then missed := missed+1
    IO.println s!"{label} same builder and pair outcome {same}/{stored.size}, shared wrong counts {missed}"
    for name in orders do
      let group := results.filter fun r =>
        r.order == name && (r.observed.tag == "pair-control") == control
      let scores := group.filter fun r => r.status != "outside"
      let exact := scores.filter fun r => r.count == r.observed.truth
      let native := scores.filter fun r => r.count == r.observed.st
      let closer := scores.filter fun r =>
        distance r.count r.observed.truth < distance r.observed.st r.observed.truth
      let worse := scores.filter fun r =>
        distance r.count r.observed.truth > distance r.observed.st r.observed.truth
      IO.println s!"{label} {name} n {group.size} outside {group.size-scores.size} exact {exact.size} match AT {native.size} closer {closer.size} worse {worse.size}"

end PublicationStudy

def main (args : List String) : IO Unit := do
  if let ["--order",planes,report,modeled] := args then
    return ← PublicationStudy.orderStudy planes report modeled
  if let ["--waypoints",dir] := args then return ← PublicationStudy.waypoints dir
  if let ["--transform",v,planes,report] := args then
    let view ← PublicationStudy.nat v
    let spec ← PublicationStudy.setup (.transform view)
    IO.println s!"View {view} AT on / off"
    let s ← PublicationStudy.load report planes (.transform view)
    return ← PublicationStudy.summary s spec.cap false
  if let ["--publication",planes,report] := args then
    let s ← PublicationStudy.load report planes .publication
    return ← PublicationStudy.summary s PublicationStudy.limit false
  if let ["--native",v,planes,report] := args then
    let view ← PublicationStudy.nat v
    let spec ← PublicationStudy.setup (.hierarchy view)
    IO.println s!"View {view} LA v2 / v3"
    let s ← PublicationStudy.load report planes (.hierarchy view)
    return ← PublicationStudy.summary s spec.cap false
  let [planeDir,oracleDir,hostDir] := args |
    throw (IO.userError "expected plane directory, disk report directory, host projection directory")
  let s ← PublicationStudy.load oracleDir planeDir .publication
  PublicationStudy.summary s PublicationStudy.limit true
  PublicationStudy.ties hostDir
  PublicationStudy.phases hostDir s
  for pair in [false,true] do PublicationStudy.tables hostDir pair
