import FractalSharkProofs.ReferenceOrbit.LAv3Publication
import FractalSharkProofs.ReferenceOrbit.LAv3ATDyadic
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

/-- The 64 validation pixels are selected from the old planes, before
any experimental result is loaded. Recover the original rank order from
the controls themselves. The horizontal neighbors never cross a row. -/
def heldOut (left right : ByteArray) (initial : Samples) (cap : Nat) : IO Samples := do
  let order := fun (p q : Nat × Count) =>
    let a := min p.2.st p.2.direct
    let b := min q.2.st q.2.direct
    a < b || a == b && p.1 < q.1
  let prior := initial.toList.toArray.qsort order
  let mut reserve : Samples := {}
  for tag in ["crossing","escape"] do
    for (i,s) in prior do
      let j := i ^^^ 1
      if reserve.size < 16 && s.tag == tag && !initial.contains j && !reserve.contains j then
        ensure (i/width == j/width) "off-row neighbor"
        reserve := reserve.insert j ⟨"neighbor",word left j,word right j,0⟩
  ensure (reserve.size == 16) "not enough independent neighbors"
  let mut pools : Array (Array Nat) := #[#[],#[],#[]]
  for i in [:width*height] do
    if initial.contains i || reserve.contains i then continue
    let a := word left i
    let b := word right i
    let k := if a != b then 2 else if a == cap then 0 else 1
    if k == 2 then ensure (max a b < cap) "unexamined cap crossing"
    pools := pools.modify k (·.push i)
  let groups := #["capped","matched","different"]
  for k in [:3] do
    let pool := pools[k]!
    ensure (16 ≤ pool.size) "undersized holdout pool"
    for j in [:16] do
      let i := pool[(2*j+1)*pool.size/32]!
      reserve := reserve.insert i ⟨groups[k]!,word left i,word right i,0⟩
  ensure (reserve.size == 64) "duplicate validation sample"
  return reserve

/-- Check coverage of the actual 4K planes independently of the export.
An overlap or a timeout only consumes a precision tier. Require two
distinct completed tiers on every pixel, in the declared order. -/
def checkPlanes (path planes : System.FilePath) (kind : Comparison)
    (holdout : Option Samples) (left right : ByteArray) : IO Samples := do
  let spec ← setup kind
  let cap := spec.cap
  ensure (left.size == width*height*8 && right.size == left.size) "unexpected 4K layout"
  let expected ← match kind, holdout with
    | .transform v, none => some <$> transformSelection planes v cap spec.grid left right
    | .hierarchy _, some first => some <$> heldOut left right first cap
    | _, _ => pure none
  let file := match kind, holdout with
    | .hierarchy v, some _ => path / s!"frame-{v}-holdout.txt"
    | _, _ => path / spec.file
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
      ensure (pairs[key]? == some ⟨tag,a,b,0⟩) "unexpected comparison pixel or category"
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
    ensure (pairs.size == confirmed.size) "incomplete comparison strata"
  else
    selection left right confirmed cap
  IO.println s!"two completed checks per pixel, {overlaps} inconclusive passes"
  return confirmed

def readPanel (path planes : System.FilePath) (kind : Comparison)
    (holdout : Option Samples) : IO Samples := do
  let spec ← setup kind
  checkPlanes path planes kind holdout (← IO.FS.readBinFile (planes / spec.left))
    (← IO.FS.readBinFile (planes / spec.right))

def load (path planes : System.FilePath) (kind : Comparison) : IO Samples :=
  readPanel path planes kind none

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

/-- Stored words of each component in units of the smallest binary64
subnormal. Keep both words for checking the split, including cancellation.
A real threshold has a zero imaginary component. -/
structure FieldWords where
  re : Int × Int
  im : Int × Int
  exp : Int

def FieldWords.total (f : FieldWords) : Int × Int :=
  (f.re.1+f.re.2,f.im.1+f.im.2)

def readWords (source : Array String) (label : String) (pair : Bool) : IO FieldWords := do
  let data := source.filter (·.startsWith (label++": "))
  ensure (data.size == 1) s!"missing or duplicate transform field {label}"
  let a := (data[0]!.trimAscii.toString.splitOn " ").toArray
  let scalar := ["ThresholdC","SqrEscapeRadius","CCoeffNormSqr","RefCNormSqr","factor"].contains label
  let stride := if pair then 4 else 2
  let components := if scalar then 1 else 2
  ensure (a.size == 3+components*stride && a[a.size-2]! == "exp2(base16):")
    s!"coefficient layout {label}"
  let part := fun (i : Nat) (name : String) => do
    ensure (a[i-1]! == name++"(base16):") s!"unexpected mantissa type {label}"
    let some x := coefficient (← hex a[i]!) 52 2048 | throw (IO.userError "nonfinite field")
    return x
  let coord := fun (i : Nat) (name : String) => do
    if pair then return (← part i "mantissaOneBits",← part (i+2) "mantissaTwoBits")
    return (← part i name,0)
  let e := signedExp (← hex a[a.size-1]!)
  let re ← coord 2 (if scalar then "mantissaBits" else "mantissaRealBits")
  let im ← if scalar then pure (0,0) else coord (2+stride) "mantissaImagBits"
  return ⟨re,im,e⟩

def readField (source : Array String) (label : String) (pair : Bool) : IO (Int × Int × Int) := do
  let w ← readWords source label pair
  ensure (w.exp.natAbs < 2368) "coefficient outside View 28 grid"
  return (w.total.1,w.total.2,w.exp)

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


open FractalSharkProofs.ReferenceOrbit.LAv3.Attribution

/-- Use the host conversion model on the exact HDR64 mantissas rather
than estimating conversion loss from the distance between two builders.
An integer in the metadata represents u * 2^(-1074) before HDR scaling. -/
def checkedFields (wide pair : Array String) (key : String) :
    IO (FieldWords × FieldWords) := do
  let a ← readWords wide key false
  let b ← readWords pair key true
  ensure (a.exp == b.exp) s!"conversion changed outer exponent {key}"
  let toQ := fun (u : Int) => (u : Rat) / 2^1074
  for (x,(hi,lo)) in [(a.re.1,b.re),(a.im.1,b.im)] do
    let some p := FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat.convert (toQ x)
      | throw (IO.userError s!"conversion overflow {key}")
    ensure (p.hi == toQ hi && p.lo == toQ lo) s!"stored conversion disagrees for {key}"
  return (a,b)

/-- Align the two builders before measuring any error. Report separation
only when the HDR64 gap exceeds the sum of the two measured conversion
errors. Neither builder is assumed to be the exact return map. -/
def replayFields (view : Nat) (dir : System.FilePath) : IO Unit := do
  let loadPair := fun (version : Nat) (kind : String) => do
    let metadata ← IO.FS.lines (dir / s!"frame-{view}-{version}-{kind}.metadata")
    ensure (metadata.contains "IsValid(bool): 1" && metadata.contains "UseAT(bool): 1") "inactive transform"
    let steps := metadata.filter (·.startsWith "StepLength: ")
    ensure (steps.size == 1) "ambiguous transform length"
    return (metadata,steps[0]!)
  let (w,l) ← loadPair 2 "wide"
  let (p,u) ← loadPair 2 "pair"
  let (v,m) ← loadPair 3 "wide"
  let (q,n) ← loadPair 3 "pair"
  ensure (l == u && l == m && l == n) "different transform lengths"
  IO.println s!"Matched AT lengths, {l}"
  for key in ["ThresholdC","SqrEscapeRadius","RefC","ZCoeff","CCoeff","InvZCoeff"] do
    let (a,b) ← checkedFields w p key
    let (c,d) ← checkedFields v q key
    -- The absolute HDR exponent can greatly exceed the View 28 grid.
    -- Only its difference enters alignment. Nonzero finite binary64
    -- mantissas span exponents -1074 through 1023.
    ensure ((a.exp-c.exp).natAbs ≤ 1023+1074) s!"disjoint mantissa ranges {key}"
    let align := fun (f : FieldWords) =>
      let factor : Int := 2^(f.exp - min a.exp c.exp).toNat
      (factor*f.total.1,factor*f.total.2)
    let x := align a
    let y := align c
    let r := align b
    let s := align d
    let before := fieldGap x y
    let after := fieldGap r s
    let budget := fieldGap x r + fieldGap y s
    ensure (before ≤ after + budget && after ≤ before + budget) "conversion gap inconsistency"
    let score := fun (t z : Int × Int) => accuracy t.1 t.2 z.1 z.2
    let wide ← score x y
    let pair ← score r s
    let second ← score x r
    let third ← score y s
    IO.println s!"AT {key} HDR64 gap={wide}, pair gap={pair}, v2 split={second}, v3 split={third}, separated={decide (budget < before)}"

/-- Only full endpoints may serve as comparisons. Every trial is keyed by
pixel, receiving builder and perturbation of one phase. -/
structure Trial where
  atCount : Nat
  handoff : Nat
  cursor : Nat
  result : Nat
  deriving Inhabited

def modes := ["pair","tail64","noAT","otherAT","atMath64","atTable64",
              "math64","table64","orbit64"]

def readTrials (file : System.FilePath) (samples : Samples) (cap : Nat)
    (valid : Nat → String → Bool) : IO (Std.HashMap (Nat × Nat × String) Trial) := do
  let expectedHeader := "group index version mode expected at handoff cursor jumps resets fuel offset delta rebases firstRebase final complete match"
  ensure ((← IO.FS.lines file)[0]?.map (·.trimAscii.toString) == some expectedHeader)
    "unexpected replay header"
  let mut data : Std.HashMap (Nat × Nat × String) Trial := {}
  for a in ← rows file 18 do
    let i ← nat a[1]!
    let v ← nat a[2]!
    let m := a[3]!
    let some s := samples[i]? | throw (IO.userError "unexpected pixel")
    ensure (s.tag == a[0]! && (v == 2 || v == 3) && valid v m &&
      !data.contains (i,v,m)) "bad replay key"
    let expected := if v == 2 then s.st else s.direct
    let nums ← (a.extract 4 a.size).mapM nat
    let t : Trial := ⟨nums[1]!,nums[2]!,nums[3]!,nums[11]!⟩
    let jumps := nums[4]!
    let resets := nums[5]!
    let rebases := nums[9]!
    let first := nums[10]!
    ensure (nums[0]! == expected && t.atCount + jumps ≤ t.handoff &&
      (jumps == 0) == (t.atCount == t.handoff) && resets ≤ jumps &&
      t.handoff + rebases ≤ t.result && t.result ≤ cap &&
      (if rebases == 0 then first == 0 else t.handoff < first && first ≤ t.result) &&
      nums[12]! == 1 && nums[13]! == (t.result == expected).toNat) "invalid or censored path"
    if m == "pair" then ensure (t.result == expected) s!"unmatched archive at {i}"
    if m == "noAT" then ensure (t.atCount == 0) "unexpected transform"
    data := data.insert (i,v,m) t
  return data

/- Floating-point replay on integer significands and unbounded binary
exponents. This handles the 10,823-bit scale in View 14 without fitting
the whole record to View 28's 640-bit grid. -/
namespace Coefficients
open FractalSharkProofs.ReferenceOrbit.ATDyadic (roundShift even)

structure Part where
  m : Int
  e : Int
  deriving Inhabited, BEq, Repr

-- The nonzero output has exactly p significant bits. A carry from
-- ties-to-even rounding advances the binade.
def rounded (p : Nat) (m e : Int) : Part := Id.run do
  if m == 0 then return ⟨0,0⟩
  let d := (m.natAbs.log2 : Int) + 1 - p
  let u := if d ≤ 0 then m <<< (-d).toNat else roundShift m d.toNat
  return if u.natAbs.log2 == p then ⟨u/2,e+d+1⟩ else ⟨u,e+d⟩

def Part.widen (a : Part) (p : Nat) := rounded p a.m a.e
def Part.mul (p : Nat) (a b : Part) := rounded p (a.m*b.m) (a.e+b.e)
def Part.neg (a : Part) : Part := ⟨-a.m,a.e⟩

def Part.plus (p : Nat) (a b : Part) : Part := Id.run do
  if a.m == 0 then return b
  if b.m == 0 then return a
  -- With normalized p-bit inputs the discarded part is strictly
  -- below half the spacing even just below a binade boundary.
  if (a.e-b.e).natAbs > p+2 then return if a.e > b.e then a else b
  let e := min a.e b.e
  return rounded p ((a.m <<< (a.e-e).toNat) + (b.m <<< (b.e-e).toNat)) e

def Part.recip (p : Nat) (a : Part) : Part :=
  -- a is the positive rounded squared norm. A power of two gives
  -- an exact integer quotient and may need one final normalization.
  let n := 2*p-1
  rounded p (even (1 <<< n) a.m.natAbs) (-a.e-n)

structure Number where
  x : Part
  y : Part
  outer : Int
  deriving Inhabited, BEq, Repr

def Number.reduce (a : Number) : Number :=
  let top := fun (x : Part) => x.e + x.m.natAbs.log2
  { a with outer := if a.x.m == 0 then top a.y else if a.y.m == 0 then top a.x
                    else max (top a.x) (top a.y) }

def Number.atWidth (a : Number) (p : Nat) : Number :=
  ⟨a.x.widen p,a.y.widen p,a.outer⟩

def Number.from (x y e : Int) : Number :=
  ⟨rounded 53 x (e-1074),rounded 53 y (e-1074),e⟩

def Number.twice (z : Number) : Number :=
  ⟨{z.x with e := z.x.e+1},{z.y with e := z.y.e+1},z.outer+1⟩

def mul (p : Nat) (a b : Number) : Number :=
  let m := Part.mul p
  ⟨Part.plus p (m a.x b.x) (m a.y b.y).neg,
    Part.plus p (m a.x b.y) (m a.y b.x), a.outer+b.outer⟩

def inverse (p : Nat) (a : Number) : Number :=
  let m := Part.mul p
  let inv := Part.recip p (Part.plus p (m a.x a.x) (m a.y a.y))
  Number.reduce ⟨m a.x inv, (m a.y inv).neg, -a.outer⟩

def add (p : Nat) (a b : Number) : Number :=
  -- In the native HDR64 sum the *whole* smaller operand disappears
  -- at 120 bits. The wider control aligns the components independently.
  if p == 53 && (a.outer-b.outer).natAbs ≥ 120 then
    if a.outer > b.outer then a else b
  else ⟨Part.plus p a.x b.x,Part.plus p a.y b.y,max a.outer b.outer⟩

structure Row where
  a : Number
  b : Number
  deriving Inhabited, BEq, Repr

def unit (p : Nat) : Number := ⟨rounded p 1 0,⟨0,0⟩,0⟩
def initial (p : Nat) : Row := ⟨unit p,unit p⟩

def step (p : Nat) (l : Row) (sample : Number) : Row :=
  let z := (sample.atWidth p).twice
  ⟨(mul p z l.a).reduce, (add p (mul p z l.b) (unit p)).reduce⟩

def join (p : Nat) (l : Row) (sample : Number) (r : Row) : Row :=
  let z := (sample.atWidth p).twice
  let bridgeA := (mul p z l.a).reduce
  let bridgeB := (mul p z l.b).reduce
  ⟨(mul p bridgeA r.a).reduce,(add p (mul p bridgeB r.a) r.b).reduce⟩

/-- Compare in the maximum norm without first rounding one side to the
other format. A score of 256 also serves as a sentinel for equality. -/
def gap (a b : Number) : Nat := Id.run do
  let e := min (min a.x.e a.y.e) (min b.x.e b.y.e)
  let scale := fun (x : Part) => x.m <<< (x.e-e).toNat
  let size := max (scale a.x).natAbs (scale a.y).natAbs
  let difference := max (scale a.x - scale b.x).natAbs (scale a.y - scale b.y).natAbs
  return if difference == 0 then 256 else min 256 (size/difference).log2

def Row.bits (a b : Row) := min (gap a.a b.a) (gap a.b b.b)

def point (a : Array String) (i : Nat) : IO Number := do
  let some e := a[i]!.toInt? | throw (IO.userError "invalid shared exponent")
  ensure (e.natAbs < 1000000) "out-of-range HDR exponent"
  let component := fun j => do
    let raw ← nat a[j]!
    ensure (raw < 2^64) "oversized binary64 word"
    let some z := coefficient raw 52 2048 | throw (IO.userError "invalid binary64 word")
    return z
  return Number.from (← component (i+1)) (← component (i+2)) e

structure Block where
  start : Nat
  stop : Nat
  lower : Nat
  row : Row
  deriving Inhabited

structure Capture where
  samples : Array Number
  layers : Array (Array (Array Block))

def read (path : System.FilePath) : IO Capture := do
  let raw ← IO.FS.lines path
  let ["prefix1",n] := raw[0]!.trimAscii.toString.splitOn " " |
    throw (IO.userError "bad prefix header")
  let length ← nat n
  let mut points := #[unit 53]
  let mut layers : Array (Array (Array Block)) := #[#[],#[]]
  for line in raw.extract 1 raw.size do
    let a := (line.trimAscii.toString.splitOn " ").toArray
    match a[0]! with
    | "sample" =>
      ensure (a.size == 5 && (← nat a[1]!) == points.size) "nonconsecutive samples"
      points := points.push (← point a 2)
    | "row" =>
      ensure (a.size == 12) "bad construction record"
      let version ← nat a[1]!
      let k ← nat a[2]!
      let l ← nat a[3]!
      let r ← nat a[4]!
      let lower ← nat a[5]!
      ensure (version == 2 || version == 3) "bad hierarchy"
      let row : Row := ⟨← point a 6,← point a 9⟩
      let idx := version-2
      ensure (k ≤ layers[idx]!.size && l < r && r ≤ length) "bad partition"
      if k == layers[idx]!.size then layers := layers.modify idx (·.push #[])
      layers := layers.modify idx (fun v => v.modify k (·.push ⟨l,r,lower,row⟩))
    | "prefix" => if a[1]! == n then IO.println line
    | "accuracy" | "extraNs" => IO.println line
    | _ => throw (IO.userError "unrecognized construction evidence")
  ensure (points.size == length+1 && length > 1) "missing orbit samples"
  return ⟨points,layers⟩

def wide := 160

/-- Replay bottom up. Each row must actually match its recorded two
coefficients. A period rule inferred from the final AT would miss the
index of the first arithmetic discrepancy. -/
def grouped (zs : Array Number) (layers : Array (Array Block)) (version : Nat) :
    IO Row := do
  let n := zs.size-1
  let mut previous : Array Block := #[]
  let mut reference : Array Row := #[]
  let mut joins := 0
  let mut steps := 0
  let mut first : Option (Nat × Nat × Nat) := none
  for k in [:layers.size] do
    let layer := layers[k]!
    let mut cursor := 0
    let mut i := 0
    let mut next := #[]
    let mut worst := 256
    for row in layer do
      ensure (row.start == i && row.stop ≤ n) "partition gap or overlap"
      let mut native := initial 53
      let mut control := initial wide
      if k == 0 then
        ensure (row.lower == i) "wrong scalar link"
        for j in [i+1:row.stop] do
          native := step 53 native zs[j]!
          control := step wide control zs[j]!
          steps := steps+1
      else
        ensure (cursor < previous.size && row.lower == cursor) "wrong child link"
        let child := previous[cursor]!
        ensure (child.start == i) "misaligned first child"
        native := child.row
        control := reference[cursor]!
        i := child.stop
        cursor := cursor+1
        while i < row.stop do
          ensure (cursor < previous.size) "missing child"
          let right := previous[cursor]!
          ensure (right.start == i && right.stop > i) "misaligned join"
          native := join 53 native zs[i]! right.row
          control := join wide control zs[i]! reference[cursor]!
          i := right.stop
          cursor := cursor+1
          joins := joins+1
        ensure (i == row.stop) "split child"
      i := row.stop
      ensure (native == row.row)
        s!"v{version} stage={k} [{row.start},{i}) reconstructed {repr native}, stored {repr row.row}"
      let bits := control.bits native
      worst := min bits worst
      if bits < 48 && first.isNone then first := some (k,row.start,i)
      next := next.push control
    ensure (i == n && cursor == previous.size) "incomplete partition"
    IO.println s!"v{version} stage={k} rows={layer.size} least bits vs wide grouped={worst}"
    previous := layer
    reference := next
  ensure (previous.size == 1 && steps+joins+1 == n) "incorrect operation count"
  IO.println (s!"v{version} first row below 48 bits={first}, steps={steps}, " ++
    s!"joins={joins}, complex products={2*steps+4*joins}")
  return previous[0]!.row

def number (w : FieldWords) := Number.from w.total.1 w.total.2 w.exp

/-- Check the widened and paired words from the native writer, including
all derived fields, before attributing any pixel difference to a builder. -/
def fields (dir : System.FilePath) (stem : String) (n : Nat) : IO (Array Number) := do
  let a ← IO.FS.lines (dir / s!"{stem}-wide.metadata")
  let b ← IO.FS.lines (dir / s!"{stem}-pair.metadata")
  for m in [a,b] do
    ensure ((m.filter (·.startsWith "StepLength: ")) == #[s!"StepLength: {n}"])
      "AT length changed"
  let mut data := #[]
  for label in ["ZCoeff","RefC","CCoeff","InvZCoeff","CCoeffInvZCoeff","CCoeffSqrInvZCoeff",
      "CCoeffNormSqr","RefCNormSqr","ThresholdC","SqrEscapeRadius","factor"] do
    let (w,_) ← checkedFields a b label
    data := data.push (number w)
  return data

def audit (view : Nat) (dir : System.FilePath) : IO Unit := do
  let stem := s!"frame-{view}"
  let trace ← read (dir / s!"{stem}-coefficients.txt")
  let zs := trace.samples
  let n := zs.size-1
  let mut serial := initial wide
  let mut low := initial 53
  let mut first : Option Nat := none
  for j in [1:n] do
    serial := step wide serial zs[j]!
    low := step 53 low zs[j]!
    if first.isNone && serial.bits low < 48 then first := some (j+1)
  IO.println s!"view={view} length={n} serial bits={serial.bits low} first below 48={first}"
  let mut legacy : Array Number := #[]
  for version in [2,3] do
    let row ← grouped zs trace.layers[version-2]! version
    let data ← fields dir s!"{stem}-{version}" n
    ensure (data[0]! == row.a && data[1]! == (mul 53 row.a zs[n]!).reduce &&
      data[2]! == (mul 53 row.a row.b).reduce && data[3]! == inverse 53 row.a)
      s!"inconsistent CreateAT for v{version}"
    IO.println s!"v{version} final bits vs wide serial A={gap serial.a row.a} B={gap serial.b row.b}"
    legacy := data
  let a := (serial.a.atWidth 53).reduce
  let b := (serial.b.atWidth 53).reduce
  let mut prior : Array Number := #[]
  for name in ["compensated","prefix","fields"] do
    let values ← fields dir s!"{stem}-{name}" n
    -- The 160-bit independent recurrence and the 256-bit native
    -- enclosure need only agree at the published width.
    let (p,x,y) := if name == "fields" then (wide,serial.a,serial.b) else (53,a,b)
    let project := fun (z : Number) => (z.atWidth 53).reduce
    let direct := #[a,project (mul p x (zs[n]!.atWidth p)),project (mul p x y),project (inverse p x)]
    let same := (values.extract 0 4) == direct
    -- This is a check on the supplied captures. The production prefix
    -- must also reproduce all four reference values at publication width.
    ensure same s!"{name} disagrees with independent prefix"
    for idx in [8,9] do
      let old := legacy[idx]!.x
      let new := values[idx]!.x
      ensure (0 < new.m && (new.m <<< (new.e-old.e).toNat) ≤
        (old.m <<< (old.e-new.e).toNat)) "widened threshold"
    IO.println (s!"{name} matches rounded 160-bit model={same}, " ++
      s!"same fields as preceding variant={values == prior}")
    prior := values

end Coefficients

/-- Counts are deliberately ordered with the cap decision first.
Only two finite counts contribute to the last two components. -/
structure Score where
  caps : Nat := 0
  finite : Nat := 0
  error : Nat := 0
  repaired : Nat := 0
  lost : Nat := 0
  deriving Inhabited, Repr

def Score.add (s : Score) (cap truth old proposed : Nat) : Score :=
  let was := wrong cap truth old
  let now := wrong cap truth proposed
  let gap := if max truth proposed < cap then (truth - proposed) + (proposed - truth) else 0
  ⟨s.caps + now.toNat, s.finite + (gap != 0).toNat, s.error + gap,
   s.repaired + (was && !now).toNat, s.lost + (!was && now).toNat⟩

def Score.better (s t : Score) : Bool :=
  s.caps < t.caps || s.caps == t.caps &&
    (s.finite < t.finite || s.finite == t.finite && s.error < t.error)

def Score.line (s : Score) :=
  s!"cap={s.caps} finite={s.finite} totalError={s.error} repaired={s.repaired} lost={s.lost}"

def builderModes := #["v2","v3","compensated","prefix","fields"]

def checkedPanel (view : Nat) (planes oracle reserve : System.FilePath) :
    IO (Samples × Samples) := do
  let original ← load oracle planes (.hierarchy view)
  let fresh ← readPanel reserve planes (.hierarchy view) (some original)
  ensure (fresh.toList.all (fun (i,_) => !original.contains i)) "repeated validation pixel"
  return (original,fresh)

/-- Reuse the original sample coordinates and independent answers. Selecting
from the new v2/v3 disagreements instead would discard some repaired pixels.
The unchanged v2 plane is a control for the camera and publication path. -/
def gpuBuilders (planes oracle reserve current : System.FilePath) : IO Unit := do
  let names := #["v2","previous v3","current v3"]
  let empty : Array Score := Array.replicate names.size {}
  let mut total := empty
  let mut validation := empty
  let mut count := 0
  let mut held := 0
  for view in [5,11,14,28] do
    let spec ← setup (.hierarchy view)
    let (initial,extra) ← checkedPanel view planes oracle reserve
    let control ← IO.FS.readBinFile (current / spec.left)
    ensure (control == (← IO.FS.readBinFile (planes / spec.left))) s!"changed v2 control in {view}"
    let updated ← IO.FS.readBinFile (current / spec.right)
    ensure (updated.size == width*height*8) "incomplete v3 frame"
    for (part,samples) in [("original",initial),("holdout",extra)] do
      let mut scene := empty
      count := count + samples.size
      if part == "holdout" then held := held + samples.size
      for (i,s) in samples do
        let next := word updated i
        ensure (next ≤ spec.cap) s!"invalid published count at {i}"
        for (k,result) in [(0,s.st),(1,s.direct),(2,next)] do
          let add := fun (a : Score) => a.add spec.cap s.truth s.direct result
          scene := scene.modify k add
          total := total.modify k add
          if part == "holdout" then validation := validation.modify k add
      IO.println s!"view={view} {part} n={samples.size}"
      for k in [:names.size] do IO.println s!"  {names[k]!} {scene[k]!.line}"
  for k in [:names.size] do
    IO.println s!"{names[k]!} n={count} {total[k]!.line}, holdout n={held} {validation[k]!.line}"
  let verdict := if total[2]!.better total[1]! then "better"
    else if total[1]!.better total[2]! then "worse" else "tie"
  IO.println s!"current v3 vs previous on fixed panels = {verdict}"

/-- The two input slots of the native count oracle now hold the old and
new v3 planes. Validate its report against both original files. Every
cap crossing is checked, so repairs and losses give the exact change in
cap mistakes over the frame. The remaining error statistics are sampled. -/
def gpuChanges (planes current oracle : System.FilePath) : IO Unit := do
  let mut total : Score := {}
  for view in [5,11,14,28] do
    let spec ← setup (.hierarchy view)
    let old ← IO.FS.readBinFile (planes / spec.right)
    let updated ← IO.FS.readBinFile (current / spec.right)
    let samples ← checkPlanes oracle planes (.hierarchy view) none old updated
    let mut scene : Score := {}
    for (_,s) in samples do
      if s.tag == "crossing" then
        scene := scene.add spec.cap s.truth s.st s.direct
        total := total.add spec.cap s.truth s.st s.direct
    IO.println s!"view={view} cap repairs={scene.repaired} losses={scene.lost}"
  IO.println s!"all frames cap repairs={total.repaired} losses={total.lost}"

def builders (planes oracle reserve dir : System.FilePath) : IO Unit := do
  let mut total : Array Score := Array.replicate builderModes.size {}
  let mut validation := total
  let mut pixels := 0
  for view in [5,11,14,28] do
    let cap := (← setup (.hierarchy view)).cap
    Coefficients.audit view dir
    let (original,fresh) ← checkedPanel view planes oracle reserve
    let mut samples := original
    for (i,s) in fresh do samples := samples.insert i s
    let all ← readTrials (dir / s!"frame-{view}-builders.txt") samples cap
      (fun v m => ["pair","tail64"].contains m ||
        (v == 3 && ["compensated","prefix","fields"].contains m))
    ensure (all.size == 7*samples.size) "incomplete builder comparisons"
    pixels := pixels + samples.size
    IO.println s!"view={view} pixels={samples.size} held out={fresh.size}"
    for k in [:builderModes.size] do
      let arm := builderModes[k]!
      let version := if k == 0 then 2 else 3
      let mode := if k < 2 then "pair" else arm
      let mut scene : Score := {}
      let mut check : Score := {}
      for (i,s) in samples do
        let result := all[(i,version,mode)]!.result
        let score := fun (a : Score) => a.add cap s.truth s.direct result
        scene := score scene
        total := total.modify k score
        if fresh.contains i then
          check := score check
          validation := validation.modify k score
      IO.println s!"  {arm}: {scene.line}, held out {check.line}"
  let mut best := 1
  for k in [:builderModes.size] do
    if k > 1 && total[k]!.better total[best]! then best := k
    IO.println s!"{builderModes[k]!} n={pixels} {total[k]!.line}, held out {validation[k]!.line}"
  IO.println s!"best v3 by cap, finite, error (grouped wins ties) = {builderModes[best]!}"

def replay (view : Nat) (planes oracle dir : System.FilePath) : IO Unit := do
  let cap := (← setup (.hierarchy view)).cap
  replayFields view dir
  let samples ← load oracle planes (.hierarchy view)
  let file := dir / s!"frame-{view}-replay.txt"
  let data ← readTrials file samples cap (fun _ m => modes.contains m)
  ensure (data.size == samples.size * 2 * modes.length) "incomplete crossover"
  for group in ["control","escape","crossing"] do
    let subset := samples.toList.filter (fun (_,s) => s.tag == group)
    if subset.isEmpty then continue
    let mut donor := 0
    let mut sameCount := 0
    for (i,_) in subset do
      let f := fun (a b : Bool) =>
        data[(i,if b then 3 else 2,if a == b then "pair" else "otherAT")]!.result
      if follows f cap then donor := donor+1
      if f true false == f true true && f false true == f false false then
        sameCount := sameCount+1
      for v in [2,3] do
        let p := data[(i,v,"pair")]!
        let tail := data[(i,v,"tail64")]!
        ensure (p.atCount == tail.atCount && p.handoff == tail.handoff && p.cursor == tail.cursor &&
          p.atCount == data[(i,5-v,"otherAT")]!.atCount &&
          data[(i,v,"math64")]!.atCount == data[(i,v,"atMath64")]!.atCount &&
          data[(i,v,"atTable64")]!.atCount == data[(i,v,"table64")]!.atCount &&
          data[(i,v,"table64")]!.atCount == data[(i,v,"orbit64")]!.atCount)
          "handoff changed under a downstream-only intervention"
    IO.println s!"{group} n={subset.length} both donors control cap={donor} exact count={sameCount}"
    for v in [2,3] do
      for m in modes do
        let mut exact := 0
        let mut capWrong := 0
        let mut fixes := 0
        let mut losses := 0
        let mut changed := 0
        let mut pastAT := 0
        let mut pastLA := 0
        for (i,s) in subset do
          let p := data[(i,v,"pair")]!
          let t := data[(i,v,m)]!
          let original := wrong cap s.truth p.result
          let now := wrong cap s.truth t.result
          exact := exact + (t.result == s.truth).toNat
          changed := changed + (p.result != t.result).toNat
          capWrong := capWrong + now.toNat
          fixes := fixes + (original && !now).toNat
          losses := losses + (!original && now).toNat
          if s.truth < t.atCount then pastAT := pastAT+1
          else if s.truth < t.handoff then pastLA := pastLA+1
        IO.println s!"v{v} {m} exact={exact} changed={changed} capWrong={capWrong} repaired={fixes} lost={losses} pastAT={pastAT} pastLA={pastLA}"

end PublicationStudy

def main (args : List String) : IO Unit := do
  if let ["--gpu-builders",planes,oracle,reserve,current] := args then
    return ← PublicationStudy.gpuBuilders planes oracle reserve current
  if let ["--gpu-changes",planes,current,oracle] := args then
    return ← PublicationStudy.gpuChanges planes current oracle
  if let ["--prefix",view,dir] := args then
    return ← PublicationStudy.Coefficients.audit (← PublicationStudy.nat view) dir
  if let ["--panels",planes,oracle,reserve] := args then
    for view in [5,11,14,28] do
      let (old,fresh) ← PublicationStudy.checkedPanel view planes oracle reserve
      IO.println s!"view={view} original={old.size} new={fresh.size}"
    return
  if let ["--builders",planes,oracle,reserve,dir] := args then
    return ← PublicationStudy.builders planes oracle reserve dir
  if let ["--replay",v,planes,oracle,dir] := args then
    return ← PublicationStudy.replay (← PublicationStudy.nat v) planes oracle dir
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
