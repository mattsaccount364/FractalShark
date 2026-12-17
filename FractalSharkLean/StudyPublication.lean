import FractalSharkProofs.ReferenceOrbit.LAv3Publication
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
def selection (st direct : ByteArray) (records : Samples) : IO Unit := do
  let mut equal := 0
  let mut control := #[]
  let mut different := #[]
  let mut crosses := 0
  for i in [:width*height] do
    let a := word st i
    let b := word direct i
    unless a ≤ limit && b ≤ limit do throw (IO.userError s!"invalid count at {i}")
    if a == b then
      if records.contains i then control := control.push equal
      equal := equal+1
    else if max a b == limit then
      ensure (records.contains i) s!"missing cap crossing at {i}"
      crosses := crosses+1
    else
      different := different.push (min a b,i)
  let strata := 32
  ensure (0 < crosses && equal ≥ strata && different.size ≥ strata && control.size == strata &&
    records.size == 2*strata+crosses) "incomplete sample coverage"
  let ranked := different.qsort fun a b => a.1 < b.1 || a.1 == b.1 && a.2 < b.2
  for i in [:strata] do
    let key := ranked[i*(ranked.size-1)/(strata-1)]!.2
    ensure (control[i]! == i*(equal-1)/(strata-1) && records.contains key)
      "incorrect control or disagreement stratum"
  IO.println s!"4K counts {width*height}, disagreements {different.size+crosses}, crossings {crosses}"

def load (path planes : System.FilePath) : IO Samples := do
  let st ← IO.FS.readBinFile (planes / "st-v3.bin")
  let direct ← IO.FS.readBinFile (planes / "direct-v3.bin")
  ensure (st.size == width*height*8 && direct.size == st.size) "unexpected 4K layout"
  let mut samples : Samples := {}
  let mut checks : Std.HashMap Nat Count := {}
  for r in ← rows (path / "publication-oracle.txt") 16 do
    let i ← nat r[1]!
    let x ← nat r[2]!
    let y ← nat r[3]!
    ensure (x < width && y < height && y*width+x == i) "pixel coordinate mismatch"
    let a ← nat r[4]!
    let b ← nat r[5]!
    let p ← nat r[6]!
    let n ← nat r[9]!
    let verdict : Verdict := ⟨i,n,r[8]! == "escaped"⟩
    let tag := if a == b then "control" else if max a b == limit then "crossing" else "escape"
    ensure (a == word st i && b == word direct i && a ≤ limit && b ≤ limit &&
      r[0]! == tag && r[7]! == "23872" && (r[8]! == "escaped" || r[8]! == "capped") &&
      (if verdict.escaped then n < limit else n == limit)) "inconclusive or inconsistent count"
    let scalar ← nat r[10]!
    let blocks ← nat r[11]!
    let longest ← nat r[12]!
    let rebases ← nat r[13]!
    let attempts := n+verdict.escaped.toNat
    ensure (scalar+2*blocks ≤ attempts && attempts ≤ scalar+longest*blocks &&
      rebases ≤ scalar+blocks && (if blocks == 0 then longest == 0
      else 2 ≤ longest && longest ≤ 116694 && longest == 2^longest.log2))
      "impossible block, scalar or reset counters"
    let v : Count := ⟨tag,a,b,n⟩
    if p == 160 then
      ensure (!samples.contains i) "repeated low precision sample"
      samples := samples.insert i v
    else if p == 640 then
      ensure (!checks.contains i) "repeated high precision sample"
      checks := checks.insert i v
    else throw (IO.userError "expected two completed oracle passes")
  ensure (samples.size == checks.size && samples.size > 0) "incomplete checks"
  for (i,v) in samples.toList do
    ensure (checks[i]? == some v) "oracle disagreement"
  selection st direct samples
  return samples

def summary (samples : Samples) : IO Unit := do
  for group in ["control","escape","crossing"] do
    let a := samples.toList.map Prod.snd |>.filter (·.tag == group)
    let total := fun (f : Count → Bool) => (a.filter f).length
    let cap := total (·.truth == limit)
    let st := total (fun r => r.st == r.truth)
    let gpu := total (fun r => r.direct == r.truth)
    let neither := total (fun r => r.st != r.truth && r.direct != r.truth)
    let cs := total (fun r => (r.st == limit) == (r.truth == limit))
    let cg := total (fun r => (r.direct == limit) == (r.truth == limit))
    let ls := total (fun r => distance r.st r.truth < distance r.direct r.truth)
    let lg := total (fun r => distance r.direct r.truth < distance r.st r.truth)
    ensure (a.length ≥ 1) "missing sample group"
    IO.println s!"{group} n {a.length} cap {cap} exact {st}/{gpu} neither {neither} cap decision {cs}/{cg} closer {ls}/{lg}"

def phases (path : System.FilePath) (data : Samples) : IO Unit := do
  let mut prev : Std.HashMap Nat (Array Nat) := {}
  for name in ["truncate","canonical","window","nearest"] do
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
    if name == "canonical" then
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
  for source in ["truncate","canonical","window","nearest"] do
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
      if source == "canonical" then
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

end PublicationStudy

def main (args : List String) : IO Unit := do
  if let ["--waypoints",dir] := args then return ← PublicationStudy.waypoints dir
  let [planeDir,oracleDir,hostDir] := args |
    throw (IO.userError "expected plane directory, disk report directory, host projection directory")
  let s ← PublicationStudy.load oracleDir planeDir
  PublicationStudy.summary s
  PublicationStudy.ties hostDir
  PublicationStudy.phases hostDir s
  for pair in [false,true] do PublicationStudy.tables hostDir pair
