import FractalSharkProofs.ReferenceOrbit.LAv3CriticalCost
import FractalSharkProofs.ReferenceOrbit.LAv3Construction
import Std.Data.HashSet

/-! Run with `lean --run StudyPair.lean OUTPUT-DIRECTORY VIEW` on the
3840×2160 captures from CudaLA_4kView*. Optional third argument sets a
limit on distinct numerical replays for a quick partial check. Use
`OUTPUT-DIRECTORY frames` for the native four-scene capture alone. -/
namespace PairStudy
open FractalSharkProofs.ReferenceOrbit.LAv3
open PairArithmetic PairCost

def requireThat (p : Bool) (reason : String) : IO Unit :=
  unless p do throw (IO.userError reason)

def readRows (path : System.FilePath) (header : Bool) : IO (Array (Array String)) := do
  let lines ← IO.FS.lines path
  return (lines.extract header.toNat lines.size).map fun s => (s.trimAscii.toString.splitOn " ").toArray

def number (s : String) : IO Int := do
  let some n := s.toInt? | throw (IO.userError s!"invalid integer {s}")
  return n

def nat (s : String) : IO Nat := do
  let some n := s.toNat? | throw (IO.userError s!"invalid natural {s}")
  return n

/-- Use signed basis points with integer division. Compute the medians
from the two kernel timings of each implementation within each block. -/
def timing (file : System.FilePath) (frames : Bool) : IO Unit := do
  let rows ← readRows file true
  for group in [:(if frames then 1 else 5)] do
    let selected := rows.filter fun r => (frames || r[0]! == toString group) &&
      r[if frames then 0 else 1]! != "-1"
    if selected.isEmpty && group > 2 then continue
    requireThat (selected.size == 48) s!"incomplete quartet series {file} {group}"
    let mut effects : Array Int := #[]
    for block in [:12] do
      let mut first : Int := 0
      let mut second : Int := 0
      for rank in [:4] do
        let r := selected[block*4+rank]!
        let offset := if frames then 0 else 1
        let useThree := (rank == 1 || rank == 2) != (block%2 == 1)
        let version ← nat r[if frames then 2 else 4]!
        requireThat (r[offset]! == toString block && r[offset+1]! == toString rank &&
          version == (if useThree then 3 else 2)) s!"invalid assignment {block} {rank}"
        let nanos ← number r[if frames then 8 else 7]!
        requireThat (nanos > 0) "invalid duration"
        if useThree then second := second+nanos else first := first+nanos
      effects := effects.push ((second-first)*10000/first)
    let a := effects.qsort (· < ·)
    let med := (a[5]!+a[6]!)/2
    IO.println s!"{file.fileName.getD ""} group {group} v3-v2 (bp) {med} [{a[2]!},{a[9]!}]"

/-- A cold preparation includes the reference, which later frames may
reuse. Keep that single observation separate from the alternating pairs.
The warm end-to-end median sums the two intervals of each actual frame. -/
def nativeFrames (dir : System.FilePath) : IO Unit := do
  for v in [5,11,14,28] do
    let file := dir / s!"frame-{v}.txt"
    let rows ← readRows file true
    requireThat (rows.size == 50 && rows.all (·.size == 9)) "incomplete native series"
    let first := rows[0]!
    requireThat ((← nat first[3]!) > 0 && rows.all (fun r =>
      r[3]! == first[3]! && r[5]! == first[5]! && r[6]! == first[6]!))
      "changed cap or orbit"
    timing file true
    for version in [2,3] do
      let warmup := rows[version-2]!
      let arm := rows.filter (fun r => r[2]! == toString version && r[0]! != "-1")
      requireThat (warmup[0]! == "-1" && warmup[1]! == toString (version-2) &&
        warmup[2]! == toString version && arm.size == 24 &&
        arm.all (fun r => r[4]! == warmup[4]!)) "changed table or missing warmup"
      let counts ← IO.FS.readBinFile (dir / s!"frame-{v}-{version}.bin")
      requireThat (counts.size == 3840*2160*8) "unexpected count plane"
      let median := fun (a : Array Nat) =>
        let sorted := a.qsort (· < ·)
        (sorted[11]! + sorted[12]!)/2
      let prepare ← arm.mapM (fun r => nat r[7]!)
      let render ← arm.mapM (fun r => nat r[8]!)
      let total := Array.zipWith (· + ·) prepare render
      IO.println s!"  v{version} ns first prepare {warmup[7]!} warm prepare {median prepare} render {median render} total {median total}"

def work (file : System.FilePath) : IO Unit := do
  let rows ← readRows file true
  requireThat (rows.size ≥ 6 && rows.size%2 == 0) "missing matched-table controls"
  for j in [:rows.size] do
    let a ← rows[j]!.mapM nat
    requireThat (a.size == 29 && a[3]! == 3840*2160) "wrong render geometry"
    let w : Work := ⟨a[6]!,a[14]!,a[15]!,a[19]!,a[20]!,a[26]!,a[28]!⟩
    requireThat (decide (w.groups ≤ w.rows ∧ w.rows ≤ 32*w.groups ∧ w.unique ≤ w.rows ∧
      w.warpSteps ≤ w.scalar ∧ w.scalar ≤ 32*w.warpSteps ∧ w.hits ≤ w.packets ∧
      w.warpSteps ≤ w.packets ∧ w.packets ≤ w.scalar)) "inconsistent warp counters"
    requireThat (a[6]! == a[7]!+a[8]!+a[9]!+a[10]! && a[27]! ≤ w.scalar) "row partition"
    if j ≥ 2 && j%2 == 1 then
      let b ← rows[j-1]!.mapM nat
      -- Scheduling can split a ballot at one logical row differently.
      -- Packet and distinct-address counts are observations, not state.
      for k in [6,10,19,20,27] do
        requireThat (a[k]! == b[k]!) s!"different work on one table {j}/{k}"
    if j < 2 then
      IO.println s!"v{a[0]!} warp steps {w.warpSteps}, row groups {w.groups}, all-hit bp {10000*w.hits/w.packets}"
      for price in [10,25,40,50,65,80,95] do
        for extra in [0,5,15] do
          let p : Prices := ⟨0,0,0,0,0,100,price,extra*w.packets⟩
          let wins := guarded p w < original p w
          requireThat (decide wins == decide ((w.packets*p.check+p.extra)/100+1 ≤ w.hits))
            "break-even disagreement"
  let a ← rows[0]!.mapM nat
  let b ← rows[1]!.mapM nat
  let row := (b[14]!:Int)-a[14]!
  let step := (b[20]!:Int)-a[20]!
  IO.println s!"v3-v2 row groups {row}, scalar groups {step}, crossing row/step x1000 {-(1000*step)/row}"

def compare (file : System.FilePath) : IO Unit := do
  let rows ← readRows file true
  requireThat (rows.size ≥ 3) "missing crossed images"
  for i in [:rows.size] do
    let row ← rows[i]!.mapM nat
    requireThat (row.size == 7 && row[0]! == i) "invalid image group"
    if i == 0 then
      IO.println s!"v2/v3 unequal pixels {row[1]!}, different live deltas {row[6]!}"
    else
      requireThat (row[1]! == 0 && row.extract 3 7 == #[0,0,0,0]) s!"live mismatch group {i}"

def scalar (a : Array Int) (i : Nat) : Option Scalar := do
  let head ← a[11+i*3]?
  let tail ← a[12+i*3]?
  guard (head ≥ 0 && tail ≥ 0)
  return ⟨← a[10+i*3]?,← decode head.toNat,← decode tail.toNat⟩

def replay (a : Array Int) (ftz : Bool) : Option (Snapshot × Snapshot) := do
  let x ← scalar a 0
  let y ← scalar a 1
  let ox ← scalar a 2
  let oy ← scalar a 3
  let zx ← scalar a 4
  let zy ← scalar a 5
  let ux ← scalar a 10
  let uy ← scalar a 11
  let ref : Snapshot := ⟨← scalar a 6,← scalar a 7,← scalar a 8,← scalar a 9,
    ← scalar a 12,← scalar a 13,← scalar a 14,← scalar a 15,a[58]! == 1,a[59]! == 1⟩
  let got ← step ftz (decide (a[8]!+2 ≥ a[5]!)) x y ox oy zx zy ux uy
  return (ref,got)

def eligible (x : Scalar) (reference : Bool) : Bool :=
  let h := abs x.m.hi
  let lo : ℚ := if reference then 1/2 else 1
  decide (-(2^26) ≤ x.e ∧ x.e ≤ 3 ∧ lo ≤ h ∧ h < 2 ∧ abs x.m.lo ≤ 1/2^20)

def guardVote (zx zy dx dy : Scalar) : Bool :=
  let e := max (zx.e + if |zx.m.hi| < 1 then -1 else 0)
    (zy.e + if |zy.m.hi| < 1 then -1 else 0)
  eligible zx true && eligible zy true && eligible dx false && eligible dy false &&
  e ≤ 2 && max dx.e dy.e + 3 ≤ e

/-- The input trace includes the two next reference components as well
as the current components. Reuse a replay only if the entire numerical
record matches, including the two branch decisions and cursor context. -/
def traces (file : System.FilePath) (maxChecks : Nat) (boundary : Bool) : IO Unit := do
  let lines ← IO.FS.lines file
  let mut seen : Std.HashSet (Array Int) := {}
  let mut checked := 0
  let mut skipped := 0
  let mut capped := 0
  let mut hits := 0
  let mut nonzero := 0
  for i in [:lines.size] do
    let a ← (lines[i]!.trimAscii.toString.splitOn " ").toArray.mapM number
    requireThat (a.size == 60 || a.size == 16) s!"invalid transition length {i}"
    let validIndex := if boundary then
      decide (0 ≤ a[3]! ∧ a[3]! < 3840*2160 ∧ a[3]! % 4093 = 0)
    else a[3]! == Int.ofNat (i%2027*4093)
    requireThat (validIndex && 0 ≤ a[7]! && a[7]! ≤ a[9]! &&
      a[9]! ≤ a[4]! && a[6]! ≤ a[7]!) s!"invalid handoff {i}"
    if boundary then
      requireThat (a.size == 60 && ((a[58]! == 0 && a[59]! == 0 && a[7]! == a[9]!) ||
        (a[58]! == 1 && a[59]! == 1 && a[7]! < a[9]!))) "wrong boundary outcome"
    if a.size == 16 then
      requireThat (a[7]! == a[4]!) "unexpected terminal record"
      capped := capped+1
      continue
    requireThat (a[7]! < a[4]! && 0 ≤ a[8]! && a[8]!+1 < a[5]!) "cursor outside reference"
    let key := a.extract 3 a.size
    if seen.contains key then continue
    seen := seen.insert key
    if checked ≥ maxChecks then
      skipped := skipped+1
      continue
    let some (ref,got) := replay a true | throw (IO.userError s!"exceptional arithmetic {i}")
    if ref != got then
      throw (IO.userError s!"sample {i} pixel {a[3]!}, expected {repr ref}, got {repr got}")
    let some zx := scalar a 10 | throw (IO.userError "reference X")
    let some zy := scalar a 11 | throw (IO.userError "reference Y")
    if a[8]!+2 < a[5]! && guardVote zx zy got.nx got.ny then
      requireThat (got.accepted && !got.reset) s!"false shortcut {i}"
      hits := hits+1
    if !got.accepted || got.reset then nonzero := nonzero+1
    checked := checked+1
  requireThat (lines.size > 0 && (boundary || lines.size%2027 == 0)) "missing raster samples"
  if boundary then requireThat (nonzero == checked && hits == 0) "false guard at boundary"
  IO.println s!"samples {lines.size}, capped {capped}, replayed {checked}, shortcut {hits}, escape/reset {nonzero}, unchecked unique {skipped}"

/-- AA1 captures store every count as an unsigned little-endian 64-bit word. -/
def frameWord (plane : ByteArray) (i : Nat) : Nat := Id.run do
  let mut value := 0
  for k in [:8] do
    value := value*256 + plane[8*i+7-k]!.toNat
  return value

/-- Reconstruct the three population sizes and each sampled raster rank
from both complete images. Only paired, finished MPIR counts contribute
to the accuracy comparison. Unfinished and conflicting runs stay visible. -/
def boundedLabels (dir : System.FilePath) (view : String) : IO Unit := do
  let file := dir / s!"bounded-{view}.txt"
  if !(← file.pathExists) then return
  let rows ← readRows file false
  let header := "group x y v2 v3 bits direct guarded budget limit population"
  requireThat (rows.size > 1 && rows[0]! == (header.splitOn " ").toArray) "missing MPIR evidence"
  let frames ← readRows (dir / s!"frame-{view}.txt") true
  requireThat (!frames.isEmpty && frames.all (·.size == 9)) "missing frame metadata"
  let limit ← nat (frames[0]!)[3]!
  requireThat (limit > 0 && frames.all (fun r => r[3]! == toString limit)) "inconsistent cap"
  let width := 3840
  let height := 2160
  let left ← IO.FS.readBinFile (dir / s!"frame-{view}-2.bin")
  let right ← IO.FS.readBinFile (dir / s!"frame-{view}-3.bin")
  requireThat (left.size == width*height*8 && right.size == left.size) "incorrect frame sizes"
  let groups := #["control", "escape", "crossing"]
  let quotas := #[8, 32, 4]
  let mut chosen : Std.HashSet Nat := {}
  let mut data : Array (Array Nat) := #[]
  for r in rows.extract 1 rows.size do
    requireThat (r.size == 11 && groups.contains r[0]!) "malformed replay row"
    let v ← (r.extract 1 r.size).mapM nat
    let i := v[1]!*width+v[0]!
    requireThat (v[0]! < width && v[1]! < height && !chosen.contains i) "invalid coordinate"
    requireThat (frameWord left i == v[2]! && frameWord right i == v[3]!) "count mismatch"
    chosen := chosen.insert i
    data := data.push v
  let bits := (data[0]!)[4]!
  let costBits := max 1024 (bits+256)
  let budget := min limit (max 1 (12000000*1024*1024 / (costBits*costBits)))
  let mut populations := #[0, 0, 0]
  let mut ranks : Std.HashMap Nat (Nat × Nat) := {}
  for i in [:width*height] do
    let a := frameWord left i
    let b := frameWord right i
    if max a b > limit then throw (IO.userError s!"out-of-range count at {i}")
    let g := if a == b then 0 else if max a b < limit then 1 else 2
    if chosen.contains i then ranks := ranks.insert i (g, populations[g]!)
    populations := populations.modify g (·+1)
  for g in [:groups.size] do
    let pop := populations[g]!
    let n := min pop quotas[g]!
    let mut taken := 0
    let mut unfinished := 0
    let mut conflicts := 0
    let mut exactTwo := 0
    let mut exactThree := 0
    let mut closerTwo := 0
    let mut closerThree := 0
    for k in [:data.size] do
      if (rows[k+1]!)[0]! != groups[g]! then continue
      let v := data[k]!
      let i := v[1]!*width+v[0]!
      let rank := (2*taken+1)*pop / (2*n)
      requireThat (taken < n && ranks[i]? == some (g,rank) && v[9]! == pop) "bad raster rank"
      let a := v[5]!
      let b := v[6]!
      requireThat (bits ≥ 256 && v[4]! == bits && v[7]! == budget && v[8]! == limit &&
        max a b ≤ budget) "invalid MPIR budget"
      taken := taken+1
      match Construction.boundedPair limit budget a b with
      | none =>
        if a == b then unfinished := unfinished+1 else conflicts := conflicts+1
      | some observed =>
        let x := (Int.ofNat v[2]! - Int.ofNat observed).natAbs
        let y := (Int.ofNat v[3]! - Int.ofNat observed).natAbs
        if x == 0 then exactTwo := exactTwo+1
        if y == 0 then exactThree := exactThree+1
        if x < y then closerTwo := closerTwo+1
        if y < x then closerThree := closerThree+1
    requireThat (taken == n) "missing replay rows"
    IO.println s!"{groups[g]!} population {pop} bits {bits} budget {budget} resolved {n-unfinished-conflicts}/{n} prefix {unfinished} conflict {conflicts} exact {exactTwo}/{exactThree} closer {closerTwo}/{closerThree}"

def labels (path : System.FilePath) : IO Unit := do
  if !(← path.pathExists) then return
  let rows ← readRows path true
  for group in (rows.map (fun r => r[0]!)).toList.eraseDups do
    let mut n := 0
    let mut exactTwo := 0
    let mut exactThree := 0
    let mut closerTwo := 0
    let mut closerThree := 0
    for row in rows do
      if row[0]! != group then continue
      requireThat (row.size == 8 && row[6]! == row[7]!) "unsettled oracle"
      let count ← number row[6]!
      let x := ((← number row[3]!)-count).natAbs
      let y := ((← number row[4]!)-count).natAbs
      n := n+1
      if x == 0 then exactTwo := exactTwo+1
      if y == 0 then exactThree := exactThree+1
      if x < y then closerTwo := closerTwo+1
      if y < x then closerThree := closerThree+1
    IO.println s!"{group}: n {n}, exact {exactTwo}/{exactThree}, closer {closerTwo}/{closerThree}"


/-- Use the v2-built table with the v3 walker to fit on Views 5 and 14.
Evaluate the second builder as well as two views excluded from the fit. -/
def observation (root : System.FilePath) (view group : Nat) : IO Observation := do
  let dir := root / s!"PairC{view}"
  let raw ← readRows (dir / s!"work-{view}.txt") true
  requireThat (group ≤ 4 && raw.size > 2*group+1) "no such transform control"
  let w ← raw[2*group+1]!.mapM nat
  requireThat (w[1]! == 3 && w[2]! == 0) "expected the transform-disabled v3 walker"
  let rows ← readRows (dir / s!"pair-{view}.txt") true
  let scores ← (rows.filter fun r => r[0]! == toString group &&
    r[1]! != "-1" && r[4]! == "3").mapM fun r => nat r[7]!
  let a := scores.qsort (· < ·)
  requireThat (a.size == 24) "missing kernel timings"
  return ⟨w[14]!,w[20]!,((a[11]!+a[12]!:Nat):ℚ)/2⟩

def calibrate (root : System.FilePath) : IO Unit := do
  let x ← observation root 5 3
  let y ← observation root 14 3
  let p := fit x y
  requireThat (det x y != 0 && 0 < p.1 && 0 < p.2 &&
    predict p x == x.elapsed && predict p y == y.elapsed) "singular or unphysical prices"
  IO.println s!"picoseconds per issued group: LA {⌊1000*p.1⌋}, tail {⌊1000*p.2⌋}"
  for view in [5,11,14,28] do
    for g in [3,4] do
      let z ← observation root view g
      let residual := z.elapsed-predict p z
      IO.println s!"view {view} builder {g-1} measured us {⌊z.elapsed/1000⌋} residual us {⌊residual/1000⌋}"

/-- Require complete blocks, positive device times, the same transform
and (except for the explicit v2 comparison) the same builder. A pilot
has four blocks per arm, a confirmation twelve. Diagnostic launches and
warm-ups never enter the statistic. -/
def candidates (file : System.FilePath) : IO Unit := do
  let rows ← readRows file true
  let data ← (rows.filter fun r => !(r[1]!.startsWith "-")).mapM (fun r => r.mapM nat)
  let groups := (data.map (fun r => r[0]!)).toList.eraseDups
  requireThat (groups == [4,5,6,7,8] || (groups.length == 2 && groups[1]! == 0 &&
    4 ≤ groups[0]! && groups[0]! ≤ 8)) "incomplete candidate experiment"
  let n := if groups.length == 5 then 4 else 12
  for group in groups do
    let a := data.filter fun r => r[0]! == group
    let candidate := if group == 0 then groups[0]! else group
    let baseline := if group == 0 then 2 else 3
    requireThat (a.size == n*4) "incomplete series"
    let mut effects := #[]
    let mut wins := 0
    for block in [:n] do
      let mut first : Int := 0
      let mut second : Int := 0
      for rank in [:4] do
        let r := a[block*4+rank]!
        let right := (rank == 1 || rank == 2) != (block%2 == 1)
        requireThat (r.size == 9 && r[1]! == block && r[2]! == rank && r[5]! == 1 &&
          r[3]! == (if right then 3 else baseline) && r[4]! == (if right then candidate else baseline) &&
          (group == 0 || r[6]! == (a[0]!)[6]!) && r[7]! > 0) "wrong assignment or time"
        if right then second := second+r[7]! else first := first+r[7]!
      if second < first then wins := wins+1
      effects := effects.push ((second-first)*10000/first)
    let sorted := effects.qsort (· < ·)
    let med := (sorted[n/2-1]!+sorted[n/2]!)/2
    let i := if n == 4 then 0 else 2
    IO.println s!"kernel {candidate} vs {baseline}: {wins}/{n} faster, bp {med} [{sorted[i]!},{sorted[n-1-i]!}]"

def chains (file : System.FilePath) : IO Unit := do
  let rows ← readRows file true
  for r in rows do
    let a ← r.mapM nat
    requireThat (a.size == 13 && a[2]! < 3840*2160 && a[9]! < 3840*2160 &&
      a[4]! ≤ a[3]! && a[5]! ≤ a[3]! && a[6]! ≤ a[7]! && a[7]! ≤ a[8]! &&
      a[8]! ≤ a[7]!+a[3]! && a[7]!+a[3]! ≤ a[8]!+1) "invalid dependent chain"
    IO.println s!"AT {a[1]!}, pixel {a[2]!}, longest scalar {a[3]!}, row max {a[10]!}, isolated ns {a[11]!}/{a[12]!}"

/-- Match two launches per arm in each ABBA/BAAB block. Preserve
fractional nanoseconds when taking the median of an even sample. -/
def quartet (path : System.FilePath) (n : Nat) : IO (ℚ × ℚ) := do
  let raw ← readRows path true
  let data ← (raw.filter fun r => r[0]! == "6" && r[1]! != "-1").mapM (fun r => r.mapM nat)
  requireThat ((n == 4 || n == 12) && data.size == 4*n) "incomplete cost trial"
  let mut old := #[]
  let mut new := #[]
  for i in [:n] do
    let mut a := 0
    let mut b := 0
    for j in [:4] do
      let r := data[4*i+j]!
      let right := (j == 1 || j == 2) != (i%2 == 1)
      requireThat (r.size == 9 && r[1]! == i && r[2]! == j && r[3]! == 3 &&
        r[4]! == (if right then 6 else 3) && r[5]! == 1 && r[6]! == 1 && r[7]! > 0)
        "invalid paired kernel assignment"
      if right then b := b+r[7]! else a := a+r[7]!
    old := old.push a
    new := new.push b
  let middle := fun (t : Array Nat) =>
    let a := t.qsort (· < ·)
    ((a[n/2-1]!+a[n/2]! : Nat):ℚ)/4
  return (middle old,middle new)

def packet (root : System.FilePath) (v : Nat) : IO (Array Nat) := do
  let w ← readRows (root / s!"Prod{v}" / s!"work-{v}.txt") true
  requireThat (w.size == 2) "missing AT ablation"
  let a ← w[0]!.mapM nat
  requireThat (a.size == 29 && a[0]! == 3 && a[1]! == 3 && a[2]! == 1 &&
    a[3]! == 3840*2160 && 0 < a[14]! && a[14]! ≤ a[6]! &&
    a[20]! == a[26]! && a[27]! ≤ a[19]! && 0 < a[28]! && a[28]! ≤ a[26]!)
    "inconsistent 4K work trace"
  return a

/-- Use pilot timings and independently logged work counters for the
same scene, table, transform and grid. No confirmation timing enters
the pooled credit. Both transforms and screening change in group 6. -/
def pilot (root : System.FilePath) (v : Nat) : IO Observation := do
  let w ← packet root v
  let (a,b) ← quartet (root / s!"Choice{v}" / s!"pair-{v}.txt") 4
  return ⟨w[28]!, w[26]!, a-b⟩

def budgets (dir : System.FilePath) (v : Nat) (elapsed : ℚ) : IO Unit := do
  let build ← readRows (dir / s!"build-{v}.txt") false
  requireThat (build.size == 3 && (build[0]!)[0]! == "orbit" && (build[2]!)[0]! == "table" &&
    (build[2]!)[1]! == "3") "missing table build"
  let o ← nat (build[0]!)[6]!
  let orCopy ← nat (build[0]!)[7]!
  let b ← nat (build[2]!)[4]!
  let upload ← nat (build[2]!)[5]!
  let first := (o+orCopy+b+upload:Nat)+elapsed
  let cached := (b+upload:Nat)+elapsed
  requireThat (o*b*upload > 0) "zero event duration"
  IO.println s!"  additive ns orbit {o} copy {orCopy} table {b} upload {upload}, build share bp cold {⌊10000*b/first⌋} cached-orbit {⌊10000*b/cached⌋}"
  -- Price each path once. An implementation which also reprices the
  -- kernel has to use the measured total, not this builder-only limit.
  IO.println s!"  five percent target ns cold {⌈first/20⌉} cached {⌈cached/20⌉} kernel {⌈elapsed/20⌉}"

def critical (root : System.FilePath) : IO Unit := do
  let x ← observation root 5 3
  let y ← observation root 14 3
  let rates := fit x y
  requireThat (0 < rates.1 && 0 < rates.2 && det x y != 0 &&
    predict rates x == x.elapsed && predict rates y == y.elapsed) "bad issue prices"
  let a ← pilot root 5
  let b ← pilot root 11
  let wrong := a.rows*b.elapsed-b.rows*a.elapsed
  let credit := CriticalCost.pooled a b
  let floor := wrong/(a.rows+b.rows)
  requireThat (0 < det a b && 0 < wrong && 0 < credit && 0 < (fit a b).2 &&
    |a.elapsed-credit*a.rows| == floor && |b.elapsed-credit*b.rows| == floor)
    "re-evaluate which price constraints are active"
  IO.println s!"pilot unconstrained probe benefit ps {⌊1000*(fit a b).2⌋}, fee-free credit ps {⌊1000*credit⌋}, residual floor ns {⌈floor⌉}"
  for v in [5,11,14,28] do
    let dir := root / s!"Prod{v}"
    let w ← packet root v
    let z ← readRows (dir / s!"chains-{v}.txt") true
    requireThat (z.size == 2) "missing chain controls"
    let c ← z[0]!.mapM nat
    requireThat (c.size == 13 && c[0]! == 3 && c[1]! == 1 && c[3]! ≤ w[20]! &&
      c[4]! ≤ c[3]! && c[11]! > 0 && c[12]! > 0) "invalid dependent tail"
    let (t,u) ← quartet (dir / s!"pair-{v}.txt") 12
    let bulk := predict rates ⟨w[14]!,w[20]!,0⟩
    let fast := bulk-credit*w[28]!
    requireThat (0 < fast && fast ≤ bulk) "negative estimated arm"
    let left := max bulk (c[11]! : ℚ)
    let right := max fast (c[12]! : ℚ)
    let e := |t-left|+|u-right|
    requireThat (|(t-u)-(left-right)| ≤ e) "inconsistent residual"
    IO.println s!"view {v} us measured {⌊t/1000⌋}/{⌊u/1000⌋}, bulk {⌊bulk/1000⌋}/{⌊fast/1000⌋}, max {⌊left/1000⌋}/{⌊right/1000⌋}"
    IO.println s!"  error bp {⌈10000*|t-left|/t⌉}/{⌈10000*|u-right|/u⌉}, observed sum of errors us {⌈e/1000⌉}, predicted saving us {⌊(left-right)/1000⌋}"
    budgets dir v u

end PairStudy

def main (args : List String) : IO Unit := do
  if let [dir,"frames"] := args then return ← PairStudy.nativeFrames dir
  let dir :: view :: rest := args | throw (IO.userError "expected directory and view")
  if view == "critical" then return ← PairStudy.critical (System.FilePath.mk dir)
  if view == "calibrate" then return ← PairStudy.calibrate (System.FilePath.mk dir)
  let path (tag : String) := System.FilePath.mk dir / s!"{tag}-{view}.txt"
  if rest == ["trials"] then
    PairStudy.candidates (path "pair")
    if ← (path "frame").pathExists then PairStudy.timing (path "frame") true
    PairStudy.boundedLabels (System.FilePath.mk dir) view
    if ← (path "chains").pathExists then
      PairStudy.chains (path "chains")
      PairStudy.traces (path "steps") 100000 false
      PairStudy.traces (path "decisions") 100000 true
    return
  let maxChecks ← match rest with
    | [] => pure 100000
    | [n] => PairStudy.nat n
    | _ => throw (IO.userError "optional replay limit")
  PairStudy.timing (path "frame") true
  PairStudy.timing (path "pair") false
  PairStudy.work (path "work")
  PairStudy.compare (path "compare")
  PairStudy.labels (path "oracle")
  PairStudy.traces (path "steps") maxChecks false
