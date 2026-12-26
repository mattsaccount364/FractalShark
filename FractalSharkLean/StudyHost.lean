import FractalSharkProofs.ReferenceOrbit.GPU.Research.HostFive
import FractalSharkProofs.ReferenceOrbit.LAv3BuilderVariants

/-! Check rotated host-only captures from NewtonCertificate_EndpointReplay
and LAAccuracy_HostBuild. One observation is a whole process. The repeated
calls inside each process do not count as independent votes. -/
namespace StudyHost
open System (FilePath)

def ensure (v : Bool) (message : String) : IO Unit :=
  unless v do throw (IO.userError message)

def nat (v : String) : IO Nat := do
  let some n := v.toNat? | throw (IO.userError s!"invalid natural {v}")
  return n

def read (file : FilePath) (heading : String) : IO (Array (Array String)) := do
  let a ← IO.FS.lines file
  ensure (a.size > 1 && a[0]!.trimAscii.toString == heading) s!"bad header {file}"
  return (a.extract 1 a.size).map fun v => (v.trimAscii.toString.splitOn " ").toArray

def median (t : Array ℚ) : ℚ :=
  let a := t.qsort (· < ·)
  (a[(a.size-1)/2]!+a[a.size/2]!)/2

structure Observation where
  name : String
  time : ℚ
  deriving Inhabited

structure Batch where
  observations : Array Observation
  files : Array String
  deriving Inhabited

def roots (d : FilePath) : IO Batch := do
  let rows ← read (d / "certificate-times.txt") "fixture period recorded goal operation repeats totalNs"
  let mut times := #[]
  let mut keys := #[]
  for row in rows do
    ensure (row.size == 7) "certificate columns"
    let p ← nat row[1]!
    let bits ← nat row[2]!
    let goal ← nat row[3]!
    let n ← nat row[5]!
    let t ← nat row[6]!
    let name := s!"{p}/{bits}/{goal}/{row[4]!}"
    ensure (row[0]! == s!"gpu-{p}-{bits}" && p > 0 && bits > 0 && goal ≥ bits &&
      (goal == bits || (p == 43 && bits == 49152 && goal == 81920)) && n > 0 && t > 0 &&
      ["correct","region","recovered"].contains row[4]! && !keys.contains name) "invalid fixture"
    keys := keys.push name
    times := times.push (⟨name,(t:ℚ)/n⟩ : Observation)
  ensure (times.size == 24) "missing certificate cases"
  return ⟨times,#["certificate-answers.txt"]⟩

def tables (d : FilePath) : IO Batch := do
  let rows ← read (d / "la-host.txt")
    "view format version trial entries stages rows firstNs mergeNs higherNs atNs buildNs convertNs fullNs"
  ensure (rows.size == 8*12) "missing table trials"
  let mut times := #[]
  let mut files := #[]
  for i in [:8] do
    let head := rows[12*i]!
    let name := s!"{head[1]!}-{head[0]!}-{head[2]!}"
    ensure (["hdr64","serial","compressed","hdr32"].contains head[1]! &&
      ["5","11","14","28"].contains head[0]! && ["2","3"].contains head[2]! &&
      !files.contains (name++".fields")) "invalid table key"
    let mut build := #[]
    let mut total := #[]
    for j in [:12] do
      let row := rows[12*i+j]!
      ensure (row.size == 14 && row.extract 0 3 == head.extract 0 3 &&
        row.extract 4 7 == head.extract 4 7 && row[3]! == toString ((j:Int)-1)) "invalid table case"
      let a ← (row.extract 4 14).mapM nat
      ensure (a[0]! > 1 && a[1]! > 0 && a[2]! > 0 && a[7]! > 0 &&
        a[7]!+a[8]! == a[9]!) "table accounting"
      if j != 0 then
        build := build.push (a[7]! : ℚ)
        total := total.push (a[9]! : ℚ)
    times := times.push (⟨name++"/build",median build⟩ : Observation)
    times := times.push ⟨name++"/total",median total⟩
    for suffix in ["","-pair"] do
      if suffix.isEmpty || head[1]! == "hdr64" || head[1]! == "serial" then
        for ext in [".fields",".metadata"] do files := files.push (name++suffix++ext)
  ensure (files.size == 28) "missing row or metadata evidence"
  return ⟨times,files⟩

/-- Each measured pair is adjacent. Swap the starting arm in each
quartet, then repeat in reverse order. Skip a warm-up from both arms. -/
def armB (i : Nat) : Bool :=
  if i < 2 then i == 1 else [1,2,4,7].contains ((i-2)%8)

def folder (root : FilePath) (i : Nat) :=
  let id := (if i < 10 then "00" else "0") ++ toString i
  root / (id ++ if armB i then "B" else "A")

def check (root : FilePath) (la : Bool) : IO Unit := do
  let n := if la then 4 else 8
  let load := if la then tables else roots
  let start ← load (folder root 0)
  let mut data := #[]
  for i in [:2+2*n] do
    let d := folder root i
    let b ← load d
    ensure (b.files == start.files && b.observations.map (·.name) ==
      start.observations.map (·.name)) "inconsistent test order"
    if i ≥ 2 then data := data.push b.observations
  for name in start.files do
    let original ← IO.FS.readBinFile (folder root 0 / name)
    ensure (original.size > 0) "empty answer"
    for i in [1:2+2*n] do
      ensure (original == (← IO.FS.readBinFile (folder root i / name))) s!"changed {name} run {i}"
  IO.println s!"{root}, {start.files.size} identical files per run, {n} measured pairs"
  IO.println "case A-us B-us savings-bp wins first-half-bp second-half-bp"
  let mut repeated := 0
  let mut losses := 0
  for col in [:start.observations.size] do
    let mut old := #[]
    let mut new := #[]
    let mut delta := #[]
    let mut wins := 0
    for j in [:n] do
      let i := j*2
      let flip := armB (i+2)
      ensure (flip != armB (i+3)) "unpaired comparison"
      let a := (data[if flip then i+1 else i]!)[col]!.time
      let b := (data[if flip then i else i+1]!)[col]!.time
      old := old.push a
      new := new.push b
      delta := delta.push (10000*(1-b/a))
      if b < a then wins := wins+1
    let a := median old
    let b := median new
    let change := 10000*(1-b/a)
    let early := median (delta.extract 0 (n/2))
    let late := median (delta.extract (n/2) n)
    let name := (start.observations[col]!).name
    IO.println s!"{name} {⌊a/1000⌋} {⌊b/1000⌋} {⌊change⌋} {wins} {⌊early⌋} {⌊late⌋}"
    -- Promotion counts the delivered table, with conversion charged once.
    if !la || name.endsWith "/total" then
      if change ≥ 500 && min early late ≥ 500 then repeated := repeated+1
      if change < -200 && max early late < -200 then losses := losses+1
  IO.println s!"repeated five percent wins {repeated}, repeated losses above two percent {losses}"

-- The high-period LA v2 capture alone can exceed 3 GiB. Compare chunks
-- and check lengths independently so matching truncated files cannot pass.
private def identical (a b : FilePath) (size : Nat) : IO Unit := do
  let left ← IO.FS.Handle.mk a .read
  let right ← IO.FS.Handle.mk b .read
  let mut offset := 0
  repeat
    let x ← left.read (1024 * 1024)
    let y ← right.read (1024 * 1024)
    ensure (x == y) s!"{a} differs from {b} in chunk starting at {offset}"
    if x.size == 0 then break
    offset := offset + x.size
  ensure (offset == size) s!"{a} expected {size} bytes, got {offset}"

-- Only compare generations within a process. The independent runs must
-- agree on shape and CRC, then we compare the complete uncolored buffers.
private def frameShape (dir : FilePath) (stem : String) : IO (Array String) := do
  let frames ← read (dir / (stem ++ "-frame.txt"))
    "mode prepareNs renderNs totalNs pixelMs generation entries period rows crc"
  let modes := #["cold", "rebuild", "rebuild", "rebuild", "resident"]
  ensure (frames.size == modes.size) s!"incomplete {stem} capture"
  let mut times := #[]
  for i in [:frames.size] do
    let row := frames[i]!
    ensure (row.size == 10 && row[0]! == modes[i]! &&
      row.extract 5 10 == frames[0]!.extract 5 10) "changed reference, table size or CRC"
    let total ← nat row[3]!
    ensure (total == (← nat row[1]!) + (← nat row[2]!)) "invalid frame timing"
    if row[0]! == "rebuild" then times := times.push (total : ℚ)
  IO.println s!"{dir} median rebuild through readback {⌊median times/1000⌋} us"
  let shape := frames[0]!.extract 6 10
  for field in shape.extract 0 3 do
    ensure ((← nat field) > 0) s!"empty {stem} reference or table"
  return shape

-- NativeFrame widens each iteration count to a little-endian UInt64. The
-- fixture checks every rebuild and resident frame against its cold buffer.
def view5 (baseline : FilePath) (candidates : List FilePath) : IO Unit := do
  ensure (!candidates.isEmpty) "expected View 5 comparison captures"
  let shape ← frameShape baseline "view5"
  for candidate in candidates do
    ensure (shape == (← frameShape candidate "view5")) s!"changed View 5 shape or CRC at {candidate}"
    identical (baseline / "view5-counts.bin") (candidate / "view5-counts.bin") (8 * 3840 * 2160)
  IO.println s!"View 5 matched all 3840 x 2160 pixel counts across {candidates.length + 1} captures"

def view10 (oldHost newHost oldFrame newFrame : FilePath) : IO Unit := do
  let shape ← frameShape oldFrame "view10"
  ensure (shape == (← frameShape newFrame "view10")) "changed View 10 shape or CRC"
  let rows ← nat shape[2]!
  for name in ["v3-mt", "v3-st", "v2-mt"] do
    let metadata ← IO.FS.readBinFile (oldHost / (name ++ ".metadata"))
    ensure (metadata.size > 0 && metadata ==
      (← IO.FS.readBinFile (newHost / (name ++ ".metadata")))) s!"changed {name} metadata"
    let file := name ++ ".fields"
    let header ← (← IO.FS.Handle.mk (oldHost / file) .read).read 16
    ensure (header.size == 16) "missing table header"
    -- TableWords emits little-endian 64-bit stage and row counts, then
    -- four words per stage and eighteen words per row including sentinels.
    let word := fun (offset : Nat) => (List.range 8).foldr
      (fun i n => 256*n + header[offset+i]!.toNat) 0
    let stages := word 0
    let count := word 8
    ensure (stages > 0 && count > stages && (name != "v3-mt" || count == rows)) "invalid shape"
    let bytes := 8 * (2 + 4*stages + 18*count)
    identical (oldHost / file) (newHost / file) bytes
    -- The threading flag differs in metadata. All numerical fields must
    -- also match the single-threaded online control for this reference.
    if name == "v3-mt" then
      identical (newHost / file) (newHost / "v3-st.fields") bytes
    IO.println s!"{name} identical {stages} stages and {count} rows"
  identical (oldFrame / "view10-counts.bin") (newFrame / "view10-counts.bin") (8 * 3840 * 2160)
  IO.println "All 3840 x 2160 pixel counts match"

end StudyHost

def main (args : List String) : IO Unit := do
  if let "view5" :: baseline :: candidates := args then
    return ← StudyHost.view5 baseline candidates
  if let ["view10", a, b, c, d] := args then
    return ← StudyHost.view10 a b c d
  let mode :: dirs := args | throw (IO.userError "expected roots or tables and capture directories")
  StudyHost.ensure (!dirs.isEmpty && (mode == "roots" || mode == "tables")) "invalid arguments"
  for dir in dirs do StudyHost.check dir (mode == "tables")
