import Std

/-! Read the archived 256² ReplayPixels output. A row is a scalar handoff
summary, never evidence of raw delta equality. The optional direct file
contains independent MPIR samples at two precisions. A separate builder
mode recognizes the old A/B and the current single-assembly formats. -/
namespace ReplayStudy

structure Sample where
  atCount : Nat
  la : Nat
  cursor : Nat
  old : Nat
  escape : Nat
  deriving BEq, Inhabited, Repr

def parse (line : String) : IO (List Nat) := do
  let some ns := (line.trimAscii.toString.splitOn " ").mapM String.toNat?
    | throw (IO.userError s!"invalid numbers {line}")
  return ns

def differences (a b : Sample) :=
  #[a.atCount != b.atCount, a.la != b.la, a.cursor != b.cursor, a.old != b.old, a.escape != b.escape]

def replay (file : String) (direct : Option String) : IO Unit := do
  let stream ← IO.FS.Handle.mk file .read
  let ["upload_ns",up,"entries",size,"limit",lim,"AT",atFlag] ←
    pure ((← stream.getLine).trimAscii.toString.splitOn " ") | throw (IO.userError "replay header")
  let some [_,entries,limit,atEnabled] := [up,size,lim,atFlag].mapM String.toNat?
    | throw (IO.userError "header fields")
  let mut rows : Array (Array Sample) := #[]
  let mut changed := #[]
  for m in [:4] do
    let mut plane := #[]
    let mut count := 0
    for i in [:65536] do
      let [mode,x,y,k,n,j,o,e] ← parse (← stream.getLine) | throw (IO.userError "replay row")
      if mode != m || x != i%256 || y != i/256 || k > n || n > e || e > limit ||
          j ≥ entries || o > limit || (m == 3 && k != 0) || (atEnabled == 0 && k != 0) then
        throw (IO.userError s!"invalid handoff m={m} x={x} y={y} {k} {n} {j} {o} {e}")
      if o != e then count := count+1
      plane := plane.push (Sample.mk k n j o e)
    rows := rows.push plane
    changed := changed.push count
  unless (← stream.readToEnd).trimAscii.isEmpty do throw (IO.userError "trailing rows")
  IO.println s!"{file} AT={atEnabled} escapeRuleChanges={changed} columns=[AT,LA,cursor,old,escape]"
  -- Original vs repaired v2 rows, then v2 vs v3, then v3 with vs without AT.
  for (a,b) in [(0,1),(1,2),(2,3),(1,3)] do
    let mut diffs := Array.replicate 5 0
    let mut examples := #[]
    let mut largest := 0
    for i in [:65536] do
      let l := rows[a]![i]!
      let r := rows[b]![i]!
      for v in differences l r, j in [:5] do
        if v then diffs := diffs.set! j (diffs[j]!+1)
      if l.escape != r.escape then
        if examples.size < 3 then examples := examples.push (i%256,i/256)
        largest := max largest ((l.escape-r.escape)+(r.escape-l.escape))
    IO.println s!" {a}->{b} changes={diffs} largestEscapeDelta={largest} examples={examples}"
  if let some path := direct then
    let mut points := #[]
    let mut mismatch := Array.replicate 4 0
    for line in (← IO.FS.lines path) do
      let [x,y,bits,old,e,old2,e2] ← parse line | throw (IO.userError "direct row")
      if bits == 0 || x ≥ 256 || y ≥ 256 || points.contains (x,y) ||
          e > limit || old > limit || old != old2 || e != e2 then throw (IO.userError "direct witness")
      points := points.push (x,y)
      let v := rows.map fun plane => plane[y*256+x]!
      for t in v, m in [:4] do
        if t.old != old || t.escape != e then mismatch := mismatch.set! m (mismatch[m]!+1)
      IO.println s!" ({x},{y}) bits={bits} MPIR={old},{e} modes={(v.map fun t => (t.la,t.cursor,t.old,t.escape))}"
    if points.isEmpty then throw (IO.userError "empty comparison")
    IO.println s!" disagreeEitherRule={mismatch} samples={points.size}"
  (← IO.getStdout).flush

def build (file : String) : IO Unit := do
  let data ← (← IO.FS.lines file).mapM parse
  if data.size != 2 && data.size != 4 then throw (IO.userError "builder modes")
  for i in [:2] do
    let idx := i*(data.size/2)
    let row := data[idx]!
    let [v,n,levels,ranges,copies,stageZero,merge,compose,transform] ←
      pure (if data.size == 4 then row.eraseIdx 1 else row) | throw (IO.userError "builder row")
    if v != i || merge > stageZero || n < levels then throw (IO.userError "inconsistent builder")
    let total := stageZero+compose+transform
    -- Merge is nested in stage zero. Do not add it to the construction total.
    IO.println s!"{file} v3={v} rows={n} stages={levels} ranges={ranges} copies={copies} mergeNs={merge} composeNs={compose} buildNs={total}"
    if data.size == 4 then
      let [v',kind,n',levels',ranges',copies',z,m,c,t] ← pure data[idx+1]!
        | throw (IO.userError "AB row")
      if row[1]! != 0 || kind != 1 || [v,n,levels,ranges,copies] != [v',n',levels',ranges',copies'] ||
          z < m then throw (IO.userError "nonmatching table geometry")
      IO.println s!" altMergeNs={m} altBuildNs={z+c+t} mergeSavedNs={(merge:Int)-m} totalSavedNs={(total:Int)-(z+c+t)}"

end ReplayStudy

def main (args : List String) : IO Unit := do
  match args with
  | "--builder" :: f :: tail => (f::tail).forM ReplayStudy.build
  | ["--direct",f,d] => ReplayStudy.replay f d
  | [] => throw (IO.userError "expected [--builder] captures... or --direct replay direct")
  | files => files.forM (ReplayStudy.replay · none)
