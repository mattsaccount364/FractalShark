import Std
/-! lake env lean --run StudyPanels.lean panel-...-64-...txt [other panels]
    Supply the same geometry and budget in one call. Within a file the
    native runner asserts equality of all six fields before writing a time.
    Medians are taken *after* pairing by trial. Ratios use basis points.
    The two order statistics form a sign interval under independent trials. -/

structure Lane where
  x : Nat
  y : Nat
  atCount : Nat
  laCount : Nat
  count : Nat
  cursor : Nat
  deriving Inhabited

structure Capture where
  header : List Nat
  lanes : Array Lane
  times : List (String × Nat × Nat)

def numbers (ss : List String) : IO (List Nat) := ss.mapM fun x => do
  let some n := x.toNat? | throw (IO.userError "invalid natural number")
  return n

-- Geometry of SamplePanel. The two disjoint sixteen-warp sets sample
-- alternating quarter-cell positions. The last eight warps stress the
-- center. Never interpret many adjacent lanes as independent trials.
def position (width height i : Nat) :=
  let warp := i/32
  let u := warp%16%4
  let v := warp%16/4
  let col := if warp < 32 then (4*u+1+2*((u+warp/16)%2))*(width/16)/16
             else width/32+warp%4-2
  let band := if warp < 32 then (4*v+1+2*((v+warp/16)%2))*(height/2)/16
              else height/4+(warp-32)/4-1
  (col*16+i%16,band*2+i/16%2)

def parsePanel (file : String) : IO Capture := do
  let input ← IO.FS.Handle.mk file .read
  let [mode,w,h,n,atFlag,valid,size] := (← input.getLine).trimAscii.toString.splitOn " "
    | throw (IO.userError "header")
  if mode != "panel" && mode != "raster" then throw (IO.userError "unknown geometry")
  let mut lanes := #[]
  let mut times := []
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    match line.trimAscii.toString.splitOn " " with
    | "lane"::xs =>
      let [a,b,c,d,e,f] ← numbers xs | throw (IO.userError "lane count")
      lanes := lanes.push (Lane.mk a b c d e f)
    | ["time",t,policy,batch,ns] =>
      let [i,k,v] ← numbers [t,batch,ns] | throw (IO.userError "time")
      if k == 0 || i == 0 || i > 15 || v == 0 then throw (IO.userError "invalid trial")
      times := (policy,i,v)::times
    | _ => throw (IO.userError "unknown record")
  let header ← numbers [w,h,n,atFlag,valid,size]
  let width := header[0]!
  let height := header[1]!
  let raster := mode == "raster"
  let expected := if raster then width*height else 1280
  if lanes.size != expected || width == 0 || height == 0 ||
      (raster && (width%16 != 0 || height%16 != 0 || height ≤ 16)) then
    throw (IO.userError s!"invalid {mode} lanes={lanes.size}")
  let mut pixels : Std.HashSet (Nat × Nat) := {}
  for p in lanes, i in [:lanes.size] do
    let xy := (p.x,p.y)
    let target := if raster then
        (i/32%(width/16)*16+i%16,i/32/(width/16)*2+i/16%2)
      else position width height i
    if xy != target || pixels.contains xy ||
        p.x >= header[0]! || p.y >= header[1]! || p.atCount > p.laCount ||
        p.laCount > p.count || p.count > header[2]! then throw (IO.userError s!"invalid lane {i}")
    pixels := pixels.insert xy
  if !(times.any (fun t => t.1 == "classic")) then throw (IO.userError "missing baseline")
  return ⟨header ++ [if raster then 1 else 0],lanes,times⟩

-- Suffix updates are observable. Traversal updates are not a row count
-- because a single row can advance many iterations. Measure the former
-- in issued warp iterations. Sorting by the *future* lifetime is only a
-- ceiling on savings. A one-time queue preserves order and moves all
-- surviving lanes with their complete state, without this oracle.
def warpWork (tails : Array Nat) : Nat := Id.run do
  let mut work := 0
  let mut peak := 0
  for n in tails, i in [:tails.size] do
    peak := max peak n
    if i%32 == 31 then
      work := work+peak
      peak := 0
  return work+peak

#guard warpWork ((Array.replicate 31 1).push 3 |>.push 2) == 5

def tailStudy (c : Capture) : IO Unit := do
  let tails := c.lanes.map fun p => p.count-p.laCount
  let base := warpWork tails
  -- A capped image can contain hundreds of thousands of identical
  -- suffixes. Merge sort keeps this case bounded by O(n log n).
  let sorted := warpWork (tails.toList.mergeSort (· ≥ ·)).toArray
  if sorted > base then throw (IO.userError "warp bound")
  -- At the budget equality of counts can simply mean that neither
  -- computation resolved the lane. Keep these cases visible.
  let capped := c.lanes.foldl (fun k p => if p.count == c.header[2]! then k+1 else k) 0
  IO.print s!"  capped={capped}/{tails.size} scalar laneUpdates={tails.sum} warpUpdates={base} oracle={sorted}"
  for cut in [0,32,256,2048] do
    let head := warpWork (tails.map (min cut))
    let live := (tails.filter (· > cut)).map (· - cut)
    let new := head + warpWork live
    if new < sorted then throw (IO.userError "queue bound")
    let delta := (base : Int)-new
    IO.print s!" cut{cut}:moved={live.size},saved={delta}"
  IO.println ""

def report (c : Capture) : IO Unit := do
  let select := fun name i => do
    let [(_,_,v)] := c.times.filter (fun p => p.1 == name && p.2.1 == i)
      | throw (IO.userError s!"missing or duplicate trial {i} {name}")
    pure v
  for name in (c.times.map Prod.fst).eraseDups.reverse do
    let mut ratios := #[]
    let mut absolute := #[]
    for i in [1:16] do
      let b ← select "classic" i
      let v ← select name i
      ratios := ratios.push ((10000*v+b/2)/b)
      absolute := absolute.push v
    let s := ratios.qsort (· < ·)
    IO.print s!" {name}={((absolute.qsort (· < ·))[7]!)}ns/{s[7]!}[{s[3]!},{s[11]!}]"
  IO.println ""
  tailStudy c

def comparePanel (a b : Capture) : IO Unit := do
  if a.header.take 3 != b.header.take 3 || a.header[6]! != b.header[6]! then
    throw (IO.userError "geometry")
  let mut changed := 0
  let mut maxDiff := 0
  let mut changedAT := 0
  let mut changedLA := 0
  let mut cursor := 0
  let mut capChanged := 0
  let mut bothCapped := 0
  let mut large := 0
  let mut bySet : Array Nat := #[0,0,0]
  for p in a.lanes, q in b.lanes, i in [:a.lanes.size] do
    if p.x != q.x || p.y != q.y then throw (IO.userError "sample order")
    if p.atCount != q.atCount then changedAT := changedAT+1
    if p.laCount != q.laCount then changedLA := changedLA+1
    if p.cursor != q.cursor then cursor := cursor+1
    if min p.count q.count == a.header[2]! then bothCapped := bothCapped+1
    if p.count != q.count then
      changed := changed+1
      -- Raster thirds are contiguous groups of physical warps. The panel
      -- retains discovery, holdout and center groups of 512,512,256.
      let group := if a.header[6]! == 1 then 3*(i/32)/(a.lanes.size/32) else i/512
      bySet := bySet.set! group (bySet[group]!+1)
      let diff := p.count-q.count+(q.count-p.count)
      if max p.count q.count == a.header[2]! then capChanged := capChanged+1
      -- Use the first capture as a comparator, not an escape-time oracle.
      if 10*diff > p.count then large := large+1
      maxDiff := max maxDiff diff
  IO.println s!"AT={changedAT} LA={changedLA} cursor={cursor} final={changed} maxDiff={maxDiff} sets={bySet} capChanged={capChanged} bothCapped={bothCapped} above10pct={large}"

def panelGroup (args : List String) : IO Unit := do
  let a::rest := args | throw (IO.userError "panel files required")
  let first ← parsePanel a
  IO.print s!"{a} {first.header}"
  report first
  (← IO.getStdout).flush
  for name in rest do
    let next ← parsePanel name
    IO.print s!"{name} {next.header}"
    report next
    comparePanel first next
    (← IO.getStdout).flush

def main (args : List String) : IO Unit := do
  for group in args.splitOn "--" do panelGroup group
