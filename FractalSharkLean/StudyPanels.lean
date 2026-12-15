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
  let lines := (← IO.FS.readFile file).trimAscii.toString.splitOn "\n"
  let ["panel",w,h,n,atFlag,valid,size] := lines.head!.trimAscii.toString.splitOn " "
    | throw (IO.userError "header")
  let mut lanes := #[]
  let mut times := []
  for line in lines.tail! do
    match line.trimAscii.toString.splitOn " " with
    | "lane"::xs =>
      let [a,b,c,d,e,f] ← numbers xs | throw (IO.userError "lane count")
      lanes := lanes.push (Lane.mk a b c d e f)
    | ["time",t,policy,batch,ns] =>
      let [i,k,v] ← numbers [t,batch,ns] | throw (IO.userError "time")
      if k == 0 || i == 0 || i > 15 || v == 0 then throw (IO.userError "invalid trial")
      times := (policy,i,v)::times
    | _ => throw (IO.userError "unknown record")
  if lanes.size != 1280 then throw (IO.userError s!"lanes={lanes.size}")
  let header ← numbers [w,h,n,atFlag,valid,size]
  let mut pixels : Std.HashSet (Nat × Nat) := {}
  for p in lanes, i in [:lanes.size] do
    let xy := (p.x,p.y)
    if xy != position header[0]! header[1]! i || pixels.contains xy ||
        p.x >= header[0]! || p.y >= header[1]! || p.atCount > p.laCount ||
        p.laCount > p.count || p.count > header[2]! then throw (IO.userError s!"invalid lane {i}")
    pixels := pixels.insert xy
  if !(times.any (fun t => t.1 == "classic")) then throw (IO.userError "missing baseline")
  return ⟨header,lanes,times⟩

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

def comparePanel (a b : Capture) : IO Unit := do
  if a.header.take 3 != b.header.take 3 then throw (IO.userError "geometry")
  let mut changed := 0
  let mut maxDiff := 0
  let mut changedAT := 0
  let mut changedLA := 0
  let mut cursor := 0
  let mut bySet : Array Nat := #[0,0,0]
  for p in a.lanes, q in b.lanes, i in [:a.lanes.size] do
    if p.x != q.x || p.y != q.y then throw (IO.userError "sample order")
    if p.atCount != q.atCount then changedAT := changedAT+1
    if p.laCount != q.laCount then changedLA := changedLA+1
    if p.cursor != q.cursor then cursor := cursor+1
    if p.count != q.count then
      changed := changed+1
      bySet := bySet.set! (i/512) (bySet[i/512]!+1)
      maxDiff := max maxDiff (p.count-q.count+(q.count-p.count))
  IO.println s!"AT={changedAT} LA={changedLA} cursor={cursor} final={changed} maxDiff={maxDiff} sets={bySet}"

def panelGroup (args : List String) : IO Unit := do
  let a::rest := args | throw (IO.userError "panel files required")
  let first ← parsePanel a
  IO.print s!"{a} {first.header}"
  report first
  for name in rest do
    let next ← parsePanel name
    IO.print s!"{name} {next.header}"
    report next
    comparePanel first next

def main (args : List String) : IO Unit := do
  for group in args.splitOn "--" do panelGroup group
