import FractalSharkProofs.ReferenceOrbit.LAv3Auto
import FractalSharkProofs.ReferenceOrbit.LAv3Reuse
import FractalSharkProofs.ReferenceOrbit.LAv3PairTail

/-! Analyze completed native frames, not just a directory of screenshots.
The runner checks all 60 captures against the first raw image per variant.
Here we verify the CRC-64, cap and sample geometry again and use actual
per-pixel differences rather than treating a CRC mismatch as an error size. -/
open FractalSharkProofs.ReferenceOrbit.LAv3

namespace AutoStudy

-- Deliberately let later tests depend on preceding decisions. A
-- summary is only reusable when it preserves this evolving control flow.
def sweepWindow : IO Unit := do
  let m : BuildWindow.Machine (Int × Nat) := {
    query := fun (x,i) =>
      ⟨if i%3 == 0 then .step else if i%3 == 1 then .detect else .composite, x⟩
    advance := fun (x,i) hit => (x+(if hit then 1 else -1),i+1)}
  let mut equal := 0
  let mut total := 0
  for x in [:9] do
    for y in [:9] do
      let p : BuildWindow.Settings := ⟨(x:Int)-8,(y:Int)-8⟩
      let first := BuildWindow.trace m p 12 (-4,0)
      let w := BuildWindow.summarize first
      for u in [:9] do
        for v in [:9] do
          let q : BuildWindow.Settings := ⟨(u:Int)-8,(v:Int)-8⟩
          let allow := BuildWindow.permits w q
          if allow != (first == BuildWindow.trace m q 12 (-4,0)) then
            throw (IO.userError "invalid prefix reuse")
          if allow then
            equal := equal+1
            let resumed := BuildWindow.build m q 8 (BuildWindow.build m p 12 (-4,0))
            if resumed != BuildWindow.build m q 20 (-4,0) then throw (IO.userError "continuation")
          total := total+1
  if equal ≤ 81 || total ≤ equal then throw (IO.userError "missing change controls")
  IO.println s!"synthetic comparison controls same={equal} changed={total-equal}"

def controls : IO Unit := do
  sweepWindow
  let cuts : List ℚ := [10^4,10^9,Auto.deep]
  for t in cuts do
    for delta in [(-1:ℚ),0,1] do
      let z := t+delta
      let actual := Auto.resolve z true
      if Auto.usesTable actual != decide (10^9 ≤ z) ||
          Auto.resolve z false != Auto.cpuChoice z ||
          (10^9 ≤ z && Auto.saved false none z != actual) then
        throw (IO.userError "Auto policy mismatch")
  for n in [0,1,Auto.limit32-1,Auto.limit32,Auto.limit32+1,Auto.limit64] do
    let mut x := n
    for _ in [:64] do
      let some m := Auto.load x | throw (IO.userError "counter limit")
      x := Auto.save m
      if n != x || Auto.counter n != Auto.counter x then throw (IO.userError "counter drift")
  if Auto.resolve (10^4) true != .perturbOnly || Auto.resolve (10^9) true != .v3 .single false ||
      Auto.resolve Auto.deep true != .v3 .single true ||
      Auto.feature true != some (.v3 .single true) || (Auto.feature false).isSome ||
      (Auto.reciprocal true true 0).isSome || (Auto.reciprocal false true 1).isSome ||
      (Auto.reciprocal true false 1).isSome then throw (IO.userError "Auto controls")
  if Auto.load (2^64-2) != some (2^64-1) || (Auto.load (2^64-1)).isSome ||
      Auto.renderCount (2^64-2) != Auto.limit64 ||
      Reuse.need 100 5 0 != some 1000 || Reuse.need 100 4 0 != some 1250 ||
      Reuse.need 100 0 0 != none then throw (IO.userError "cost or unsigned boundary")
  for sig in [false,true] do
    for hdr in [false,true] do
      if Auto.saved sig (some hdr) 1 != Auto.saved sig (some hdr) (10^100) then
        throw (IO.userError "embedded metadata")
  IO.println "Auto boundary, format, invalid radius and repeated counter controls passed"

def numbers (xs : List String) : IO (List Nat) := do
  let some v := xs.mapM String.toNat? | throw (IO.userError "bad integer")
  return v

def crcTable : Array UInt64 := (Array.range 256).map fun i => Id.run do
  let mut v : UInt64 := UInt64.shiftLeft i.toUInt64 56
  for _ in [:8] do
    v := if v >>> 63 == 0 then v <<< 1 else (v <<< 1) ^^^ 0x42f0e1eba9ea3693
  return v

def crc (bytes : ByteArray) : UInt64 := Id.run do
  let mut acc : UInt64 := 0
  for i in [:bytes.size] do
    let j := ((acc >>> 56).toUInt8 ^^^ bytes[i]!).toNat
    acc := crcTable[j]! ^^^ (acc <<< 8)
  return acc

def hex (str : String) : IO UInt64 := do
  if str.length != 16 then throw (IO.userError "CRC width")
  let mut x : UInt64 := 0
  for c in str.toList do
    let n := "0123456789abcdef".toList.idxOf c
    if n ≥ 16 then throw (IO.userError "CRC digit")
    x := (x <<< 4) + n.toUInt64
  return x

def read64 (b : ByteArray) (i : Nat) : Nat := Id.run do
  let mut x := 0
  for j in [:8] do x := x + (b[8*i+j]!.toNat <<< (8*j))
  return x

structure Time where
  name : String
  trial : Nat
  warm : Nat
  prep : Nat
  render : Nat
  rows : Nat
  entries : Nat
  period : Nat
  capped : Nat
  check : UInt64
  deriving Inhabited

def Time.total (r : Time) := r.prep+r.render

def readTimes (stem : String) : IO (Array Time) := do
  let lines ← IO.FS.lines (stem++".txt")
  if lines.size != 61 || lines[0]!.trimAscii.toString !=
      "algorithm trial warm prepareNs renderNs rows entries period capped crc" then
    throw (IO.userError "native header/count")
  let mut rows := #[]
  for s in lines.toList.drop 1 do
    let name::rest := s.trimAscii.toString.splitOn " " | throw (IO.userError "native row")
    let [t,w,p,r,n,e,k,c] ← numbers rest.dropLast | throw (IO.userError "timing fields")
    if t > 4 || w > 1 || p == 0 || r == 0 || e < 2 || k > e then throw (IO.userError "timing range")
    rows := rows.push (Time.mk name t w p r n e k c (← hex rest.getLast!))
  return rows

def median (xs : Array Nat) : Nat :=
  let q := xs.qsort (· < ·)
  (q[(q.size-1)/2]!+q[q.size/2]!)/2

structure Frame where
  data : Array Nat
  fresh : Array Time
  warm : Array Time
  deriving Inhabited

def capture (stem name : String) (all : Array Time) (side limit : Nat) : IO Frame := do
  let b ← IO.FS.readBinFile s!"{stem}-{name}.bin"
  if b.size != side*side*8 then throw (IO.userError "wrong pixel count")
  let check := crc b
  let data := (Array.range (side*side)).map (read64 b)
  let capped := (data.filter (· == limit)).size
  if data.any (· > limit) then throw (IO.userError "counter out of range")
  let mut fresh := #[]
  let mut warm := #[]
  let mut frameShape := none
  for trial in [:5] do
    for w in [:2] do
      let [a] := all.toList.filter (fun a => a.name == name && a.trial == trial && a.warm == w)
        | throw (IO.userError "missing or duplicate trial")
      let shape := (a.rows,a.entries,a.period)
      if a.check != check || a.capped != capped || (frameShape.isSome && frameShape != some shape) then
        throw (IO.userError s!"inconsistent {name} frame")
      frameShape := some shape
      if trial != 0 then
        if w == 0 then fresh := fresh.push a else warm := warm.push a
  return ⟨data,fresh,warm⟩

def diff (label : String) (a b : Array Nat) (limit : Nat) : IO Unit := do
  if a.size != b.size then throw (IO.userError "unaligned frame")
  let mut changed := 0
  let mut caps := 0
  let mut peak := 0
  let mut near := 0
  for x in a, y in b do
    if x == y then continue
    changed := changed+1
    if x == limit || y == limit then caps := caps+1
    else
      let gap := max x y - min x y
      if gap ≤ 3 then near := near+1
      peak := max peak gap
  IO.println s!"{label} pixels={a.size} changed={changed} capFlips={caps} within3={near} largestFinite={peak}"

def compare (label : String) (a b : Frame) (limit : Nat) : IO Unit := do
  let ratio := fun (left right : Array Time) =>
    median ((left.zip right).map fun (x,y) => 1000*y.total/x.total)
  let cold := median (b.fresh.map Time.total)
  let live := median (b.warm.map Time.total)
  let hotRender := median (b.warm.map (·.render))
  let old := median (a.warm.map (·.render))
  let gap := (cold : Int)-live
  -- Treat warm as the optimistic lower bound for an exact, retained
  -- bundle. A rebuilt table or a new upload must still be paid.
  IO.println s!"{label} rows={a.fresh[0]!.rows}/{b.fresh[0]!.rows} coldNs={cold} warmNs={live} renderNs={old}/{hotRender} pairedColdWarmPermille={ratio a.fresh b.fresh}/{ratio a.warm b.warm} coldMinusWarmNs={gap}"
  diff label a.data b.data limit

def schedule : Array Nat := Id.run do
  let mut checks := #[]
  -- Geometric delays and one midpoint. This schedule is identical for
  -- every view, budget, scalar format and pixel. Never read a future count
  -- to decide whether to cooperate at the current cut.
  for k in [4:31] do
    checks := (checks.push (2^k)).push (3*2^(k-1))
  return checks

def bill (label : String) (work : Array Nat) (renderNs : Nat) : IO Unit := do
  -- The kernel uses 16x8 blocks. Adjacent pairs of 16x2 warps cover
  -- a 16x4 patch. All live decisions are based on mask populations.
  let mut issued := 0
  let mut polls := 0
  let mut saved := 0
  let mut merged := 0
  let mut moved := 0
  let mut noSavings := 0
  for origin in [:work.size:64] do
    let a := work.extract origin (origin+32)
    let b := work.extract (origin+32) (origin+64)
    let x := a.foldl max 0
    let y := b.foldl max 0
    issued := issued+x+y
    let mut took := false
    for cut in schedule do
      polls := polls+1
      let u := (a.filter (· > cut)).size
      let v := (b.filter (· > cut)).size
      if u == 0 || v == 0 then break
      if PairTail.combine u v then
        let joined := PairTail.after x y cut
        if joined ≥ x+y || joined + (min x y - cut) != x+y then
          throw (IO.userError "warp savings identity")
        saved := saved + (x+y-joined)
        moved := moved + min u v
        merged := merged+1
        took := true
        break
    if !took then noSavings := noSavings+1
  if merged+noSavings != work.size/64 || saved > issued then throw (IO.userError "warp coverage")
  -- Relative to scalar time, one issue per mask and two per transfer
  -- are a sensitivity point, not measurements of warp synchronization.
  let fees := polls+2*moved
  let share := fun cost => if saved ≤ cost then none else some ((50*issued+(saved-cost-1))/(saved-cost))
  let ns := if issued == 0 then 0 else renderNs*saved/issued
  IO.println s!"{label} issued={issued} saved={saved} polls={polls} merges={merged} moved={moved} minTailPermilleFor5pct={share 0}/{share fees} optimisticNs={ns}"

def replay (dir : String) (view limit : Nat) (scalar : String) (v3 : Bool) (f : Frame) :
    IO (Array Nat) := do
  let tag := if v3 then "v3" else "v2"
  let stem := s!"raster-{view}-1-{scalar}-0.txt"
  let label := s!"{view}/{scalar}/{tag}"
  let [old,new] := (← IO.FS.lines s!"{dir}/builder-{stem}").toList | throw (IO.userError "builder")
  let [ver,n,stages,ranges,copied,firstStage,join,higher,atTime] ←
    numbers ((if v3 then new else old).trimAscii.toString.splitOn " ") | throw (IO.userError "cost")
  if (ver == 1) != v3 || ver > 1 || n != f.fresh[0]!.rows || join > firstStage || copied > n ||
      stages == 0 || firstStage == 0 then throw (IO.userError "builder alignment")
  let fresh := median (f.fresh.map Time.total)
  let paid := firstStage+higher+atTime -- merge is nested inside stage firstStage
  IO.println s!"{label} stage0Ns={firstStage} mergeNs={join} higherNs={higher} atNs={atTime} ranges={ranges} copied={copied} buildColdPermille={1000*paid/fresh}"
  if v3 then
    let cold := median (f.fresh.map (·.prep))
    let warm := median (f.warm.map (·.prep))
    let credit := Reuse.credit cold warm paid
    -- Compare paired preparation times within each trial. Debit twice
    -- the entire builder observation in the least favorable pair as a
    -- sensitivity. Neither transfer is a measured settings-switch time.
    let low := ((f.fresh.zip f.warm).map fun (c,w) => Reuse.credit c.prep w.prep (2*paid)).foldl min cold
    let worst := (f.fresh.map Time.total).foldl max 0
    let stage := Reuse.need fresh firstStage 0
    let all := Reuse.need fresh paid 0
    let fee := (worst+99)/100
    IO.println s!"{label} coldWarmPrepNs={cold}/{warm} orbitRoomNs={credit}/{low} requiredPermille(stage0,table,base,baseStress)={stage},{all},{Reuse.need fresh credit 0},{Reuse.need worst low fee}"
  let file ← IO.FS.Handle.mk s!"{dir}/{tag}-{stem}" .read
  let ["upload_ns",_, "entries",nRef,"limit",budget,"AT",atFlag] :=
    (← file.getLine).trimAscii.toString.splitOn " " | throw (IO.userError "replay header")
  if nRef.toNat? != some f.fresh[0]!.entries || budget.toNat? != some limit ||
      (atFlag != "0" && atFlag != "1") then throw (IO.userError "replay mismatch")
  let mut work := Array.replicate (256*256) 0
  let mut original := #[]
  let mut current := #[]
  let mut plain := #[]
  let mut oldChanged := 0
  let mut active := 0
  for mode in [:4] do
    let mut different := 0
    let mut atUsed := 0
    for i in [:256*256] do
      let [m,x,y,atCount,handoff,cursor,legacy,done] ← numbers
        ((← file.getLine).trimAscii.toString.splitOn " ") | throw (IO.userError "handoff row")
      if mode != m || x != i%256 || y != i/256 || atCount > handoff || handoff > done ||
          done > limit || legacy > limit || (mode == 3 && atCount != 0) then
        throw (IO.userError "handoff counters/order")
      if atCount != 0 then atUsed := atUsed+1
      if done != f.data[i]! then different := different+1
      if mode == 0 then original := original.push done
      if mode == 1 && original[i]! != done then oldChanged := oldChanged+1
      if mode == 2 then
        current := current.push done
        if handoff < limit then
          active := active+1
          if cursor ≥ f.fresh[0]!.entries then throw (IO.userError "scalar cursor")
        let target := (y/8*16 + x/16)*128 + y%8*16 + x%16
        work := work.set! target (PairTail.attempts limit handoff done)
      if mode == 3 then plain := plain.push done
    -- The captured corpus is a controlled crossover. Swapping only
    -- the traverser must preserve the corresponding builder's frame.
    if (mode == 1 || mode == 2) && different != 0 then
      throw (IO.userError s!"{label} traversal changed {different} pixels with fixed rows")
    IO.println s!"{label} mode={mode} ATused={atUsed} vsNative={different}"
  unless (← file.getLine).isEmpty do throw (IO.userError "trailing records")
  IO.println s!"{label} historicalVsCurrent={oldChanged} handoffs={active}"
  diff (label++" AT-off") current plain limit
  if v3 then bill label work (median (f.warm.map (·.render)))
  return current

def study (dir : String) (opt : Option String) (view side limit : Nat) : IO Unit := do
  let stem := s!"{dir}/native-{view}-{side}-{limit}"
  let all ← readTimes stem
  let mut results := #[]
  for scalar in ["32","64","2x32"] do
    let label := s!"{view}/{scalar}"
    let old ← capture stem s!"GpuHDRx{scalar}PerturbedLAv2" all side limit
    let new ← capture stem s!"GpuHDRx{scalar}PerturbedLAv3" all side limit
    compare label old new limit
    results := results.push new.data
    if scalar != "2x32" then
      if let some path := opt then
        let a ← replay path view limit scalar false old
        let b ← replay path view limit scalar true new
        diff (label++" builder-only") a b limit
        if view == 11 && scalar == "64" then
          let direct ← IO.FS.lines s!"{path}/direct-raster-11-1-64-0.txt"
          if direct.size != 5 then throw (IO.userError "direct samples")
          for r in direct do
            let [x,y,p,u,v,u2,v2] ← numbers (r.trimAscii.toString.splitOn " ")
              | throw (IO.userError "direct")
            if x ≥ side || y ≥ side || p != 2752 || u != u2 || v != v2 then
              throw (IO.userError "direct control")
            let i := y*side+x
            IO.println s!"direct {x},{y} reference={v} v2={old.data[i]!} v3={b[i]!} v3UsingV2Rows={a[i]!}"
    (← IO.getStdout).flush
  diff s!"{view}/v3 32-64" results[0]! results[1]! limit
  diff s!"{view}/v3 2x32-64" results[2]! results[1]! limit

end AutoStudy

def main (args : List String) : IO Unit := do
  AutoStudy.controls
  match args with
  | [] => return
  | [dir] | [dir,_] =>
    for (view,limit) in [(5,4718592),(11,2880000),(14,2147483646)] do
      AutoStudy.study dir args[1]? view 256 limit
  | [dir,path,more,smoke] =>
    for view in [25,26,28] do AutoStudy.study more none view 128 1000000
    AutoStudy.study smoke none 30 128 8192
    for (view,limit) in [(5,4718592),(11,2880000),(14,2147483646)] do
      AutoStudy.study dir (some path) view 256 limit
  | _ => throw (IO.userError "expected [native1 [replay1 [native2 nativeSmoke30]]]")
