import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnFit
import Std.Data.HashMap

/-! Process the existing runner's orbit-columns.txt and orbit-backends.txt.
Run with the paths of individual files. Warm-up (trial zero) is never
timed. No crossover is extrapolated from short lengths alone. -/
namespace StudyColumns
open FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnTrial
open FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRouting
open FractalSharkProofs.ReferenceOrbit.GPU.Research

abbrev Rows := Array (Array String)

def requireThat (p : Bool) (s : String) : IO Unit := unless p do throw (IO.userError s)

def nat (s : String) : IO Nat := do
  let some n := s.toNat? | throw (IO.userError s!"expected a nonnegative integer {s}")
  return n

def median (a : Array Nat) : Nat :=
  let v := a.qsort (· < ·)
  (v[(a.size-1)/2]!+v[a.size/2]!)/2

/-- Scale setup by completed steps so both charges are in integer units
of 1/completed nanoseconds without rounding a per-step time first. -/
def quote (g : Array (Array Nat)) (method completed : Nat) : IO (Rate × Rate × Rate) := do
  let list := g.filter (fun r => r[6]! == method)
  requireThat (list.size ≥ 3 && list.all (fun r => r[9]! == completed)) "unpaired column runs"
  let setup := (list.map (fun r => r[7]!*completed)).qsort (· < ·)
  let run := (list.map (fun r => r[8]!)).qsort (· < ·)
  return (⟨setup[0]!, run[0]!⟩,⟨median setup,median run⟩,⟨setup.back!,run.back!⟩)

/-- Independent repetitions, including the correlation between setup and
service in each individual run. A strict band win requires *all* measured
values in both sweeps to beat the opposing range within their own sweep.
A proposed credit is tested on the second file without re-fitting. -/
abbrev Key := Nat × Nat × Nat × Nat
abbrev Groups := Std.HashMap Key (Array (Array Nat))

structure Band where
  lo : Nat
  mid : Nat
  hi : Nat
  deriving Inhabited

def measured (rows : Array (Array Nat)) (method : Nat) (fresh : Bool) : Band :=
  let v := ((rows.filter (fun r => r[6]! == method)).map
    (fun r => r[8]! + if fresh then r[7]! else 0)).qsort (· < ·)
  ⟨v[0]!, median v, v.back!⟩

def both (x y : Array Band) (i j : Nat) : Bool :=
  x[i]!.hi < x[j]!.lo && y[i]!.hi < y[j]!.lo

-- Reconstruct only ordinary common-origin arms. The host does not
-- report *which* advances used separate exponents, so their guard depth
-- cannot be recovered by subtracting an aggregate counter.
def observation (g : Groups) (k : Key) (method : Nat) : IO ColumnFit.Row := do
  let rows := g[k]!.filter (fun r => r[6]! == method)
  let x := rows[0]!
  let stop := x[10]! == 1
  let n := x[9]!
  let ends := ColumnPrices.checkpoints n stop
  let hot := n-x[10]!-ends
  let guarded := method == 2
  let attempts := (if skip x[3]! x[3]! > 0 then hot else 0) +
                  (if skip x[3]! x[2]! > 0 then ends else 0)
  requireThat (x[14]! == 0 && x[11]! == (if guarded then attempts else 0) &&
      rows.all (fun r => r.extract 9 15 == x.extract 9 15 && r[2]! == x[2]!))
    "unmatched structural work, cannot fit"
  return ColumnFit.features (x[1]! == 1) guarded x[3]! x[2]! n x[12]! x[13]! stop
    (measured g[k]! method false).mid

def residuals (name : String) (p : ColumnFit.Price) (rows : Array ColumnFit.Row) : IO Unit := do
  if rows.isEmpty then return
  let errors := (rows.map fun r => |ColumnFit.residual p r|/r.ns).qsort (· < ·)
  let m := errors[(errors.size-1)/2]!
  let h := errors[(9*errors.size-1)/10]!
  IO.println s!"{name} n {errors.size} abs error bp p50 {⌊10000*m⌋} p90 {⌊10000*h⌋} max {⌊10000*errors.back!⌋}"

def model (a b : Groups) (keys : Array Key) : IO Unit := do
  -- The training workload is fixed across all widths. The independent
  -- sweep tests the fit, with different scenes and longer runs held out.
  let learn := keys.filter (fun (_,_,v,n) => v == 5 && n == 1061)
  let extra := keys.filter (fun k => !learn.contains k)
  if learn.size < 4 then return
  let mut full : ColumnFit.Price := default
  for arm in [1,2] do
    let rows ← learn.mapM (fun k => observation a k arm)
    let p := ColumnFit.fit rows.toList
    requireThat (ColumnFit.det rows.toList > 0 && ColumnFit.normal p rows.toList &&
      p.fixed ≥ 0 && p.mul ≥ 0 && p.pass ≥ 0) "singular, unphysical or nonoptimal fit"
    let test ← learn.mapM (fun k => observation b k arm)
    IO.println s!"arm {arm} fixed ns {⌊p.fixed⌋} mul fs {⌊1000000*p.mul⌋} pass ns {⌊p.pass⌋}"
    residuals "train" p rows
    residuals "repeat" p test
    residuals "other" p (← extra.mapM (fun k => observation b k arm))
    if arm == 1 then
      full := p
      -- Optimistically assume differences, imbalance and extra storage
      -- are free. Gross arithmetic room is not a measured speedup.
      if (learn[0]!).1 == 1 then
        let mut clears := #[]
        let mut examples := #[]
        for k in learn do
          let (_,w,_,_) := k
          let q ← observation b k 1
          let room := p.mul*ColumnPrices.retained w 0
          let spare := room - q.ns/20
          if spare > 0 then clears := clears.push w
          if [129,178,512,1536,2176,2432,3072,4096].contains w then
            examples := examples.push (w,⌊room⌋,⌊spare⌋)
        IO.println s!"three products gross/spare ns {examples.qsort (fun a b => a.1 < b.1)}"
        IO.println s!"optimistic five percent {clears.qsort (· < ·)}"
    else residuals "transfer full prices to guarded" full test

-- Both alternatives must lose on both files. Avoid comparing the best
-- guarded launch against the worst transform. The report also shows
-- how much a calibration trained on one run transfers to a second.
def alternatives (a b : Groups) (keys : Array Key) : IO Unit := do
  for fresh in [true,false] do
    let mut wins := #[]
    let mut robust := #[]
    let mut large := #[]
    let mut decisions := 0
    let mut missed := 0
    let mut slower := 0
    let mut saving : Int := 0
    for k in keys do
      let (nr,w,_,request) := k
      let s := if nr == 0 then Solver.render else Solver.newton
      let quotes := fun (g : Groups) => #[0,1,2].map (fun m => measured g[k]! m fresh)
      let x := quotes a
      let y := quotes b
      let beats := fun (r : Array Band) => r[2]!.mid < min r[0]!.mid r[1]!.mid
      let clears := fun (r : Array Band) => 100*r[2]!.hi ≤ 95*min r[0]!.lo r[1]!.lo
      if beats x && beats y then wins := wins.push w
      if both x y 2 1 && both x y 2 0 then robust := robust.push w
      if clears x && clears y then large := large.push w
      let current := (direct s w request fresh).toNat
      if clears x then
        decisions := decisions+1
        if !(beats y) then slower := slower+1
        let diff := (y[current]!.mid:Int) - y[2]!.mid
        saving := saving+10000*diff/y[current]!.mid
      else if clears y then missed := missed+1
    IO.println s!"guard vs both fresh {fresh} median {wins.size} disjoint {robust.qsort (· < ·)} five-percent {large.qsort (· < ·)}"
    IO.println s!"training decisions {decisions} missed {missed} losses {slower} mean holdout saving bp {saving/(max 1 decisions:Nat)}"

def against (a b : Groups) : IO Unit := do
  requireThat (a.size == b.size && !a.isEmpty) "mismatched sweeps"
  for solver in [0,1] do
    let s := if solver == 0 then Solver.render else Solver.newton
    let mut keys := #[]
    for k in a.keys do
      let (nr,_,_,_) := k
      if nr == solver then
        let some hold := b[k]? | throw (IO.userError "missing holdout")
        let x := (a[k]!)[0]!
        let y := hold[0]!
        requireThat (x[9]! == y[9]! && x[10]! == y[10]! && x[2]! == y[2]!) "changed work"
        keys := keys.push k
    let mut guardWins := 0
    let mut robust := 0
    let mut robustHot := 0
    let mut widths := #[]
    for k in keys do
      let (_,w,_,_) := k
      let quotes := fun (g : Groups) (f : Bool) => #[0,1,2].map (fun m => measured g[k]! m f)
      let x := quotes a true
      let y := quotes b true
      if x[2]!.mid < x[1]!.mid && y[2]!.mid < y[1]!.mid then
        guardWins := guardWins+1
      if both x y 2 1 then
        robust := robust+1
        widths := widths.push w
      if both (quotes a false) (quotes b false) 2 1 then robustHot := robustHot+1
    IO.println s!"solver {solver}, groups {keys.size}, guarded beats direct median {guardWins}, disjoint fresh {robust} hot {robustHot}, widths {(widths.qsort (· < ·))}"
    alternatives a b keys
    model a b keys
    for budget in [0,10000000,20000000,30000000,40000000,50000000,60000000] do
      let mut choices := 0
      let mut missed := 0
      let mut slower := 0
      let mut robustMiss := 0
      let mut robustLoss := 0
      let mut changed := 0
      let mut gained := 0
      let mut cost := 0
      for k in keys do
        let (_,w,_,request) := k
        let x := #[0,1].map (fun m => measured a[k]! m true)
        let y := #[0,1].map (fun m => measured b[k]! m true)
        let prev := direct s w request true
        let take := ServiceCost.select s w request budget true
        requireThat (ServiceCost.select s w request credit true == prev &&
          ServiceCost.select s w request budget false == direct s w request false)
          "policy mismatch"
        if take then
          choices := choices+1
          if y[0]!.mid < y[1]!.mid then slower := slower+1
          if both x y 0 1 then robustLoss := robustLoss+1
        else
          if y[1]!.mid < y[0]!.mid then missed := missed+1
          if both x y 1 0 then robustMiss := robustMiss+1
        if take != prev then
          changed := changed+1
          if both x y take.toNat prev.toNat then gained := gained+1
        let best := min y[0]!.mid y[1]!.mid
        requireThat (best > 0) "zero time"
        cost := cost + 10000*(y[take.toNat]!.mid-best)/best
      IO.println s!"credit-ms {budget/1000000}, D {choices}, miss-D {missed}, loss-D {slower}, disjoint {robustMiss}/{robustLoss}, changed {changed}, confirmed {gained}, mean holdout regret bp {cost/keys.size}"

def kernel (rows : Rows) : IO Groups := do
  let mut groups : Std.HashMap (Nat × Nat × Nat × Nat) (Array (Array Nat)) := {}
  for r in rows do
    let a ← r.mapM nat
    requireThat (a.size == 15 && a[1]! ≤ 1 && a[3]! ≤ a[2]! && a[3]!*2 > a[2]!) "invalid storage width"
    if a[5]! == 0 then continue
    requireThat (a[9]! > 0 && a[9]! ≤ a[4]! && a[6]! ≤ 2 && a[10]! ≤ 1 &&
      (a[10]! == 0 && a[9]! == a[4]! || a[10]! == 1 && a[1]! == 0) &&
      a[12]! ≤ a[11]! && a[11]!+a[14]!+a[10]! ≤ a[9]! && a[13]! ≤ a[10]! &&
      (a[13]! == 0 || a[9]!%1024 != 1))
      "invalid repair or completion count"
    if a[6]! == 1 then
      requireThat (a[11]! == 0 && a[12]! == 0) "complete product requested a repair"
    let k := (a[1]!,a[3]!,a[0]!,a[4]!)
    groups := groups.insert k ((groups.getD k #[]).push a)
  let keys := groups.keys.toArray.qsort (fun a b =>
    let key := fun (w,x,y,z) => [w,x,y,z]
    compare (key a) (key b) == Ordering.lt)
  requireThat (!keys.isEmpty) "no completed column groups"
  IO.println "solver limbs scene limit ntt/direct/guarded-ns direct-to-ntt-steps bands full-rate price-model fresh-selection"
  for k in keys do
    let (solver,w,v,limit) := k
    let g := groups[k]!
    let n := (g[0]!)[9]!
    requireThat (g.all (fun r => r[9]! == n && r[10]! == (g[0]!)[10]!)) "termination mismatch"
    requireThat (g.size%3 == 0) "partial column trial"
    for trial in [1:g.size/3+1] do
      let tests := g.filter (fun r => r[5]! == trial)
      requireThat (tests.size == 3 && [0,1,2].all (fun m => tests.any (fun r => r[6]! == m)))
        "missing experimental arm"
      for rank in [:3] do
        requireThat ((tests[rank]!)[6]! == (rank+trial-1)%3) "invalid method rotation"
    let (ln,ntt,hn) ← quote g 0 n
    let (ld,dc,hd) ← quote g 1 n
    let (_,gc,_) ← quote g 2 n
    let threshold := if dc.setup ≤ ntt.setup && ntt.step < dc.step then
      toString (first dc ntt) else "-"
    if dc.setup ≤ ntt.setup && ntt.step < dc.step then
      let m := first dc ntt
      requireThat (elapsed dc (m-1) ≤ elapsed ntt (m-1) && elapsed ntt m < elapsed dc m)
        "incorrect break-even"
    -- Keep the entire capture at its own scale. Compare the least
    -- favorable independent startup and service bounds, not a pairing
    -- selected after observing the measurements. An overlap is reported
    -- explicitly so this remains usable on a differently priced device.
    let s := if solver == 0 then Solver.render else Solver.newton
    let setupOk := decide (hd.setup + credit*n ≤ ln.setup)
    let rateOk := decide (hd.step ≤ ln.step + extra s w*n)
    let model := if setupOk && rateOk then "covered" else "unresolved"
    let budgets := [n,1024,16045,116694]
    let predicted := budgets.map fun t => if direct s w t true then "D" else "N"
    for t in budgets do
      if setupOk && rateOk && direct s w t true then
        requireThat (elapsed hd t < elapsed ln t) "invalid direct guarantee"
    if sustained s < w && w ≤ 4096 then
      let lastDirect := (credit-1) / extra s w
      requireThat (direct s w lastDirect true && !direct s w (lastDirect+1) true &&
        !direct s w 0 false) "invalid launch boundary"
    let sign := fun (a b : Nat) => if a < b then "D" else if b < a then "N" else "="
    let bands := budgets.map fun t =>
      if elapsed hd t < elapsed ln t then "D"
      else if elapsed hn t < elapsed ld t then "N" else "?"
    let mut retired := 0
    for r in g do
      if r[6]! != 0 then
        let joins := barriers n r[12]! r[13]! (r[10]! == 1)
        requireThat (joins == 3*(n-r[10]!)+r[10]!+2*(r[12]!+r[13]!)) "bad join count"
        retired := retired+joins
    IO.println s!"{solver} {w} {v} {limit} {ntt.step/n}/{dc.step/n}/{gc.step/n} {threshold} {String.join bands} {sign dc.step ntt.step} {model} {String.join predicted} barriers {retired}"

  return groups

def render (rows : Rows) : IO Unit := do
  let mut groups : Std.HashMap (Nat × Nat × Nat) Rows := {}
  for r in rows do
    requireThat (r.size == 18 && r[14]! == "0" && r[16]! == "0") "failure or decoded mismatch"
    if r[2]! == "0" then continue
    let k := (← nat r[6]!,← nat r[0]!,← nat r[1]!)
    groups := groups.insert k ((groups.getD k #[]).push r)
  let keys := groups.keys.toArray.qsort (fun a b =>
    let key := fun (x,y,z) => [x,y,z]
    compare (key a) (key b) == Ordering.lt)
  requireThat (!keys.isEmpty) "missing published orbits"
  IO.println "limbs view requested ST/MT3/MT9/NTT/direct/guarded-us all-CPU wins"
  for k in keys do
    let (bits,v,limit) := k
    let g := groups[k]!
    let names := if bits ≤ 4096*32 then #["st","mt3","mt9","ntt","direct","guarded"]
      else #["st","mt3","mt9","ntt"]
    let mut times := #[]
    for name in names do
      let data ← (g.filter (fun r => r[4]! == name)).mapM (fun r => nat r[15]!)
      requireThat (data.size == names.size) s!"missing method {name}"
      times := times.push (median data/1000)
    requireThat (g.all (fun r => r[7]! == (g[0]!)[7]! && r[8]! == (g[0]!)[8]!))
      "unequal published length or period"
    let mut wins := 0
    for trial in [1:names.size+1] do
      let group := g.filter (fun r => r[2]! == toString trial)
      requireThat (group.size == names.size && names.all (fun s => group.any (fun r => r[4]! == s)))
        "unpaired render"
      for rank in [:names.size] do
        let arm := group[rank]!
        requireThat (arm[3]! == toString rank && arm[4]! == names[(rank+trial)%names.size]!)
          "invalid rotation"
      if names.size == 6 then
        let elapsed ← names.mapM fun s => do
          let some row := group.find? (fun r => r[4]! == s) | throw (IO.userError "missing rank")
          nat row[15]!
        if elapsed[4]! < min elapsed[0]! (min elapsed[1]! elapsed[2]!) then wins := wins+1
    IO.println s!"{bits/32} {v} {limit} {times} {if names.size == 6 then toString wins else "-"}"

end StudyColumns

def main (args : List String) : IO Unit := do
  StudyColumns.requireThat (!args.isEmpty) "supply orbit-columns.txt or orbit-backends.txt"
  let mut files := #[]
  for path in args do
    let input ← IO.FS.lines path
    StudyColumns.requireThat (input.size > 1) "empty results"
    let rows := (input.extract 1 input.size).map fun t => (t.trimAscii.toString.splitOn " ").toArray
    IO.println path
    if input[0]!.startsWith "view newton storage active" then
      files := files.push (← StudyColumns.kernel rows)
    else if input[0]!.startsWith "view requested trial rank" then StudyColumns.render rows
    else throw (IO.userError "unknown report layout")
  if files.size == 2 then StudyColumns.against files[0]! files[1]!
