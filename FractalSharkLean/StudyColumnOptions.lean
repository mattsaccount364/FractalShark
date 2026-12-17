import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnFit
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Portfolio
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Production

/-! Arithmetic and break-even checks independent of a local timestamp
archive. Run with no arguments. A full scan covers every eligible direct
width. Wider buckets exercise the transform planner only. Hypothetical
grid join prices come from the older 65-block probe and are printed as
sensitivities, never added to measured time. -/
namespace StudyColumnOptions
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open ColumnPrices

def check (ok : Bool) (why : String) : IO Unit := unless ok do throw (IO.userError why)

-- First integral femtosecond price for each removed local join at which
-- the additional two global joins and explicit fee can break even.
def minimum (w sync fee : Nat) : Option Nat :=
  let count := 4*(groups w-1)
  if count == 0 then none else some ((2*sync+fee)/count+1)

def splitPrice (w : Nat) : IO Unit := do
  let mut values := #[]
  for sync in [Cooperative.syncLow,Cooperative.syncHigh] do
    for fee in [0,500000000,2000000000] do
      if let some v := minimum w sync fee then
        check (distributed v sync fee < bill w v &&
          bill w (v-1) ≤ distributed (v-1) sync fee) "block break-even"
        values := values.push ((v+999)/1000)
  IO.println s!"split {w} passes {groups w} joins {localJoins w} resident render/nr {2*groups w}/{4*groups w} minimum ps {values}"

-- For a given count of successful trials, a full guard trial must cost
-- less than that fraction of one complete step. Include overhead for
-- the precheck even on the failed launches.
def repairs (w s n : Nat) (nr : Bool) : IO Unit := do
  let k := ColumnTrial.skip w w
  let h := ColumnTrial.skip w s
  let wide := ServiceCost.chunks n
  let reference := ordinary nr w 0*n
  let subtotal := billProducts nr w s (n-wide) wide 0 0
  let mut headroom := #[]
  for pct in [0,1,5,10,25,50,100] do
    let count := (n*pct+99)/100
    let trial := billProducts nr w s (n-wide) wide count 0
    check (trial == subtotal+ordinary nr w 0*count) "repair omitted"
    headroom := headroom.push ((10000*((reference:Int)-trial))/reference)
  IO.println s!"guard {nr} {w}/{s} steps {n} cuts {k}/{h} gross product savings bp {headroom}"

-- Per-product differences, real-only orbit, adaptive guard depths and
-- setup credits. No bucket beyond MaxActive may become a direct plan.
def sweep : IO Unit := do
  let mut tested := 0
  let mut scenarios := 0
  let mut zeroCheckpoint := 0
  let mut routes := 0
  for power in [8:20] do
    let capacity := 2^power
    for gap in [0,31,256,257] do
      for w in [capacity/2+1,3*capacity/4,capacity] do
        let plan : Production.Space := {storage := capacity, limbs := w, gap}
        let some q := Production.current plan | throw (IO.userError "unsupported transform")
        check (2*Production.span q.width w gap - 1 ≤ 2^q.stage &&
          (2*capacity > 1024 || q.width == 16)) "transform support"
        if gap == 0 && w == capacity then
          let mut costs := #[]
          for nr in [false,true] do
            let r := Portfolio.bill .residues nr w gap
            let f := Portfolio.bill .fft nr w gap
            let t := Portfolio.bill .tensor nr w gap
            let c := Portfolio.bill .cyclic nr w gap
            -- The mixed-radix model uses 31-bit moduli with sequential
            -- rescaling. These are lower bounds in distinct units.
            costs := costs.push (r.calls,r.special,f.special,t.special,c.special)
          IO.println s!"bucket {capacity} width {q.width} NTT {2^q.stage} RNS joins/work FFT work tensor MMA cyclic repair {costs}"
    if capacity > 4096 then
      for solver in [ColumnRouting.Solver.render,.newton] do
        check (!ColumnRouting.direct solver (capacity/2+1) 1 true) "direct above capacity"
      continue
    for w in [capacity/2+1:capacity+1] do
      tested := tested+1
      check (shared w ≤ 49152 && groups w ≤ 17 && pairs w ≤ groups w*256) "Finish layout"
      if ColumnTrial.skip w capacity == 0 then zeroCheckpoint := zeroCheckpoint+1
      for required in [w,capacity] do
        let k := ColumnTrial.skip w required
        for trim in [0,1,2,4,k] do
          let t := k-trim
          let count := retained w t
          check (8*t ≤ length w && 2*square w t == count+diag w t &&
            gauss w t+count == newton w t && render w t ≤ render w 0 &&
            newton w t ≤ newton w 0 && realOnly true w t ≤ gauss w t &&
            2*realOnly false w t ≤ render w t) "arithmetic count"
          scenarios := scenarios+1
      for solver in [ColumnRouting.Solver.render,.newton] do
        for n in [1,43,1023,1024,1025,1061,16045,116694,2^64-1] do
          for fresh in [false,true] do
            let a := ServiceCost.select solver w n 20000000 fresh
            let b := ServiceCost.select solver w n 40000000 fresh
            check (b == ColumnRouting.direct solver w n fresh && (!a || b) &&
              (fresh || a == b)) "credit or reuse"
            routes := routes+1
    for w in [capacity/2+1,capacity] do
      splitPrice w
      for nr in [false,true] do
        repairs w capacity 16045 nr
  IO.println s!"tested widths {tested} cuts {scenarios} route decisions {routes} uncut checkpoints {zeroCheckpoint}"

end StudyColumnOptions

def main : IO Unit := StudyColumnOptions.sweep
