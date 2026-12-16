import FractalSharkProofs.ReferenceOrbit.GPU.Research.ReducedProduct
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RootTrace

/-! Sweep the exact alternatives under one resident 170 × 512 grid.
Run without arguments for dimensionless counts. With captures, use
StudyRedesign.lean cost1 pub1 nrPass nrTiming/runner.log packing.
A timing ceiling is a screen for a new implementation, never a timing. -/
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open RedesignCost

namespace Redesign

def lanes := 170*512

inductive Formula | independent | shared
  deriving BEq, Repr

structure Profile where
  rates : RedesignCost.Prices
  carryPasses : Nat
  reserve : Nat -- percentage of published time left intact on rendering
  label : String
  formula : Formula

def channels (p : Profile) (nr : Bool) :=
  if p.formula == .shared then Schedule.products nr else school nr

-- Normalize x+y, x-y and (for the derivative) a+b before multiplying.
-- Charge for these operand passes, a full-width Gauss subtraction and
-- a new synchronization. The remaining carries are in the main quote.
def prework (p : Profile) (nr : Bool) (words : Nat) :=
  if p.formula == .shared then (if nr then 5 else 2)*words*p.carryPasses else 0

def fence (p : Profile) := if p.formula == .shared then 1 else 0

def signedWords (p : Profile) (bits : Nat) :=
  rounds (bits + fence p) 32 + 1

-- The same probe has both a cheap control and an operation-specific
-- dependency chain. A negative paired interval cannot be a price.
def probes (dir : String) : IO (Array Profile) := do
  let mut data := #[]
  for s in ← IO.FS.lines s!"{dir}/probes-170-512.txt" do
    let op::fields := s.trimAscii.toString.splitOn " " | throw (IO.userError "probe row")
    let some [i,n,r,ns] := fields.mapM String.toNat? | throw (IO.userError "probe fields")
    if i < 1 || i > 15 || n != 256 || r == 0 || ns == 0 then throw (IO.userError "probe shape")
    data := data.push (op,i,r,ns)
  let get : String → Nat → IO (Nat × Nat) := fun op i => do
    let [(_,_,r,t)] := data.toList.filter (fun v => v.1 == op && v.2.1 == i)
      | throw (IO.userError "missing or duplicate trial")
    pure (r,t)
  let mut mul := #[]
  let mut sync := #[]
  let mut publish := #[]
  for op in ["mul","dp4a","extend","mod","sync","publish"] do
    let mut delta := #[]
    let mut gross := #[]
    for i in [1:16] do
      let (r,x) ← get op i
      let (rc,y) ← get "control" i
      if rc != r then throw (IO.userError "probe occupancy")
      let n : Nat := if op == "sync" || op == "publish" then 512 else 256
      delta := delta.push (((x:Int)-y)/n)
      gross := gross.push (rounds x n)
    let z := delta.qsort (· < ·)
    let g := gross.qsort (· < ·)
    IO.println s!"{op} ns/grid round paired={z[3]!},{z[7]!},{z[11]!} gross={g[3]!},{g[7]!},{g[11]!} resolved={decide (0 < z[3]!)}"
    if op == "mul" then mul := g
    if op == "sync" then
      if z[3]! ≤ 0 then throw (IO.userError "unresolved synchronization")
      sync := g
    if op == "publish" then publish := g
  -- Use *gross* durations for a fully populated issue round, including
  -- the control chain. A word visit is a sensitivity assumption. A high
  -- stress join costs twice the upper published (two-join) price per join.
  return #[⟨⟨lanes,mul[3]!,rounds mul[3]! 2,sync[3]!⟩,1,20,"optimistic",.independent⟩,
    ⟨⟨lanes,mul[7]!,mul[7]!,publish[7]!⟩,2,35,"middle",.independent⟩,
    ⟨⟨lanes,mul[11]!,2*mul[11]!,2*publish[11]!⟩,4,50,"stress",.independent⟩]

structure Design where
  k : Nat
  work : Work
  deriving Repr

-- Three full 32-bit word operations per butterfly, then a separate
-- allowance for local carry and reduction. One global handoff between
-- stages, one after the wide point products, three for normalization
-- and publication. No separate host launches, queues or free overlap.
def shift (profile : Profile) (nr : Bool) (bits k : Nat) : Design :=
  let w := words nr bits k
  let n := 2^(k+1)
  let leaf := channels profile nr*n*w*w
  let normalize := (Schedule.transforms nr + 2*channels profile nr)*n*w
  let visits := profile.carryPasses*(shiftVisits nr bits k + normalize + leaf)
  ⟨k,⟨leaf,visits+prework profile nr (n*w),2*(k+1)+4+fence profile⟩⟩

-- General signed limbs, including a high sign word. The nominal cut
-- leaves at least 32 guard bits. The supplied bit width already includes
-- any exponent alignment, working guards, and derivative growth provision.
def high (profile : Profile) (nr : Bool) (bits k : Nat) : Design :=
  let n := 2^k
  let w := (bits-32)/(32*n)
  let extra := signedWords profile bits - n*w
  let leaf := channels profile nr * shortCost w k extra extra
  -- Budget the high diagonals and their carries. Four joins for the
  -- partials, reduction, carry and acceptance fence. A failed step
  -- additionally pays the incumbent step in the replay sensitivity.
  let visits := profile.carryPasses*(leaf + 2*channels profile nr*(n*w+extra))
  ⟨k,⟨leaf,visits + prework profile nr (n*w+extra),4 + fence profile⟩⟩

-- Depth zero is a real computation (a single tile, or a transform
-- of length two). Never price an empty candidate set at zero.
def choose (rates : RedesignCost.Prices) (init : Design) (xs : List Design) : Design :=
  xs.foldl (fun a b => if price rates b.work < price rates a.work then b else a) init

def cuts (bits : Nat) := (List.range bits.log2).map (·+1) |>.filter (fun k => 32*2^k+32 ≤ bits)

def choices (p : Profile) (nr : Bool) (bits : Nat) : Design × Design :=
  (choose p.rates (shift p nr bits 0) (((List.range bits.log2).map (·+1)).map (shift p nr bits)),
    choose p.rates (high p nr bits 0) ((cuts bits).map (high p nr bits)))

-- Reprice the same high product with an actual work distribution.
-- Full signed diagonals at the cut are charged, even when only part
-- of that diagonal survives the recursive square omission.
def teamTime (p : Profile) (nr : Bool) (bits k : Nat) : Nat :=
  let n := signedWords p bits
  let chunks := 2^k
  let w := (bits-32)/(32*chunks)
  let columns := channels p nr * (2*n-1-(chunks-1)*w)
  let team := fun r => StripedProduct.striped p.rates 170 512 r columns n p.carryPasses
  let prepare := price p.rates ⟨0,prework p nr n,fence p⟩
  prepare + [2,4,8,16].foldl (fun best r => min best (team r)) (team 1)

-- Issue waves and aggregate work can favor different tile depths.
def warpTime (p : Profile) (nr : Bool) (bits : Nat) : Nat :=
  (cuts bits).foldl (fun best k => min best (teamTime p nr bits k)) (teamTime p nr bits 0)

def incumbent (nr : Bool) (storage active gap : Nat) : Option Production.Shape :=
  let space : Production.Space := {storage,limbs := active,gap,threads := 512}
  if nr then Production.trial space 16 else Production.current space

def sweep (p : Profile) : IO Unit := do
  IO.println "base=(digit bits,log2 length,butterflies,joins per 1024 steps)"
  let mut count := 0
  let mut unsupported := 0
  for s in Schedule.supported do
    for a in [s/2+1,3*s/4,s] do
      for gap in [0,64] do
        for lost in [0,64,32*a] do
          let effective := Schedule.compensate a lost
          let some storage := Schedule.capacity effective
            | unsupported := unsupported+1; continue
          for nr in [false,true] do
            let some base := incumbent nr s a gap | throw (IO.userError "invalid baseline")
            let bits := 32*effective+gap
            if bits < 64 then throw (IO.userError "insufficient guard space")
            let (f,h) := choices p nr bits
            let k := f.k
            let w := words nr bits k
            let len := 2^(k+1)
            if h.work.products == 0 || f.work.products == 0 || storage < effective || bits < 32*a+gap+lost ||
                payload bits k * 2^k < bits || width nr bits k < coeffBits nr bits k ||
                width nr bits k % 2^k != 0 || (w*32 ≤ width nr bits k) then
              throw (IO.userError "capacity mismatch")
            let cells := Schedule.transforms nr * Schedule.pairs base.stage
            let d := Schedule.dims nr true base.stage
            count := count+1
            if a == s && gap == 0 && lost == 0 then
              IO.println s!"{p.label} storage={s} nr={nr} base=({base.width},{base.stage},{cells},{Production.joins nr d 1024}) shift=(N{len},K{width nr bits k},W{w},mul{f.work.products},visits{f.work.visits},joins{f.work.joins}) direct=(depth{h.k},mul{h.work.products}) stripedQuote={warpTime p nr bits}"
  IO.println s!"{p.label} certified-dimension screens={count} outside compensation capacity={unsupported} before solver split"

structure Bill where
  old : Nat
  fixed : Nat
  steps : Nat
  shiftCost : Nat
  directCost : Nat
  stripedCost : Nat
  deriving Inhabited

def showBill (tag : String) (b : Bill) : IO Unit := do
  let room := fun (cost : Nat) => CompletionCosts.ceiling (95*b.old/100) (b.fixed+cost) b.steps
  let share := fun (cost : Nat) => rounds ((b.fixed+cost)*1000) b.old
  IO.println s!"{tag} baseNs={b.old} fixedNs={b.fixed} steps={b.steps} shiftPermille={share b.shiftCost} directPermille={share b.directCost} stripedPermille={share b.stripedCost} unpricedNsPerStepFor5pct=({room b.shiftCost},{room b.directCost},{room b.stripedCost})"

-- A significand width in the driver is not a bound on a fixed-grid
-- derivative. Include an alignment/growth sensitivity and a full doubling.
inductive Padding | extra (bits : Nat) | twice
  deriving Repr, BEq

def payloadWidth (active : Nat) : Padding → Nat
  | .twice => 64*active
  | .extra margin => 32*active+margin

def render (dir : String) (p : Profile) (view limit : Nat) (reserve : Padding) : IO Bill := do
  let file := s!"{dir}/orbit-{view}-{limit}"
  let mut times := #[]
  let mut header := none
  for line in ← IO.FS.lines (file++".txt") do
    let some [v,l,prec,auto,t,period,entries,us] :=
      (line.trimAscii.toString.splitOn " ").mapM String.toNat? | throw (IO.userError "orbit row")
    if v != view || l != limit || prec == 0 || auto > 1 || t != times.size || us == 0 ||
        entries ≤ 1 || entries > l+1 || (period != 0 && period != entries) then
      throw (IO.userError "invalid orbit row")
    let h := (prec,auto,period,entries)
    if header.isSome && header != some h then throw (IO.userError "changing orbit header")
    header := some h
    times := times.push (1000*us)
  let some (prec,auto,period,entries) := header | throw (IO.userError "empty")
  let raw ← System.FilePath.metadata (file++".bin")
  if raw.byteSize.toNat != 16+32*entries || times.size != (if limit > 100000 then 1 else 6) then
    throw (IO.userError "incomplete publication series")
  let paid := if times.size == 1 then times[0]! else ((times.extract 1 times.size).qsort (· < ·))[2]!
  let n := entries-1
  let some s := Schedule.capacity (rounds prec 32) | throw (IO.userError "unsupported storage")
  let active := Production.active s prec
  let some actual := incumbent false s active 0 | throw (IO.userError "plan failure")
  let widthBits := payloadWidth active reserve
  if widthBits < 64 then throw (IO.userError "insufficient guard space")
  let (f,h) := choices p false widthBits
  let b : Bill := ⟨paid,rounds (paid*p.reserve) 100,n,n*price p.rates f.work,n*price p.rates h.work,
    n*warpTime p false widthBits⟩
  let kind := if period == 0 then "prefix" else "published"
  showBill s!"{p.label} {kind} view={view} samples={times.size} autoGpu={auto} active={active} inputBits={widthBits} shape0={actual.width}/{actual.stage} k={f.k}/{h.k}" b
  return b

def solve (dir log : String) (p : Profile) (period bits : Nat) (reserve : Padding) : IO Bill := do
  let stem := s!"{dir}/gpu-{period}-{bits}"
  let (_,_,w) ← RootTrace.readRequest (stem++".root") period bits
  let rows ← RootTrace.readPasses (stem++".passes") period bits w
  let b ← RootTrace.timings log period bits
  let mut s := 0
  let mut t := 0
  let mut stripes := 0
  let mut charged := 0
  for row in rows do
    let widthBits := payloadWidth row.active reserve
    if widthBits < 64 then throw (IO.userError "insufficient guard space")
    let (f,h) := choices p true widthBits
    s := s+period*price p.rates f.work
    t := t+period*price p.rates h.work
    stripes := stripes+period*warpTime p true widthBits
    charged := charged+row.launch
  -- Resetting old tables, original certificate and all host work are
  -- retained. Launch times are transferred from a separate trace. Never
  -- reclaim more than the elapsed solve minus its measured certificate.
  let paid := b.gpu.mid
  let replaced := min (paid-b.check.mid) (if p.label == "stress" then 3*charged/4 else charged)
  let result : Bill := ⟨paid,paid-replaced,rows.size*period,s,t,stripes⟩
  showBill s!"{p.label} verified p={period} bits={bits} cpuMtNs={b.mt.mid}" result
  return result

def combined (p : Profile) (a b : Bill) : IO Unit := do
  let base : CompletionCosts.Pair := ⟨a.old,b.old⟩
  for (name,x,y) in [("shift",a.shiftCost,b.shiftCost),("short",a.directCost,b.directCost),
      ("striped",a.stripedCost,b.stripedCost)] do
    let trial : CompletionCosts.Pair := ⟨a.fixed+x,b.fixed+y⟩
    let num := CompletionCosts.numerator base trial
    let den := CompletionCosts.denominator base
    let both := 100*trial.render ≤ 95*a.old && 100*trial.solve ≤ 95*b.old
    IO.println s!"{p.label} pairNs=({a.old},{b.old}) {name} equalWeightPermille={rounds (1000*num) den} bothHaveRoom={both}"

-- Full packing captures isolate setup and execution. They are *not*
-- publication timings. Compare contemporary guarded choices with the
-- forced challenger, including the neighboring no-wide controls.
def packing (dir : String) (p : Profile) : IO Unit := do
  let mut records := #[]
  let mut keys := #[]
  for line in (← IO.FS.lines s!"{dir}/packing-full.txt").toList.drop 1 do
    let some [v,s,a,l,t,w,setup,ns,n,status,wide,probes] :=
      (line.trimAscii.toString.splitOn " ").mapM String.toNat? | throw (IO.userError "packing")
    if t == 0 then continue
    if t > 4 || n > l || n == 0 || status != 2 || ns == 0 || setup == 0 ||
        probes == 0 || wide > probes || Schedule.capacity a != some s then
      throw (IO.userError "inconsistent packing trace")
    let key := (v,s,a,n)
    if !keys.contains key then keys := keys.push key
    records := records.push (key,t,w,ns,wide,probes)
  if keys.size != 14 then throw (IO.userError "incomplete full sample")
  for key in keys do
    let (v,s,a,n) := key
    let some base := incumbent false s a 0 | throw (IO.userError "packing plan")
    let mut incumbentNs := #[]
    let mut challengerNs := #[]
    let mut wideEnds := 0
    let mut ends := 0
    for t in [1:5] do
      let pair := records.toList.filter fun r => r.1 == key && r.2.1 == t
      let [(_,_,_,x,_,_)] := pair.filter (fun r => r.2.2.1 != 25) | throw (IO.userError "control")
      let [(_,_,_,y,u,q)] := pair.filter (fun r => r.2.2.1 == 25) | throw (IO.userError "wide trial")
      incumbentNs := incumbentNs.push (if 2*s ≤ Production.singleBlockLimit then x else y)
      challengerNs := challengerNs.push (if 2*s ≤ Production.singleBlockLimit then y else x)
      wideEnds := wideEnds+u
      ends := ends+q
    let median := fun (xs : Array Nat) =>
      let z := xs.qsort (· < ·)
      (z[1]!+z[2]!)/2
    let old := median incumbentNs
    let (f,h) := choices p false (32*a)
    let room := fun (d : Design) => budget (95*old/100) 0 n p.rates d.work
    let joins := Production.joins false (Schedule.dims false true base.stage) n
    let transfer := fun (d : Design) => StripedProduct.transferable old joins (n*d.work.joins) p.rates.join
    let stripe := warpTime p false (32*a)
    IO.println s!"component v={v} active={a} zeroGapPlan={base.width}/{base.stage} hits25={wideEnds}/{ends} nsPerStep={old/n} altPermille={1000*median challengerNs/old} shiftRoom={room f} shortRoom={room h} stripedNs={stripe} nonJoinCeilPermille=({transfer f},{transfer h})"

def run (cost pub passes log pack : String) : IO Unit := do
  let profiles ← probes cost
  for p in profiles ++ profiles.map (fun q => {q with formula := .shared}) do
    IO.println s!"{p.label} formula={repr p.formula} prices={repr p.rates} carryFactor={p.carryPasses} renderReservePct={p.reserve}"
    sweep p
    for reserve in [Padding.extra 0,.extra 128,.twice] do
      IO.println s!"input widths = {repr reserve}"
      let a ← render pub p 5 20000 reserve
      let b ← render pub p 30 700000 reserve
      if reserve == .extra 0 then
        for (view,n) in [(14,1024),(25,1024),(28,1024),(32,8192),(33,8192),(34,8192)] do
          let _ ← render pub p view n reserve
      for (period,bits) in [(43,512),(256,4096),(1024,8192),(16045,512),(16045,8192)] do
        let result ← solve passes log p period bits reserve
        if period == 16045 then
          combined p a result
          combined p b result
    if p.label == "middle" then packing pack p

end Redesign

def main (args : List String) : IO Unit := do
  match args with
  | [] =>
    for f in [Redesign.Formula.independent,.shared] do
      Redesign.sweep ⟨⟨Redesign.lanes,1,1,1⟩,1,0,s!"counts/{repr f}",f⟩
  | [c,o,n,t,p] => Redesign.run c o n t p
  | _ => throw (IO.userError "expected [costDir orbitDir passDir verified.log packingDir]")
