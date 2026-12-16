import FractalSharkProofs.ReferenceOrbit.GPU.Research.ReducedProduct
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RootTrace
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CarryBill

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

structure Publication where
  paid : Nat
  low : Nat
  count : Nat
  storage : Nat
  active : Nat
  kind : String
  samples : Nat
  autoGpu : Nat

def published (dir : String) (view limit : Nat) : IO Publication := do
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
  let kind := if period == 0 then "prefix" else "published"
  let low := (times.extract 1 times.size).foldl min paid
  return ⟨paid,low,n,s,active,kind,times.size,auto⟩

def render (dir : String) (p : Profile) (view limit : Nat) (reserve : Padding) : IO Bill := do
  let ⟨paid,_,n,s,active,kind,samples,auto⟩ ← published dir view limit
  let some actual := incumbent false s active 0 | throw (IO.userError "plan failure")
  let widthBits := payloadWidth active reserve
  if widthBits < 64 then throw (IO.userError "insufficient guard space")
  let (f,h) := choices p false widthBits
  let b : Bill := ⟨paid,rounds (paid*p.reserve) 100,n,n*price p.rates f.work,n*price p.rates h.work,
    n*warpTime p false widthBits⟩
  showBill s!"{p.label} {kind} view={view} samples={samples} autoGpu={auto} active={active} inputBits={widthBits} shape0={actual.width}/{actual.stage} k={f.k}/{h.k}" b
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

namespace Guarded
open CutBudget (Rates Shape layout quote fitsTeam)

-- A row is an actual joint trace from StudyHigh. The initial all-zero
-- transition is charged at the ordinary rate even though it needs no
-- multiplication. The storage-width attempts replace the corresponding
-- active-width probes, so no exit is counted twice.
structure Trace where
  nr : Bool
  period : Nat
  goal : Nat
  index : Nat
  active : Nat
  storage : Nat
  gap : Nat
  tile : Nat
  reduced : Bool
  guard : Nat
  pad : Nat
  window : Nat
  head : Nat
  saved : Nat
  misses : Nat
  raw : Nat
  exits : Nat
  deriving Repr

def formula (reduced : Bool) : AlignedHigh.Formula :=
  if reduced then .reduced else .ordinary

def read (file audit : String) : IO (Array Trace) := do
  let widths ← IO.FS.lines audit
  if widths.back?.map (·.trimAscii.toString) != some "end align" then
    throw (IO.userError "missing width audit")
  let mut pads := #[]
  for row in widths do
    let "align"::rest := row.trimAscii.toString.splitOn " " | continue
    let some [p,g,i,a,bits] := rest.mapM String.toNat? | throw (IO.userError "alignment fields")
    if bits > 65536 then throw (IO.userError "excessive affine shift")
    pads := pads.push ((p,g,i,a),bits)
  let lines ← IO.FS.lines file
  let some last := lines.back? | throw (IO.userError "empty product trace")
  let headers := lines.filter (fun row => row.startsWith "window ")
  let (s,window) ← match last.trimAscii.toString.splitOn " ", headers.toList with
    | ["complete",s],[] => pure (s,0)
    | ["complete",s,n],[hdr] => do
      let some w := n.toNat? | throw (IO.userError "window")
      if w == 0 || w > 32 || hdr.trimAscii.toString != s!"window {w}" then
        throw (IO.userError "inconsistent window")
      pure (s,w)
    | _,_ => throw (IO.userError "missing or conflicting footer")
  let some tile := s.toNat? | throw (IO.userError "tile width")
  let mut out := #[]
  for line in lines do
    let "cut"::rest := line.trimAscii.toString.splitOn " " | continue
    if rest.head? == some "nr" then continue
    let some [n,p,g,i,a,b,gap,w,f,h,k,u,all,fix,m,r,z] := rest.mapM String.toNat?
      | throw (IO.userError "product trace fields")
    let cut := fun width => (CutBudget.plan a width h w (formula (f == 1))).skip*w
    if n > 1 || p < 2 || (n == 0) != (g == 0) || f > 1 || w != tile || w == 0 || w > 32 ||
        !([16,32,64].contains h) || Schedule.capacity a != some b || gap > 65536 ||
        k != cut a || u != cut b || all+fix ≥ p || m > all || all > m+z ||
        z != rounds p 1024 || m+z ≥ p || r > z then
      throw (IO.userError s!"invalid short-product row {line}")
    let [(_,pad)] := pads.toList.filter (fun e => e.1 == (p,g,i,a))
      | throw (IO.userError "missing or duplicate width")
    out := out.push ⟨n == 1,p,g,i,a,b,gap,w,f == 1,h,pad,window,all,fix,m,r,z⟩
  if pads.size*6 != out.size then throw (IO.userError "mismatched ledgers")
  return out

def probe (rows : Array Trace) (period goal i a storage : Nat) : IO Trace := do
  let [x] := rows.toList.filter (fun r => r.period == period && r.goal == goal && r.index == i)
    | throw (IO.userError "missing or duplicate pass")
  if (goal == 0) == x.nr || a != x.active || storage != x.storage then
    throw (IO.userError "wrong dispatch width")
  return x

def rates (p : Profile) (blocks : Nat) : Rates :=
  ⟨p.rates,blocks,512,p.carryPasses,if p.label == "stress" then 8 else if p.label == "middle" then 6 else 4⟩

def best (r : Rates) (s : Shape) : Nat × Nat :=
  [2,4,8,16].foldl (fun (ns,t) k =>
    let x := quote r s k
    if fitsTeam r k && x < ns then (x,k) else (ns,t)) (quote r s 1,1)

structure Price where
  direct : Nat
  fast : Nat
  raw : Nat
  team : Nat
  wholeTeam : Nat
  terms : Nat
  fullTerms : Nat
  scanFast : Nat
  scanDirect : Nat
  deriving Repr

-- The full direct challenger has the same column layout and sign
-- handling, with one fewer collective (no accept/repair decision).
def prices (r : Rates) (single nr red : Bool) (a b gap g w pad : Nat) : Price :=
  let shape := layout nr (formula red) a
  let short := shape a g w gap
  let whole := shape b (64*a) w gap
  let raw := shape b g w gap
  let (f,t) := best r short
  let (d,v) := best {r with joins := r.joins-1} whole
  -- Operand visits in quote are distinct from the output prefix.
  -- Use the full carry length even when the omitted diagonal is known.
  let scan := CarryBill.endpoint r nr single whole.words pad
  let once := CarryBill.bill r nr false whole.words pad
  ⟨d+once,f+scan,(best r raw).1+scan,t,v,short.terms,whole.terms,scan,once⟩

def widths (r : Rates) (single : Bool) : IO Unit := do
  let mut unsupported := 0
  let mut rows := 0
  let mut gain := 0
  let mut simple := 0
  let mut termCut := 0
  for s in Schedule.supported do
    let mut edge := 0
    for a in [s/2+1,3*s/4,s] do
      for lost in [0,64,32*a] do
        let n := Schedule.compensate a lost
        let some storage := Schedule.capacity n | unsupported := unsupported+1; continue
        for gap in [0,64,256] do
          for nr in [false,true] do
            let some _ := incumbent nr s a gap | throw (IO.userError "unsupported incumbent")
            for red in [false,true] do
              for g in [16,32,64] do
                for w in [1,8] do
                  let q := prices r single nr red n storage gap g w gap
                  if n*32 < a*32+lost || storage < n || q.terms == 0 || q.terms > q.fullTerms ||
                      n+rounds (gap+1) 32+1 > 2^20 || !fitsTeam r q.team || !fitsTeam r q.wholeTeam ||
                      q.direct == 0 || q.fast == 0 || q.raw == 0 then
                    throw (IO.userError "inconsistent wave quote")
                  rows := rows+1
                  if q.fast < q.direct then gain := gain+1
                  if q.fast ≥ q.direct && q.raw ≥ q.direct then simple := simple+1
                  if q.terms < q.fullTerms && q.fast ≥ q.direct then termCut := termCut+1
                  if q.fast < q.direct && lost == 0 then edge := edge+1
    IO.println s!"  storage={s} noPaddingHeadWins={edge}/216"
  IO.println s!"widths blocks={r.blocks} rows={rows} unsupportedShapes={unsupported} highWins={gain} directDominates={simple} workOnly={termCut}"

-- Each charged repair includes a full incumbent step and an extra
-- collective. A long carry, a smaller resident grid, and an expensive
-- replay can coexist in the stress case.
def passCost (r : Rates) (x : Trace) (paid setup replay : Nat) : CutBudget.Work × Price :=
  let q := prices r (x.window != 0) x.nr x.reduced x.active x.storage x.gap x.guard x.tile x.pad
  (⟨paid,setup,x.period-x.exits,x.exits,q.fast,q.raw,replay+r.p.join⟩,q)

structure Result where
  base : Nat
  high : Nat
  direct : Nat
  deriving Repr

def permille (t base : Nat) := rounds (1000*t) base

def display (key : String) (t : Result) : IO Unit := do
  let bestNs := min t.high t.direct
  IO.println s!"{key} baseNs={t.base} highNs={t.high} directNs={t.direct} rel={permille t.high t.base}/{permille t.direct t.base} fivePctRoom={95*t.base/100-bestNs}"

def fee (r : Rates) (charged period : Nat) :=
  rounds (charged * (if r.joins == 8 then 2 else 1)) period

def orbit (p : Profile) (r : Rates) (pub : Publication) (rows : Array Trace) : IO Result := do
  if pub.kind != "published" then throw (IO.userError "not a complete result")
  let x ← probe rows pub.count 0 0 pub.active pub.storage
  let paid := if p.label == "stress" then pub.low else pub.paid
  let setup := rounds (p.reserve*paid) 100
  let (bill,q) := passCost r x paid setup (fee r paid pub.count)
  let res := Result.mk paid (bill.time (x.misses+x.raw)) (setup+pub.count*q.direct)
  let allowed := CompletionCosts.ceiling (95*paid/100) setup pub.count
  display s!"orbit a={pub.active} gap={x.gap} terms={q.terms}/{q.fullTerms} team={q.team}/{q.wholeTeam} pad={x.pad} scanNs={q.scanFast}/{q.scanDirect} repairs={x.misses+x.raw} maxRepairs={CutBudget.ceiling bill} maxNsPerStep={allowed}" res
  return res

-- Use the publication replay's first accepted pass. Check the cost of
-- the skipped suffix against the independent time ledger before crediting
-- it. No convergence order or presumed iteration saving enters the model.
def accepted (file : String) (period goal : Nat) (passes : Array RootTrace.Pass) : IO Nat := do
  let tag := s!"predict {period} {goal} RootEvidence.Predictor.halley guard=64 envelope=(some 32) accepted=(some ("
  let [row] := (← IO.FS.lines file).toList.filter (·.startsWith tag)
    | throw (IO.userError "missing or duplicate publication")
  let some i := ((row.drop tag.length).toString.splitOn ",").head!.toNat?
    | throw (IO.userError "unverified publication")
  let skipped := (passes.extract i passes.size).foldl (fun sum x => sum+x.ns) 0
  if !(row.trimAscii.toString.endsWith s!"scans=1 extra=0 savedNs={skipped}") ||
      i == 0 || i ≥ passes.size then throw (IO.userError "unmatched publication fee")
  return i

structure Request where
  period : Nat
  goal : Nat
  ledger : Array RootTrace.Pass
  time : RootTrace.Budget
  keep : Nat

def solveQuote (p : Profile) (r : Rates) (task : Request) (rows : Array Trace) : IO Result := do
  let ⟨period,goal,passes,t,stop⟩ := task
  let stress := p.label == "stress"
  let paid := if stress then t.gpu.lo else t.gpu.mid
  let check := if stress then t.check.lo else t.check.mid
  let fraction := if stress then 75 else if p.label == "middle" then 85 else 100
  let mut high := 0
  let mut direct := 0
  let mut fixed := 0
  let mut failures := 0
  let mut replay := 0
  let mut launched := 0
  let mut skipped := 0
  let mut prefixLaunch := 0
  let mut earlyHigh := 0
  let mut earlyDirect := 0
  for step in passes, i in [:passes.size] do
    let some storage := Schedule.capacity ((step.bits+31)/32) | throw (IO.userError "capacity")
    let x ← probe rows period goal i step.active storage
    let (bill,q) := passCost r x step.launch 0 (fee r step.launch period)
    launched := launched+step.launch
    high := high + bill.time (x.misses+x.raw)
    direct := direct + period*q.direct
    fixed := fixed+bill.fixed
    failures := failures+x.misses+x.raw
    replay := max replay bill.replay
    if i < stop then
      prefixLaunch := prefixLaunch+step.launch
      earlyHigh := high
      earlyDirect := direct
    else skipped := skipped+step.ns
  let reclaimed := ColumnCost.credit paid check launched fraction
  let shared := paid-reclaimed
  let res := Result.mk paid (shared+high) (shared+direct)
  let limit := CompletionCosts.ceiling (95*paid/100) (shared+fixed) replay
  let price := CompletionCosts.ceiling (95*paid/100) shared (period*passes.size)
  display s!"root p={period} goal={goal} cpuMtNs={t.mt.mid} repairs={failures} safeMaxRepairs={limit} maxNsPerStep={price}" res
  -- Clamp the disjoint credits. For the early candidate, first remove
  -- the cost of skipped passes including their *own* launches. Reclaim
  -- launches only from the prefix that still runs on the new arithmetic.
  let suffix := ColumnCost.credit paid check skipped (if stress then 75 else 100)
  let pref := paid-check-suffix
  let old := ColumnCost.credit pref 0 prefixLaunch fraction
  if check > paid || suffix+check+pref != paid || old > pref then throw (IO.userError "overlap")
  let before := fun replacement =>
    ColumnCost.replaceSuffix paid pref suffix check old replacement 0
  let cap := fun x => CompletionCosts.ceiling (95*paid/100) x 1
  let e := before earlyHigh
  let z := before earlyDirect
  let native := pref
  let verifier := if stress then 2*t.check.hi else t.check.mid
  IO.println s!"  earlier keep={stop} verifierNs={verifier} unchanged/high/direct={native+verifier}/{e+verifier}/{z+verifier} maxVerifierNs={cap native}/{cap e}/{cap z} cpuMatchNs={CompletionCosts.ceiling t.mt.mid z 1}"
  return res

def pair (a b : Result) : IO Unit := do
  let base : CompletionCosts.Pair := ⟨a.base,b.base⟩
  let rel := fun x y => permille (CompletionCosts.numerator base ⟨x,y⟩)
    (CompletionCosts.denominator base)
  let both := fun x y => 100*x ≤ 95*a.base && 100*y ≤ 95*b.base
  IO.println s!"  equalWeightPermille high/direct={rel a.high b.high}/{rel a.direct b.direct} both5pct={both a.high b.high}/{both a.direct b.direct}"

/-- A best-case screen for published and prefix controls without repair
    traces. A surviving row needs a real replay before it can qualify. -/
def control (p : Profile) (r : Rates) (single : Bool) (view : Nat) (v : Publication) : IO Unit := do
  let a := v.active
  let paid := if p.label == "stress" then v.low else v.paid
  let room := (95*paid/100-rounds (p.reserve*paid) 100)/v.count
  let all := [false,true].flatMap fun red =>
    [1,8].map (fun w => prices r single false red a v.storage 0 16 w 0)
  let high := (all.map (·.fast)).min?.getD 0
  let direct := (all.map (·.direct)).min?.getD 0
  IO.println s!"control {v.kind} view={view} active={a} budgetNs={room} noGapNoRepairsNs={high}/{direct} possible={decide (min high direct ≤ room)}"

def run (cost pub passes log publishedLog trace audit : String) : IO Unit := do
  let profiles ← probes cost
  let data ← read trace audit
  let view ← published pub 5 20000
  let mut tasks := #[]
  for (period,goal) in [(43,512),(256,4096),(1024,8192),(16045,512),(16045,8192)] do
    let file := s!"{passes}/gpu-{period}-{goal}"
    let (_,_,w) ← RootTrace.readRequest (file++".root") period goal
    let rows ← RootTrace.readPasses (file++".passes") period goal w
    let stop ← accepted publishedLog period goal rows
    tasks := tasks.push (Request.mk period goal rows (← RootTrace.timings log period goal) stop)
  let count := tasks.foldl (fun n t => n+t.ledger.size) 1
  if data.size != 6*count then throw (IO.userError "incomplete guard matrix")
  let some first := data[0]? | throw (IO.userError "empty sweep")
  let single := first.window != 0
  if single then IO.println s!"oneCarry maxDiscardedBits={first.window}"
  for p in profiles do
    for blocks in [170,85] do
      -- The second case charges half the active subteams at the same
      -- per-round price, a residency sensitivity at constant block size.
      let r := rates p blocks
      IO.println s!"profile={p.label} blocks={blocks} joins={r.joins} visits={r.visits}"
      if blocks == 170 || p.label == "stress" then widths r single
      for (v,n) in [(30,700000),(14,1024),(25,1024),(28,1024),(32,8192),(33,8192),(34,8192)] do
        control p r single v (← published pub v n)
      for red in [false,true] do
        for g in [16,32,64] do
          let rows := data.filter (fun x => x.reduced == red && x.guard == g)
          IO.println s!"panel={p.label}/{blocks}/{first.tile}/{red}/{g} savedByAxis={rows.foldl (fun n x => n+x.saved) 0}"
          let a ← orbit p r view rows
          for t in tasks do
            let b ← solveQuote p r t rows
            pair a b
end Guarded

end Redesign

def main (args : List String) : IO Unit := do
  match args with
  | [] =>
    for f in [Redesign.Formula.independent,.shared] do
      Redesign.sweep ⟨⟨Redesign.lanes,1,1,1⟩,1,0,s!"counts/{repr f}",f⟩
  | [c,o,n,t,p] => Redesign.run c o n t p
  | ["--guarded",c,o,n,t,f,s,a] => Redesign.Guarded.run c o n t f s a
  | _ => throw (IO.userError "expected [costDir orbitDir passDir verified.log packingDir] or --guarded costDir orbitDir passDir verified.log publication.log sweep.log audit.log")
