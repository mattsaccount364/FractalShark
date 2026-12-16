import FractalSharkProofs.ReferenceOrbit.GPU.Research.Correction
import FractalSharkProofs.ReferenceOrbit.GPU.Research.PackedState
import FractalSharkProofs.ReferenceOrbit.GPU.Research.FrontierCosts
import FractalSharkProofs.ReferenceOrbit.GPU.Research.MixedTransform

/-! lake env lean --run StudyFrontier.lean [--all]
No device access. Prices are inclusive ceilings for a 5% saving. Archived
controls are used only in their original roles and units. Unmeasured
arithmetic, storage and communication are charged to the remaining slack.
-/

open FractalSharkProofs.ReferenceOrbit.GPU
open Research Research.OperandPlan Research.Schedule Research.FrontierCosts

namespace FrontierStudy

-- Small exact odd transforms. Signed convolution is computed independently
-- over the integers, including the padded suffix. Compare n times the
-- coefficient to avoid selecting any implementation of modular inversion.
def oddCheck (m root : Nat) : IO Unit := do
  let p := Montgomery.prime
  let n := 2*m
  let w := p-root
  let wt := fun i j : Nat => (w^(i*j%n))%p
  let xs := (List.range m).map fun i => (3*i:Int)-11
  let ys := (List.range (m+1)).map fun i => (7:Int)-2*i
  let eval := fun (k : Nat) (a : List Int) =>
    ((a.zipIdx.map fun (v,i) => v * wt k i).sum % (p:Int)).toNat
  let spec := (Array.range n).map fun k => eval k xs * eval k ys % p
  let prod := FusedCarry.convolution xs ys
  for i in [:n] do
    let got := ((List.range n).map fun k => spec[k]! * wt k (n-i)).sum % p
    if (got:Int) != ((n:Int) * prod[i]?.getD 0) % p then
      throw (IO.userError s!"mixed inverse {n} at {i}")
  let addresses := ((List.range 2).flatMap fun a =>
    (List.range m).map fun b => (a*m+b*2)%n).eraseDups
  if addresses.length != n then throw (IO.userError "mixed permutation")

def controls : IO Unit := do
  let u := MixedTransform.r3.val
  let v := MixedTransform.r5.val
  for (m,w) in [(3,u),(5,v),(15,u*v%Montgomery.prime)] do oddCheck m w
  let prior : PackedState.Slot := ⟨true,some (9,1)⟩
  for n in [1,2,32,129] do
    for b in [:n] do
      let emit := PackedState.Action.publish 1 b 1 55
      let run := fun (xs : List PackedState.Action) => xs.foldl (PackedState.transition n) prior
      if (run [emit,.reset]).payload.isSome || (run [.cancel,emit]).payload.isSome ||
         (run [.reset,.publish 0 n 0 0]).payload.isSome || (run [.reset,emit]).payload.isNone then
        throw (IO.userError "stale publication")
  for n in [1,2,31,32,33,63,64,65,257] do
    let rows := (List.range n).map fun i => RowAudit.Entry.mk (1+i%7) i
    let start := fun i => if i < n then some (RowAudit.span (rows.take i)) else none
    for w in [1,2,3,8,32,64] do
      let groups := (List.range (rounds n w)).map fun j => (rows.drop (j*w)).take w
      let emitted := RowAudit.emit 0 groups
      let ok := RowAudit.valid start (RowAudit.span rows) 0
      unless ok emitted && !(ok (⟨1,n⟩::emitted)) && !(ok (emitted.drop 1)) do
        throw (IO.userError "child span or sentinel")
  IO.println "odd transforms=6,10,30 signed exact; generation, cancellation and parent controls passed"

-- Guaranteed bounds for the missing product do not require computing
-- that product. Cases vary discarded widths, low signs and cancellation.
def high : IO Unit := do
  for drop in [4,8,12,16,24] do
    let b : Int := 2^drop
    let mut hits := 0
    let mut tried := 0
    for i in [1:257] do
      let x : Int := (2^32+i*3329)/b
      let y : Int := (2^32+i*5477)/b
      let u : Int := ((i*353 : Int)%b) * (if i%2 == 0 then 1 else -1)
      let v : Int := ((i*887 : Int)%b) * (if i%3 == 0 then 1 else -1)
      for a in [(-2:Int),1,2] do
        let h := a*Correction.short b x y u v
        for c in [0,-h,1-h,2^64-h] do
          let z := a*((b*x+u)*(b*y+v))+c
          let exact := Production.normalize 32 z
          let probe := Qualification.attempt 32 ((h+c).natAbs.log2+1-32) (h+c)
            (|a| * (b-1)^2)
          if probe.getD exact != exact then throw (IO.userError "high repair")
          hits := hits+probe.isSome.toNat
          tried := tried+1
    IO.println s!"dropBits={drop} hits={hits}/{tried} trialCapBP={DecisionCosts.cap (10000*tried) (10000*(tried-hits)) tried}"

def frame (s n d gap dg : Nat) : Frame :=
  { storage := s, limbs := n, derivative := d, x := some 0, y := some (-(gap:Int))
    dx := if d == 0 then none else some 0, dy := if d == 0 then none else some (-(dg:Int))
    cx := some (-(32*(n:Int))), cy := some (-(32*(n:Int)))
    one := if d == 0 then none else some (1-32*(n:Int)) }

-- Charge an odd transform explicitly. The minimum number of coefficients
-- and the centered lift test are checked separately. Existing binary
-- resource checks still apply. A mixed root cache is an extra requirement.
def sweep (verbose : Bool) : IO Unit := do
  for nr in [false,true] do
    let t := transforms nr
    let mut total := 0
    let mut shortcuts := 0
    let mut odd := 0
    for s in supported do
      let w := (Production.candidate (if nr then 2*s else s)).getD 16 + 1
      let mut cases := 0
      let mut reduced := 0
      let mut mixed := 0
      let mut overflow := 0
      for n in ([s/2+1,5*s/8,5*s/8+1,11*s/16,11*s/16+1,3*s/4,s-1,s] ++
          [10000,10241,11263,11264,11265,11892]).eraseDups do
        if n ≤ s/2 || n > s then continue
        for gap in [0,1,75,128,26578] do
          let some (p,work0) := Architectures.base nr s n gap | throw (IO.userError "base")
          for dg in (if nr then [gap,gap+32,2*gap+1] else [0]) do
            let a := frame s n (if nr then n else 0) gap dg
            let balanced := !nr && Production.balancedBucket s && p.width == 25
            let .ok stage _ := trial a p.width balanced | throw (IO.userError "control")
            let control := Schedule.work nr stage
            cases := cases+1
            let mut best := control
            let mut short := control
            for (width,sign) in [(w,true),(w-1,false),(p.width,balanced)] do
              let .ok k _ := trial a width sign | continue
              -- The optional binary trials share the production two-way
              -- layout. A one-row reduction must not count as a saving.
              -- Mixed-radix alternatives below have their own schedule.
              if !nr && 2^k ≤ Production.singleBlockLimit then continue
              best := min best (Schedule.work nr k)
            -- Compare odd lengths against the best admitted binary trial.
            for (width,sign) in [(w,true),(w-1,false),(p.width,balanced)] do
              let .ok k _ := trial a width sign | continue
              let need := max (2*s) (counts a width sign).need
              for m in [3,5,15] do
                let j := Nat.clog 2 (rounds need m)
                let ntt := m*2^j
                if j > 25 || ntt ≥ 2^k || ntt > 2^25 then continue
                if ntt < need then throw (IO.userError "support")
                let bin := binary m j t
                let terms := oddTerms m j t
                -- Arithmetic-only stress scenario. A direct odd DFT
                -- term costs half a binary butterfly. Price all other
                -- ratios via the printed ceiling in basis points.
                let proxy := bin+rounds terms 2
                short := min short proxy
                if verbose then
                  IO.println s!"nr={nr} n={n} gap={gap}/{dg} B{width} signed={sign} m={m} N={ntt} binary={best} oddTerms={terms} oddTermCapBP={DecisionCosts.cap (10000*best) (10000*bin) terms} reorderWords={2*t*ntt} scratchBytes={8*t*ntt}"
            if best < control then reduced := reduced+1
            if 100*short ≤ 95*best then mixed := mixed+1
            if trial a w true == .range then overflow := overflow+1
            if dg == gap && work0.butterflies != control then throw (IO.userError "stage mismatch")
      total := total+cases
      shortcuts := shortcuts+reduced
      odd := odd+mixed
      IO.println s!"nr={nr} storage={s} B{w} cases={cases} rejectedRange={overflow} shorter={reduced} mixedProxy5={mixed}"
    IO.println s!"nr={nr} frames={total} shorter={shortcuts} mixedProxy5={odd}"

-- Enforce the goal on every run. Also check maximality at the next
-- integer price, including the exact-zero and infeasible cases.
def robust (rs : List Run) : IO (Option Nat) := do
  if rs.isEmpty || rs.any (·.calls == 0) then throw (IO.userError "empty pricing")
  let limit := (rs.mapM fun r => DecisionCosts.cap r.total r.known r.calls).bind List.min?
  let ok := fun p => rs.all fun r => 100*(r.known+r.calls*p) ≤ 95*r.total
  match limit with
  | none => if ok 0 then throw (IO.userError "missing cap")
  | some k => if !ok k || ok (k+1) then throw (IO.userError "price boundary")
  return limit

-- Sensitivity to the part of total elapsed time that really scales with
-- butterfly count. Fixed work includes unchanged barriers, carry, host
-- overhead and publication. Charge the guard to *every* nonlinear frame.
-- The third cap is headroom for balancing relative to unsigned packing,
-- assuming equal common overhead and no additional unsigned fees.
def window (us frames unsignedHits signedHits stage : Nat) : IO Unit := do
  unless 0 < stage && 0 < frames && unsignedHits ≤ signedHits && signedHits ≤ frames do
    throw (IO.userError "invalid profile histogram")
  let base := Schedule.work false stage
  let saved := base-Schedule.work false (stage-1)
  let total := us*1000
  for share in [10,20,25,40,50,75] do
    let elapsed := fun hits => total-total*share*hits*saved/(100*frames*base)
    let b := elapsed unsignedHits
    let s := elapsed signedHits
    let joint := if 10*s > 9*total then none else some ((9*total-10*s)/(10*frames))
    IO.println s!"butterflyPct={share} unsignedCapNs={DecisionCosts.cap total b frames} signedCapNs={DecisionCosts.cap total s frames} vsUnsignedCapNs={DecisionCosts.cap b s frames} signedJointCapNs={joint}"

-- Historical 1,000-step controls in ns, converted to fs. Bound the price
-- per special operation after synchronization and a reserve for *all*
-- other work, including unchanged output, representation, skew and repair.
-- Unmeasured work stays unpriced. A nonempty cap does not qualify a design.
def radical : IO Unit := do
  for (nr,n,ns) in [(false,10000,91592000),(true,10000,127924128),
      (true,10241,128646784),(true,16384,191969472)] do
    let some (shape,w) := Architectures.base nr 16384 n 75 | throw (IO.userError "profile")
    let total := ns*1000000
    for kind in Architectures.methods do
      let mut prices := #[]
      for reserve in [0,25,50,75] do
        let mut rs := []
        for extra in [0,2,n] do
          let some storage := capacity (n+extra) | throw (IO.userError "capacity")
          let some (q,v) := Architectures.base nr storage (n+extra) 75 | throw (IO.userError "expanded")
          let x := Architectures.alternative nr (n+extra) 75 q v kind
          for sync in [Cooperative.syncLow,Cooperative.syncHigh] do
            let known := (1000*x.sync+x.entry)*sync+total*reserve/100
            rs := Run.mk total known (1000*x.units)::rs
          let price ← robust rs
          prices := prices.push price
          rs := []
      IO.println s!"nr={nr} limbs={n} base={shape.stage}/{w.sync} method={repr kind} unitCapFs[reserve=0,25,50,75][extra=0,2,double]={prices}"

-- Only this function uses View 5 completion times. The ST comparison
-- charges one common final scan to the CPU path and gives it a separate
-- allowance for integration. 640 ms is a sensitivity point, not a timing
-- of an eliminated pass. Vary it and charge a whole job on failure.
def refine : IO Unit := do
  for (bits,rows) in [(8192,[(5637,661104,3819),(5626,668100,3743),(5621,656029,3834)]),
                      (512,[(2027,26650,36),(2026,26314,36),(2029,26128,36)])] do
    let cpu ← robust (rows.map fun (t,c,s) => ⟨1000*t,1000*(s+1)+c,1⟩)
    IO.println s!"period=16045 bits={bits} STplusCheck additionalCapUs={cpu}"
    if bits != 8192 then continue
    for pass in [480000,640000,800000] do
      for failures in [0,1,5,10] do
        let cap := fun removed calls repeatCheck =>
          robust (rows.map fun (t,c,_) =>
            ⟨100000*t,100*(1000*t-pass*removed+repeatCheck*c)+failures*1000*t,100*calls⟩)
        let localPrice ← cap 5 5 0
        let shared ← cap 1 1 0
        let extra ← cap 1 1 1
        -- One fewer complete traversal, with extra work on five remaining
        -- traversals (Halley, higher jets or a pipelined derivative).
        let jet ← cap 1 5 0
        IO.println s!"passUs={pass} replayPct={failures} perLocalUs={localPrice} earlyReusingFinalUs={shared} extraScanUs={extra} jetPerPassUs={jet}"

-- Construction may be bypassed only for an exact table identity.
-- Charge cold generation and revalidation even on hits. Whole-frame
-- examples include an archived pixel median, with other scene costs
-- left as an explicit sensitivity parameter in ns.
def tables : IO Unit := do
  for (view,warp,saved,pixel,rows) in [
      (5,3129445,(-69155:Int),11735584,[(1191500,1620900),(1208500,1781000),(1054600,1741600)]),
      (11,114874,355,721280,[(5912800,3657000),(6047200,2941700),(6322900,3069900)]),
      (14,32736,462,2064416,[(10506900,2531600),(11149500,1907900),(9861800,2333900)])] do
    for frames in [2,4,16] do
      for misses in [1,frames/2].eraseDups do
        for shared in [0,pixel,10*pixel] do
          let cache := fun upload => robust (rows.map fun (build,copy) =>
            ⟨frames*(build+copy+pixel+shared),
             misses*build+(if upload then misses else frames)*copy+frames*(pixel+shared),frames⟩)
          let host ← cache false
          let both ← cache true
          let construction ← robust (rows.map fun (build,copy) =>
            ⟨build+copy+pixel+shared,rounds build 2+copy+pixel+shared,1⟩)
          IO.println s!"view={view} warpSavings={saved}/{warp} frames={frames} misses={misses} sharedNs={shared} hostReuseCapNs={host} residentReuseCapNs={both} halfBuildCapNs={construction}"

-- Read only finished CUDA tests. The runner compares the operand words
-- and samples after emitting a timing row, so a complete-looking file
-- alone is not sufficient evidence. Warmups never enter the medians.
structure Sample where
  view : Nat
  storage : Nat
  active : Nat
  limit : Nat
  trial : Nat
  bits : Nat
  ns : Nat
  execution : Nat
  count : Nat
  status : Nat
  wide : Nat
  probes : Nat
  deriving Inhabited

def Sample.key (s : Sample) := (s.view,s.storage,s.active,s.limit,s.count,s.status)

-- Historical panels warmed B22/B24/B25 and rotated three triples.
-- Newer panels warm production first, then alternate four pairs.
-- For single-row trials the previous B25 plan is the control for B16.
structure Panel where
  columns : Nat
  size : Nat
  data : Array Sample
  deriving Inhabited

def rotation (old : Bool) (i : Nat) : Nat :=
  if old then #[22,24,25][(i%3+(i/3-1))%3]!
  else if (i+i/2)%2 == 0 then 25 else 22

#guard (List.range 10).map (rotation false) == [25,22,22,25,25,22,22,25,25,22]
#guard (List.range 12).map (rotation true) == [22,24,25,22,24,25,24,25,22,25,22,24]

def policyAt (old guarded : Bool) (i : Nat) :=
  let bits := rotation old i
  if guarded then (if bits == 25 then 16 else 25) else bits

#guard (List.range 10).map (policyAt false true) == [16,25,25,16,16,25,25,16,16,25]

def readPacking (dir : String) (full : Bool) : IO Panel := do
  let name := if full then "PackingComplete" else "PackingPanel"
  let log ← IO.FS.readFile s!"{dir}/runner.log"
  unless log.contains s!"PASS: CudaReference_{name}" && log.contains "RESULT: PASSED" do
    throw (IO.userError s!"missing successful {name} in {dir}")
  let file := if full then "packing-full.txt" else "packing-edges.txt"
  let lines ← IO.FS.lines s!"{dir}/{file}"
  let header := "view storage active limit trial bits setupNs executionNs " ++
    "completed status wideEnds probes"
  unless lines.size > 1 && lines[0]!.trimAscii.toString == header do
    throw (IO.userError "unknown packing schema")
  let old := (lines[1]!.trimAscii.toString.splitOn " ")[5]? == some "22"
  let columns := if old then 3 else 2
  let size := if old then 12 else 10
  unless (lines.size-1)%size == 0 do throw (IO.userError "incomplete rotation")
  let mut data : Array Sample := #[]
  for line in lines.extract 1 lines.size do
    let some [v,s,n,l,t,b,h,x,c,k,w,m] := (line.trimAscii.toString.splitOn " ").mapM String.toNat?
      | throw (IO.userError s!"invalid sample {line}")
    let row : Sample := ⟨v,s,n,l,t,b,h+x,x,c,k,w,m⟩
    let i := data.size%size
    let j := i/columns
    let first := if i == 0 then row else data[data.size-i]!
    let control := if i == 0 || i == columns then row
                   else data[data.size-i+(if i < columns then 0 else columns)]!
    let guarded := !old && first.bits == 16
    let expected := policyAt old guarded i
    if guarded && (2*s > Production.singleBlockLimit || (b == 16 && w != 0)) then
      throw (IO.userError "invalid guarded width or wide plan on fallback")
    let endPeriod := full && j != 0
    -- Only continuing chunks contribute a plan sample. A terminal
    -- chunk ending at an exact multiple of 1024 is still excluded.
    let probes := if endPeriod then (c-1)/1024 else (c+1023)/1024
    unless (v,s,n) == (first.view,first.storage,first.active) && row.key == control.key &&
        s/2 < n && n ≤ s && supported.contains s && t == j && b == expected &&
        x > 0 && h > 0 && c > 0 && c ≤ l && w ≤ m && m == probes &&
        (if endPeriod then k == 2 else k == 1 && c == l) do
      throw (IO.userError s!"invalid launch, rotation or completion {line}")
    data := data.push row
  return ⟨columns,size,data⟩

-- Keep twice the median in integer nanoseconds. Equal factors cancel in
-- ratios, including the average of the middle two times for even sizes.
def medianTwice (times : List Nat) : Nat :=
  let sorted := times.mergeSort
  sorted[(times.length-1)/2]! + sorted[times.length/2]!

#guard medianTwice [5,7,1,2] == 7 && medianTwice [5,7,1] == 10

def packing (kind : String) (dirs : List String) : IO Unit := do
  unless ["full","edges"].contains kind && !dirs.isEmpty && dirs == dirs.eraseDups do
    throw (IO.userError "expected full|edges and distinct run directories")
  let panels ← dirs.mapM fun dir => readPacking dir (kind == "full")
  let first := panels.head!
  unless panels.all (fun p => p.columns == first.columns && p.data.size == first.data.size) do
    throw (IO.userError "incompatible policy sets or panel lengths")
  for group in [:first.data.size/first.size] do
    let base := first.size*group
    let control := first.data[base+first.columns]!
    for bits in (if first.columns == 3 then [24,25] else [first.data[base]!.bits]) do
      let mut runs : List Run := []
      let mut execution : List Run := []
      let mut refWide := 0
      let mut wide := 0
      let mut probes := 0
      for panel in panels do
        let k := panel.columns
        for t in [:panel.size/k-1] do
          let start := base+k+k*t
          -- Undo the left rotation, including the alternating pair.
          let slot := fun (policy : Nat) => panel.data[start+(policy+k-t%k)%k]!
          let ref := slot 0
          let test := slot (if bits == 24 then 1 else k-1)
          unless ref.key == control.key && ref.bits == (if bits == 16 then 25 else 22) && test.bits == bits do
            throw (IO.userError "unmatched packing trials")
          runs := ⟨ref.ns,test.ns,1⟩ :: runs
          execution := ⟨ref.execution,test.execution,1⟩ :: execution
          refWide := refWide+ref.wide
          wide := wide+test.wide
          probes := probes+test.probes
      let cap ← robust runs
      let r := medianTwice (runs.map (·.total))
      let a := medianTwice (runs.map (·.known))
      let er := medianTwice (execution.map (·.total))
      let ea := medianTwice (execution.map (·.known))
      let wins := (runs.filter fun run => run.known < run.total).length
      let need := requiredNewtonBP r a
      let worst := (runs.map fun x => requiredNewtonBP x.total x.known).max!
      IO.println <| s!"view={control.view} n={control.active} steps={control.count} B{bits} " ++
        s!"control=B{control.bits} pairs={runs.length} wins={wins} refWide={refWide} wideEnds={wide}/{probes} " ++
        s!"controlNs={r/2} candidateNs={a/2} execControlNs={er/2} execCandidateNs={ea/2} " ++
        s!"renderCapNs={cap} newtonBP={need} worstBP={worst}"

end FrontierStudy

def main (args : List String) : IO Unit := do
  if let "--packing" :: kind :: dirs := args then
    FrontierStudy.packing kind dirs
    return
  if args != [] && args != ["--all"] then throw (IO.userError
    "expected [--all] or --packing full|edges DIR ...")
  FrontierStudy.controls
  FrontierStudy.high
  FrontierStudy.sweep (!args.isEmpty)
  -- View 30 automatic GPU, 380544 bits. StudyWindows -- archive 30
  -- observed one linear frame and the following HDR exponent histogram.
  FrontierStudy.window 23444767 669771 497071 669771 16
  FrontierStudy.radical
  FrontierStudy.refine
  FrontierStudy.tables
