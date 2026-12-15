import FractalSharkProofs.ReferenceOrbit.GPU.Research.Qualification
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Cooperative

/-! No clock or CUDA calls. Costs are replacement ceilings, not forecasts.
Use microseconds for complete jobs and fs only for the matched grid probes. -/
open FractalSharkProofs.ReferenceOrbit.GPU
open Research Schedule Qualification

namespace QualificationStudy

def packedPlan (s n gap : ℕ) (nr signed : Bool) : Option Production.Shape := do
  let e := -(32*(n:Int))
  let a : OperandPlan.Frame := {
    storage := s, limbs := n, derivative := if nr then n else 0
    x := some e, y := some (e+gap), cx := some e, cy := some e
    dx := if nr then some e else none, dy := if nr then some (e+gap) else none
    one := if nr then some (e+1) else none }
  let width := if signed then 25 else 24
  let .ok stage k := OperandPlan.trial a width signed | none
  return ⟨width,stage,k⟩

def sweep : IO Unit := do
  -- The band is monotone in active width for these fixed exponent gaps.
  -- Exercise the last passing length and first rejected length in each
  -- storage bucket, as well as the floor, midpoint and the full bucket.
  for nr in [false,true] do
    for s in supported do
      let mut tested := 0
      let mut unsigned := 0
      let mut signed := 0
      let mut unique := 0
      let mut local48 := 0
      let mut local64 := 0
      let mut local96 := 0
      for gap in [0,1,24,25,128,26578] do
        let mut probes := [s/2+1,5*s/8,3*s/4,s]
        for w in [16,20,21,22,24,25] do
          let edge := (s-rounds gap w-(if w == 25 then 1 else 0))*w/32
          probes := edge::(edge+1)::probes
        for n in probes.eraseDups do
          if n ≤ s/2 || n > s then continue
          let some (shape,_) := Architectures.base nr s n gap | throw (IO.userError "baseline")
          let win := fun (b : Bool) => s > 512 &&
            (packedPlan s n gap nr b).any (fun p => p.stage < shape.stage)
          let a := win false
          let b := win true
          tested := tested+1
          unsigned := unsigned+a.toNat
          signed := signed+b.toNat
          unique := unique+(b && !a).toNat
          if nr then
            -- 4 KiB extra covers a modeled descriptor/control allowance.
            -- Vary the block budget. No device capacity is assumed.
            let fits := eligible (2^shape.stage) shape.words n (Production.tokens shape.words 512) 4096
            local48 := local48+(fits (48*1024)).toNat
            local64 := local64+(fits (64*1024)).toNat
            local96 := local96+(fits (96*1024)).toNat
      IO.println s!"nr={nr} storage={s} cases={tested} shorter[B24,B25,B25-only]={unsigned},{signed},{unique} local[48,64,96KiB]={local48},{local64},{local96}"

def ceilings : IO Unit := do
  -- The matched inner-pass observations are proxies. The verified solve
  -- includes all other passes, transfers and final acceptance. No separate
  -- charge for NCU stalls is added to these elapsed times.
  for total in [5621000,5626000,5637000] do
    let localCap := DecisionCosts.cap total (total-5*640000) 5
    let earlyCap := DecisionCosts.cap total (total-640000) 1
    IO.println s!"Newton totalUs={total} maxLocalPassUs={localCap} maxExtraEarlyCheckUs={earlyCap}"
    for failed in [0,1,5,10] do
      let room := DecisionCosts.cap (100*total) (100*(total-640000)+failed*total) 100
      IO.println s!"  failuresPer100={failed} fullRetry=true maxIncrementalUs={room}"
  -- Old grid probe quartiles only apply at the probe's residency. A
  -- gain of zero here leaves throughputs and register pressure decisive.
  for nr in [false,true] do
    for n in [10000,11264,11892,12288,12799,12800] do
      let some s := capacity n | throw (IO.userError "capacity")
      let some (shape,work) := Architectures.base nr s n 0 | throw (IO.userError "shape")
      for signed in [false,true] do
        let some proposal := packedPlan s n 0 nr signed | continue
        if shape.stage ≤ proposal.stage then continue
        let y := Architectures.ntt nr proposal
        let delta := (work.sync:Int)-y.sync
        let saved := [Cooperative.syncLow,Cooperative.syncHigh].map fun p => delta*p
        IO.println s!"nr={nr} n={n} B{proposal.width} stages={shape.stage}->{proposal.stage} savedButterflies={work.butterflies-y.butterflies} deltaGridSync={delta} syncOnlyFs={saved}"
  -- Archived construction components in ns. Excludes upload and scalar
  -- traversal. Folding the stage-zero merge into the total twice is invalid.
  for (build,compose) in [(5912800,2434000),(6047200,2267900),(6322900,2022800)] do
    for workers in [2,4,8] do
      let serial := build-compose
      let known := serial+rounds compose workers
      let cap := DecisionCosts.cap build known 1
      IO.println s!"LA buildNs={build} workers={workers} maxDetectCopySkewNs={cap}"
    for hits in [1,5,9] do
      let cap := DecisionCosts.cap (10*build) ((10-hits)*build) 10
      IO.println s!"LA prefixReuse fullBuildEquivalents={hits}/10 maxValidationCopyNs={cap}"
  -- A uniform baseline of 10000 cost units per complete product, with
  -- exact repair charged at its full price. Vary the unaffected fraction.
  for fixed in [0,5000,20000] do
    for repairs in [0,1,5,20,50] do
      let cap := DecisionCosts.cap (100*(fixed+10000)) (100*fixed+repairs*10000) 100
      IO.println s!"highProduct fixed={fixed} repairsPer100={repairs} maxHeadAndGuard={cap}"

def controls : IO Unit := do
  -- Reject a guessed leading bin and an uncertain incoming carry.
  if (attempt 3 3 31 2).isSome || (attempt 3 3 40 1).isSome then
    throw (IO.userError "ambiguous sign or carry")
  for x in [:32768] do
    for sign in [(-1:Int),1] do
      let v := sign*x
      let head := sign*((x/16)*16)
      for shift in [0,2,5,7,9] do
        if let some candidate := attempt 6 shift head 15 then
          if candidate != Production.normalize 6 v then throw (IO.userError "unsafe high product")
  for w in [24,25] do
    for n in [1,2,7,32] do
      for x in [0,1,2^(w-1),2^w-1,2^(w*n)-1] do
        let ds := digits (w == 25) w n x
        if Products.decode (2^w) ds != x || ds.any (·.natAbs > digitLimit (w == 25) w) then
          throw (IO.userError "bad packed digit")
  if DecisionCosts.cap 5626000 (5626000-3200000) 5 != some 583740 then
    throw (IO.userError "ceiling")

end QualificationStudy

def main : IO Unit := do
  QualificationStudy.controls
  QualificationStudy.sweep
  QualificationStudy.ceilings
