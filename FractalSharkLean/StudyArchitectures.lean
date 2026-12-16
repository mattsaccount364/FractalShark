import FractalSharkProofs.ReferenceOrbit.GPU.Research.Pipeline

/-! lake env lean --run StudyArchitectures.lean [--all]
Counts are per nonzero update. Only the proxy columns extrapolate prices
from the older 65x256 probe. No predicted runtime is attached to a missing
rate. --all includes the complete per-method tables. -/
open FractalSharkProofs.ReferenceOrbit.GPU
open Research Research.Schedule Research.Architectures

namespace Experiments

def bank : ResidueTree.Bank := .node (.node (.leaf 5) (.leaf 7) 3)
  (.node (.leaf 11) (.leaf 13) 6) 94

def stress : IO Unit := do
  unless ResidueTree.valid bank do throw (IO.userError "CRT inverses")
  for i in [:5005] do
    let x := (i:Int)-2502
    let v := ResidueTree.reconstruct (fun p => x%p) bank
    let y := ResidueTree.signed (ResidueTree.capacity bank) v
    if y != x || ((x-y.tmod 16)*2)%31 != x.tdiv 16%31 then throw (IO.userError "signed CRT")
  -- Odd signed halves, carry into the next binade, zeros and cancellation.
  for x in [-33,-32,-31,-17,-16,-15,-1,0,1,15,16,17,31,32,33] do
    for y in [-3,-1,0,1,4] do
      let a : List Int := [x,-y,0,255]
      let b := [y,x,255]
      let c := FusedCarry.convolution a b
      if (List.range c.length).map (Recovery.dot a b) != c then throw (IO.userError "byte gathering")
      for k in [:3] do
        let l := ParallelCarry.word c k
        let h := ParallelCarry.word c (k+3)
        if ((l+h)-(l-h))/2 != h || ((l+h)+(l-h))/2 != l then throw (IO.userError "complement")
      if Recovery.progressive 16 x [(x-2,x+2),(x-1,x+1),(x,x)] != x.tdiv 16 then
        throw (IO.userError "repair")
  let a : Production.Space := {storage := 16384,limbs := 11000,gap := 0}
  unless Production.route a true true == .zero && Production.route a true false == .linear &&
      (Production.current {a with valid := fun s => s == 16}).map (·.width) == some 16 &&
      (Production.current {a with valid := fun _ => false}).isNone &&
      (Production.current {a with linearEnd := 687026259}).isNone &&
      Production.tokens (2^24+4) 32 ≤ 2^30 do throw (IO.userError "resource rejection")
  IO.println "CRT complete range=5005; signed tensor, repair, resource and publication controls passed"

-- One count per limb width. At the boundary run the actual planner with
-- the exact residual shift, minimum-size pruning and fallback.
def sweep : IO Unit := do
  let mut total := 0
  let mut deriv := Array.replicate 6 0
  let mut counts := Array.replicate 6 0
  let mut losses := Array.replicate 6 0
  let mut promotedWins := Array.replicate 6 0
  let mut restored := Array.replicate 6 0
  for s in supported do
    let promoted := Production.balancedBucket s
    let guarded := 2*s ≤ Production.singleBlockLimit
    let w := if guarded then 16 else if promoted then 25 else Research.Packing.width (2*s)
    let some next := Production.candidate s | throw (IO.userError "no safe packing")
    let some joint := Production.candidate (2*s) | throw (IO.userError "derivative width")
    let mut old := 0
    let mut new := 0
    let gaps := [0,1,16,32,75,128]
    for n in [s/2+1:s+1] do
      let actual := Production.active s (32*n)
      if actual != n then throw (IO.userError "active width")
      total := total+1
      for gap in gaps, i in [:6] do
        let a : Production.Space := {storage := s,limbs := n,gap}
        let some current := Production.current a | throw (IO.userError "missing native")
        let some trial := Production.select a next (!guarded) | throw (IO.userError "missing trial")
        let some b16 := Production.trial a 16 | throw (IO.userError "Newton control")
        let some nr := Production.select a joint true | throw (IO.userError "Newton trial")
        if nr.stage > b16.stage || (nr.width > 16 &&
            (Production.span nr.width n gap > s || !Production.liftable (2*s) nr.width)) then
          throw (IO.userError "bad derivative allocation")
        if nr.stage < b16.stage then deriv := deriv.set! i (deriv[i]!+1)
        if i == 0 then
          if current.width != 16 then old := old+1
          if trial.width != 16 then new := new+1
        if trial.stage < current.stage then counts := counts.set! i (counts[i]!+1)
        if trial.stage > current.stage then losses := losses.set! i (losses[i]!+1)
        -- A hypothetical unsigned stream may also have width 25.
        -- Only the production plan in a promoted bucket uses a terminal.
        for (shape,signed) in [(current,promoted && current.width == 25),(trial,false)] do
          let z := Production.span shape.width n gap + signed.toNat
          let safe := if signed then z ≤ Production.balancedLimit
                      else Production.liftable s shape.width
          if 2*z-1 > 2^shape.stage || (shape.width > 16 && (z > s || !safe)) then
            throw (IO.userError "unsafe shape")
        -- The guard deliberately trades a short single-tile transform
        -- for more parallel work. Count those separately from radix gains.
        if guarded then
          let some previous := Production.unguarded a | throw (IO.userError "prior plan")
          unless current == b16 do throw (IO.userError s!"bypass {n}/{gap}")
          if current != previous then
            unless previous.stage == 11 && 11 < current.stage && previous.width == 25 do
              throw (IO.userError s!"unexpected reroute {n}/{gap}")
            restored := restored.set! i (restored[i]!+1)
        else if promoted then
          let some prior := Production.unsignedPlan a | throw (IO.userError "unsigned control")
          if current.stage > prior.stage then throw (IO.userError s!"unexpected stage {n}/{gap}")
          if current.stage < prior.stage then promotedWins := promotedWins.set! i (promotedWins[i]!+1)
    IO.println s!"storage={s} native=B{w}:{old} stream=B{next}:{new} derivative=B{joint} unshiftedUpper={if new == 0 then 0 else s/2+new}"
  if total != 524160 then throw (IO.userError "width coverage")
  IO.println s!"checked={total} gaps=[0,1,16,32,75,128] distributedShorterVsUnsigned={promotedWins} restoredVsUnguarded={restored}"
  IO.println s!"streamVsCurrent shorter={counts} longer={losses} NewtonVsB16={deriv}"

-- Upper errors in units of 2^-192. Assume |twiddle error| ≤ 2u and
-- bound the combined butterfly / pointwise rounding by c*u times the
-- operation scale (c=8 or 16). These assumptions need a kernel audit.
def fft (s w prec c : Nat) : Nat := Id.run do
  let q := 2^192
  let u := 2^prec
  let mut M := 2^w-1
  let mut E := 0
  for _ in [:s] do
    E := 2*E + rounds ((2+2*c)*(M*q+E)) u
    M := 2*M
  E := 2*M*E + rounds (E*E) q + rounds (c*(M*q+E)^2) (q*u)
  M := M*M
  for _ in [:s] do
    E := 2*E + rounds ((2+2*c)*(M*q+E)) u
    M := 2*M
  -- Inverse scaling by an exact normal power of two. Two convolutions
  -- contribute to the larger component of an orbit update.
  return 2*rounds E (2^s)

def fourier : IO Unit := do
  for limbs in [129,256,1024,10000,16384,65536,524288] do
    for precision in [24,53,106] do
      for c in [8,16] do
        let mut good := 0
        let mut rescue := 0
        let mut derivative := 0
        let mut derivCheck := 0
        for w in [2:25] do
          let s := Plan.stages 1 (2*Production.span w limbs 75-1)
          let r := fft s w precision c
          if s ≤ 25 && 2*r < 2^192 then good := w
          -- If two integers are both within the certified radius and
          -- agree mod p, Recovery.modular proves uniqueness.
          if s ≤ 25 && 2*r < 2013265921*2^192 then rescue := w
          -- Four products in a doubled derivative component instead of
          -- two in the orbit. The transform is shared, the bound doubles.
          if s ≤ 25 && 4*r < 2^192 then derivative := w
          if s ≤ 25 && 4*r < 2013265921*2^192 then derivCheck := w
        IO.println s!"FFT limbs={limbs} p={precision} rounding={c} maxBits={good} withModulus={rescue} slope={derivative} slopeChecked={derivCheck}"

def prices (verbose : Bool) : IO Unit := do
  -- These are the archived upper and lower sync probes, no stall prices.
  -- Reference periods and complete root times remain separate.
  for nr in [false,true] do
    let mut rows := 0
    let mut out := 0
    for s in supported do
      for active in ([s/2+1,5*s/8,5*s/8+1,11*s/16,11*s/16+1,3*s/4,s] ++
          [10000,10241,10752,11892,15000,25359,25360,33765,33766,67528]).eraseDups do
        if active ≤ s/2 || active > s then continue
        for gap in [0,1,75,128] do
          let some (p,b) := base nr s active gap | throw (IO.userError "control")
          for extra in [0,2,active] do
            let n := active+extra
            let some storage := capacity n | out := out+1; continue
            let some (q,v) := base nr storage n gap | throw (IO.userError "expanded")
            for k in methods do
              let bill := alternative nr n gap q v k
              rows := rows+1
              -- A 1,000-step prefix, using a historical control of the
              -- same nominal width. Never reuse a price across roles.
              let price := match (nr,active) with
                | (true,10000) => some 127924128
                | (true,10241) => some 128646784
                | (true,16384) => some 191969472
                | (false,10000) => some 91592000
                | _ => none
              let caps := price.map fun ns => [Cooperative.syncLow,Cooperative.syncHigh].map fun sync =>
                ceiling (ns*1000000) ((1000*bill.sync+bill.entry)*sync) (1000*bill.units)
              if verbose || (active == 10000 && gap == 75 && extra == 0) then
                IO.println s!"nr={nr} active={active} gap={gap} words={n} control=B{p.width}/{p.stage}/{b.butterflies} {repr k} bfly={bill.butterflies} products={bill.products} exchanges={bill.exchanges} limbs={bill.carry} sync={bill.sync} entry={bill.entry} bytes={bill.scratchBytes} special={bill.units} gather={bill.gather} widen={bill.widen} historicalExclusiveFs={repr caps}"
    IO.println s!"nr={nr} pricedOrSymbolic={rows} unsupportedShapes={out}"

end Experiments

def main (args : List String) : IO Unit := do
  Experiments.stress
  Experiments.fourier
  Experiments.prices (args.contains "--all")
  Experiments.sweep
