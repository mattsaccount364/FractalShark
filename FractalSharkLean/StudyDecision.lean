import FractalSharkProofs.ReferenceOrbit.GPU.Research.CostBounds

/-! lake env lean --run StudyDecision.lean [refinement-log ...]
Integer stress and prespecified sensitivity scenarios. Timing inputs
for prefix ceilings are never substituted for complete frame times. -/
open FractalSharkProofs.ReferenceOrbit.GPU
open Research Research.Alternatives Research.Architectures

namespace Decision

-- Bézout coefficient of a mod m. The independently evaluated valid
-- predicate checks this untrusted constructor at every internal node.
def inverse (a m : Int) : Int := Id.run do
  let mut p := m
  let mut q := a%m
  let mut u := 0
  let mut v := 1
  for _ in [:2*m.natAbs.log2+4] do
    if q == 0 then break
    let t := p/q
    let rem := p-t*q
    let next := u-t*v
    p := q
    q := rem
    u := v
    v := next
  return u%m

-- A pairwise coprime bank suffices. Primality of individual channels
-- is not required. The product, not a nominal width, controls lifting.
def makeBank (bits : Nat) : IO ResidueTree.Bank := do
  let mut nodes := #[]
  let mut product := 1
  for i in [:bits] do
    let m := (1 <<< 31)-1-2*i
    if m ≤ 2^30 then throw (IO.userError "bank exhausted")
    if Nat.gcd m (product%m) == 1 then
      nodes := nodes.push (ResidueTree.Bank.leaf m, (m : Int))
      product := product*m
      if product.log2 ≥ bits then break
  if product.log2 < bits then throw (IO.userError "capacity")
  for _ in [:nodes.size] do
    if nodes.size ≤ 1 then break
    let mut parents := #[]
    for i in [:nodes.size:2] do
      let some (l,m) := nodes[i]? | throw (IO.userError "left subtree")
      if let some (r,n) := nodes[i+1]? then
        parents := parents.push (ResidueTree.Bank.node l r (inverse m n),m*n)
      else parents := parents.push (l,m)
    nodes := parents
  let [(t,m)] := nodes.toList | throw (IO.userError "tree")
  if m != (product:Int) || m != ResidueTree.capacity t || !ResidueTree.valid t then
    throw (IO.userError "unverified bank")
  return t

def residueStress : IO Unit := do
  for n in [129,256,512,1024] do
    let bits := n*32
    let t ← makeBank (2*bits+6)
    let s := (1:Int) <<< bits
    let c : Pair := ⟨-s+s/64,-s/128+1⟩
    let mut z : Pair := ⟨0,0⟩
    let mut d := z
    for _ in [:8] do
      let a := raw s c z
      let b := tangent s z d
      for v in [a.x,a.y,b.x,b.y] do
        if 2*v.natAbs ≥ (ResidueTree.capacity t).natAbs then throw (IO.userError "alias")
      let trial := Pipeline.step t s c z d
      z := Pipeline.reducePair s a
      d := Pipeline.reducePair s b
      if trial != (z,d) then throw (IO.userError "tree mismatch")
    IO.println s!"CRT n={n} leaves={ResidueTree.leaves t} depth={ResidueTree.depth t} productBits={(ResidueTree.capacity t).natAbs.log2+1} verifiedSteps=8"
    (← IO.getStdout).flush

-- Full-result timing sensitivity. Common is in parts per 10000 of the
-- total. An unchanged second track requires a 10% win in this one.
def headroom : IO Unit := do
  for (passes,reduced) in [(6,5),(5,5),(4,4),(2,2)] do
    for fixed in [0,1000,2000,4000,6000] do
      let old := 10000*passes
      let shared := fixed*passes
      let proposed := (10000-fixed)*reduced + shared
      let overhead := ceiling old proposed reduced
      let joint := ceiling (9*old/10+1) proposed reduced
      IO.println s!"passes={passes}->{reduced} sharedBP={fixed} maxExtraStrict={overhead} maxExtraJoint={joint} (per reduced pass, 10000=old average incl shared)"
  -- The complete tentative plans. These are arithmetic shapes with
  -- symmetric nonzero support. Padding and storage are tested again.
  for n in [10000,10241,11264,11265,11776,11892,12288,25359,25360,33765,33766,67528] do
    let some s := Schedule.capacity n | throw (IO.userError "shape")
    for gap in [0,1,75,128] do
      let a : Production.Space := {storage := s,limbs := n,gap}
      let some r := Production.current a | throw (IO.userError "renderer")
      let some w := packed a | throw (IO.userError "packed")
      let some d := Production.trial a 16 | throw (IO.userError "Newton")
      let some k := Production.candidate (2*s) | throw (IO.userError "support")
      let some h := Production.select a k true | throw (IO.userError "tangent")
      let rr := (ntt false r).butterflies-(ntt false w).butterflies
      let dr := (ntt true d).butterflies-(ntt true h).butterflies
      IO.println s!"n={n} gap={gap} render=B{r.width}->{w.width} slope=B16->{h.width} savedButterflies={rr},{dr}"
  -- Reprice work omitted by the direct product floors. The lower and
  -- upper event probes belong to the historical 65x256 experiment.
  for nr in [false,true] do
    let some (shape,w) := base nr 16384 10000 75 | throw (IO.userError "control")
    let ns := if nr then 127924128 else 91592000
    for kind in [Kind.high,.crtTree,.dualRns,.byteMma,.cyclic,.sequential] do
      let bill := alternative nr 10000 75 shape w kind
      for reserve in [0,10,25,50] do
        -- Reserve non-special work explicitly, including packing, signed
        -- correction, traffic and replay. This is a ceiling, never a fit.
        let caps := [Cooperative.syncLow,Cooperative.syncHigh].map fun sync =>
          ceiling (ns*1000000) ((1000*bill.sync+bill.entry)*sync+ns*10000*reserve) (1000*bill.units)
        IO.println s!"historical nr={nr} {repr kind} reservedPercent={reserve} capFs={caps}"

def field (line key : String) : IO String := do
  let [_,right] := line.splitOn key | throw (IO.userError s!"missing or duplicate field {key}")
  return (right.splitOn " ").headD ""

def natural (line key : String) : IO Nat := do
  let some n := (← field line key).toNat? | throw (IO.userError s!"integer field {key}")
  return n

-- Replay an ordinary successful fresh GPU refinement from FeatureFinder's
-- own recorded exponents, rather than deriving native exponents from the
-- approximate curvature experiment. Only explicit successful certificates
-- for this same solve are admitted. Zero steps are not encoded in this log.
def recorded (path : String) : IO Unit := do
  let mut goal := 0
  let mut expected := 0
  let mut prev := none
  let mut widths : Array Nat := #[]
  let mut exps : Array Int := #[]
  let mut prediction := false
  let mut mismatch := false
  let mut checkedUs : Option (Nat × Nat) := none
  let mut correction := false
  let mut count := 0
  for rawLine in (← IO.FS.lines path) do
    let line := rawLine.trimAscii.toString
    if line.contains "RefinePeriodicPoint: coord_prec(bits)=" then
      let some n := ((← field line "coord_prec(bits)=").replace "," "").toNat?
        | throw (IO.userError "goal")
      goal := n
      expected := Control.first goal
      prev := none
      widths := #[]
      exps := #[]
      mismatch := false
      prediction := false
      checkedUs := none
      correction := false
    if line.contains "Refinement iter " && line.contains " of 32 at " then
      mismatch := mismatch || correction || (← natural line "Refinement iter ") != widths.size
      let active ← natural line " of 32 at "
      mismatch := mismatch || active != expected || widths.size != exps.size
      widths := widths.push active
    if line.contains " diag: rho2_exp2=" then
      let some e := (← field line "step_norm_exp2=").toInt? | throw (IO.userError "exponent")
      let some active := widths.back? | throw (IO.userError "missing pass")
      prediction := Control.early goal active e false false
      expected := Control.next goal active e prev false
      prev := some e
      exps := exps.push e
    if line.contains "entering final correction" then
      mismatch := mismatch || correction || (← natural line "predicted=") != (if prediction then 1 else 0)
      correction := true
    if line.contains "Newton disk check period=" && line.contains "recovery=0 verified=1" then
      mismatch := mismatch || (← natural line "bits=") != goal || !correction || checkedUs.isSome
      checkedUs := some (← natural line "period=",← natural line "elapsed_us=")
    -- The earlier View 5 runner numbered the adaptive backend 3.
    -- The current runner uses GPU=0 and includes period in every row.
    let legacy := line.contains "View 5 refinement bits=" && line.contains "backend=3 success=1"
    let current := line.contains "Refinement period=" && line.contains "backend=0 success=1"
    if legacy || current then
      let period ← if legacy then pure 16045 else natural line "period="
      let ms ← natural line "elapsed_ms="
      let some (certPeriod,us) := checkedUs | throw (IO.userError "missing verification")
      if mismatch || period == 0 || period != certPeriod || goal != (← natural line "bits=") ||
          exps.size != widths.size || widths.isEmpty || ms*1000+999 < us then
        throw (IO.userError s!"controller mismatch period={period} bits={goal}")
      count := count+1
      -- The runner floors total time to milliseconds and check time to
      -- microseconds. Bound the other work without overstating precision.
      let raw := ms*1000
      IO.println s!"archived {path} period={period} goal={goal} widths={widths} exponents={exps} predicted={prediction} totalMs={ms} checkUs={us} noncheckUs=[{raw-us-1},{raw+1000-us})"
      checkedUs := none
  if count == 0 then throw (IO.userError "no qualified GPU refinement")

end Decision

def main (args : List String) : IO Unit := do
  for path in args do Decision.recorded path
  Decision.headroom
  Decision.residueStress
