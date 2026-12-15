import FractalSharkProofs.ReferenceOrbit.GPU.Research.Halley
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Control

/-! Run from FractalSharkLean. This driver proposes fixed-point candidates.
Only Disk.acceptPair has acceptance authority. The clipped curvature path
uses signed arithmetic shifts, not an emulation of CUDA HDR rounding. -/

open FractalSharkProofs.ReferenceOrbit
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open PrecisionEstimate (Parameter)
open View (Point)

inductive Step | newton | halley (width : Nat)
  deriving Repr, Inhabited

-- Zero width retains the entire fixed-point value. A positive width
-- clips the significands used by the second derivative only.
def trimInt (w : Nat) (x : Int) : Int :=
  let shift := x.natAbs.log2+1-w
  (x >>> shift) <<< shift

def clip (w : Nat) (z : Point) : Point :=
  if w == 0 then z else ⟨trimInt w z.x,trimInt w z.y⟩

def twiceProduct (z d : Point) : Point :=
  ⟨2*(z.x*d.x-z.y*d.y),2*(z.x*d.y+z.y*d.x)⟩

def endpoint (period bits : Nat) (mode : Step) (c : Point) :
    Option (Point × Point × Point) := Id.run do
  let mut z := View.zero
  let mut d := View.zero
  let mut h := View.zero
  for _ in [:period] do
    -- An escaping trial must never cause unbounded integer growth.
    if View.size z > 4*(View.scale bits).natAbs then return none
    if let .halley w := mode then
      let a := clip w d
      let dd := twiceProduct a a
      let zh := twiceProduct (clip w z) h
      h := clip w ⟨(dd.x+zh.x) >>> bits,(dd.y+zh.y) >>> bits⟩
    d := View.deriv bits z d
    z := View.update bits c z
  return some (z,d,h)

def proposal (period bits : Nat) (mode : Step) (c : Parameter) :
    Option (Parameter × Nat × Nat) := do
  let x := View.encode bits c
  let (z,d,h) ← endpoint period bits mode x
  if d == View.zero then none
  let a := twiceProduct z d
  let b := twiceProduct d d
  let u := twiceProduct z h
  let den : Point := ⟨b.x-u.x/2,b.y-u.y/2⟩
  -- A nonzero denominator alone is not a sufficient guard. Require
  -- |FH/(2D²)| ≤ 1/2 using integer squares at the common scale.
  if den == View.zero || View.square u > View.square b then none
  let delta := match mode with
    | .newton => View.correction bits z d
    | .halley _ => View.correction bits a den
  return (View.decode bits ⟨x.x-delta.x,x.y-delta.y⟩,bits-(View.size delta).log2,
    (View.size d).log2-bits)

def simulate (period : Nat) (start : Parameter) (steps : List (Nat × Step)) :
    Option (Parameter × List Nat) := do
  let mut c := start
  let mut history := []
  for (bits,mode) in steps do
    let (next,good,_) ← proposal period bits mode c
    c := next
    history := good :: history
  return (c,history.reverse)

def checker (period goal gridBits : Nat) (base : Parameter) : IO (Parameter → Bool) := do
  if period == 0 then throw (IO.userError "zero period")
  let grid : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨gridBits⟩
  let eps := 1/(2:ℚ)^goal
  let radius := 2*eps
  let some box := Disk.scan grid base radius period period 0 Disk.initial
    | throw (IO.userError "disk escaped or proper divisor could not be excluded")
  let check := Disk.acceptPair grid base box radius eps base
  if !check base then throw (IO.userError "baseline isolation or correction failed")
  return check

def compareTrial (period : Nat) (seed : Parameter) (check : Parameter → Bool)
    (label : String) (steps : List (Nat × Step)) (expected : Option Bool) : IO Unit := do
  let result := simulate period seed steps
  let ok := result.any (fun q => check q.1)
  IO.println s!"{label} period={period} passes={steps.length} accepted={ok} correctionBits={result.map Prod.snd}"
  if expected.any (· != ok) || (result.isNone && expected.isSome) then
    throw (IO.userError "unexpected regression or unsafe trial")

def viewFive (goal : Nat) : IO Unit := do
  let some base := Proposals.ladder goal 1 .full | throw (IO.userError "baseline")
  let check ← checker View.period goal (goal+384) base.point
  let run := compareTrial View.period View.center check
  let some control := Proposals.ladder goal 1 .early | throw (IO.userError "Newton")
  if !check control.point then throw (IO.userError "unverified adaptive Newton")
  IO.println s!"goal={goal} adaptiveNewton={control.passes.map Prod.fst} accepted=true"
  if goal == 267 then
    run "Newton" [(459,.newton)] (some false)
    for width in [24,32,48] do
      run s!"H{width} single" [(459,.halley width)] none
      run s!"H{width} then Newton" [(459,.halley width),(459,.newton)] none
    for w in [53:65] do
      run s!"H{w}" [(459,.halley w)] (some (decide (61 ≤ w)))
    run "H53 twice" (List.replicate 2 (459,.halley 53)) (some true)
    run "full" [(459,.halley 0)] (some true)
  else
    for (w,ok) in [(53,false),(128,true)] do
      run s!"H{w} twice then Newton" ([(4000,.halley w),(4000,.halley w)] ++
        [4000,4000,4428,8286].map (·,Step.newton)) (some ok)
    for (ws,ok) in [([128,256,512,512],false),([128,256,512,768],true),
        ([128,256,512,1024],true),([96,192,384,768],false)] do
      let passes := [4000,4000,4000,4428].zip (ws.map Step.halley)
      run s!"staged H{ws}" (passes ++ [(8286,.newton)]) (some ok)

-- Parse the authoritative decimal endpoints directly. A change in fixture
-- layout must fail rather than silently supplying a shortened center.
def preset14 : IO Parameter := do
  let raw ← IO.FS.readFile "../HpSharkFloatLib/FractalViewPresets.cpp"
  let [_,after] := raw.splitOn "case 14:" | throw (IO.userError "case 14")
  let [section14,_] := after.splitOn "case 15:" | throw (IO.userError "case 15")
  let mut vals := #[]
  for part in (section14.splitOn "HighPrecision{").drop 1 do
    let value := ((part.splitOn "}").headD "").toList.filter
      (fun ch => !ch.isWhitespace && ch != '"')
    let [left,right] := (String.ofList value).splitOn "." | throw (IO.userError "decimal")
    let some n := (left ++ right).toInt? | throw (IO.userError "digits")
    if right.length < 6600 then throw (IO.userError "short preset")
    vals := vals.push ((n:ℚ)/10^right.length)
  if vals.size != 4 then throw (IO.userError "preset length")
  return ⟨(vals[0]!+vals[2]!)/2,(vals[1]!+vals[3]!)/2⟩

def deep (certify : Bool) : IO Unit := do
  let seed ← preset14
  -- The LA stage length is a hypothesis here. Only a successful
  -- proper-divisor exclusion and common isolation prove the period.
  let period := 116694
  let bits := 22400
  let some (a,k,d) := proposal period bits .newton seed
    | throw (IO.userError "View 14 trial escaped")
  IO.println s!"View 14 trial period={period} correctionBits={k} slopeBits={d} unverified"
  if !certify then return
  let some (base,_) := simulate period a [(bits,.newton),(bits,.newton)]
    | throw (IO.userError "View 14 baseline")
  let check ← checker period 21760 22784 base
  compareTrial period seed check "View 14 Newton" [(bits,.newton)] none
  compareTrial period seed check "View 14 H256" [(bits,.halley 256)] none

namespace ControllerStudy

-- Exact floor(log2(a/b)) for positive inputs. Zero is tested separately.
def expRatio (a b : Nat) : Int :=
  let k := (a.log2 : Int)-b.log2
  if a <<< (-k).toNat < b <<< k.toNat then k-1 else k

structure Pass where
  point : Parameter
  usedH : Bool
  e : Int
  zero : Bool
  small : Bool

-- Charge curvature even if the gate rejects its use. Preserve low
-- coordinate bits when a low-precision proposal updates the host center.
def observe (p goal bits : Nat) (x : Parameter) (w : Option Nat) : Option Pass := do
  let (z,d,h) ← endpoint p bits (w.map Step.halley |>.getD .newton) (View.encode bits x)
  let sq := fun v => (View.square v).natAbs
  let dd := sq d
  if dd == 0 then none
  let num := sq z*sq h
  let gate := w.isSome && (num == 0 || expRatio num (dd*dd) ≤ -12)
  let b := twiceProduct d d
  let u := twiceProduct z h
  let den : Point := ⟨b.x-u.x/2,b.y-u.y/2⟩
  let ok := gate && den != View.zero
  let delta := if ok then View.correction bits (twiceProduct z d) den else View.correction bits z d
  let step := View.decode bits delta
  let e := expRatio (sq delta) (1 <<< (2*bits))
  let err := sq delta ^ 2 * sq h
  -- Without curvature, require a zero correction or an independently
  -- small step at the target. No zero-curvature shortcut is inferred.
  let small := if w.isSome then err == 0 || expRatio err (dd <<< (4*bits)) ≤ -2*(goal:Int)
    else sq delta == 0 || e ≤ -2*(goal:Int)
  return ⟨⟨x.x-step.x,x.y-step.y⟩,ok,e,delta == View.zero,small⟩

-- Zero-gap, equal-width matrix proxy. The actual derivative width, tiny
-- path, chunking, conversions, check and recovery must be priced separately.
def cost (bits : Nat) : Option (Nat × Nat × Nat) := do
  let s ← Schedule.capacity (((bits+31)/32))
  let n := Production.active s bits
  let (_,work) ← Architectures.base true s n 0
  return (n,work.butterflies,work.sync)

def run (period goal : Nat) (seed : Parameter) (check : Parameter → Bool)
    (width : Option Nat) (recovery : Bool) : IO Bool := do
  let mut x := seed
  let mut prev := none
  let mut active := if recovery then goal else Control.first goal
  let mut history := #[]
  let mut first := 0
  let mut hCount := 0
  let mut stopped := false
  for i in [1:33] do
    let some pass := observe period goal active x width | break
    history := history.push active
    if pass.usedH then hCount := hCount+1
    x := pass.point
    -- The pre-correction scan is an offline oracle. Its result never
    -- controls the iteration or displaces the mandatory final correction.
    if first == 0 && check x then first := i
    if (active == goal && pass.small) || Control.early goal active pass.e pass.zero recovery then
      stopped := true
      break
    active := if recovery then goal else Control.next goal active pass.e prev pass.zero
    prev := some pass.e
  let finalBits := Control.finalWidth goal
  let ok := stopped && (proposal period finalBits .newton x).any (fun t => check t.1)
  let mut counts := #[]
  let mut total := 0
  let mut joins := 0
  for bits in (if stopped then history.push finalBits else history) do
    let some (n,b,j) := cost bits | throw (IO.userError "unsupported precision")
    counts := counts.push n
    total := total+b
    joins := joins+j
  IO.println s!"period={period} goal={goal} curvature={width} full={recovery} used={hCount} firstCheck={first} beforeFinal={history} final={if stopped then finalBits else 0} limbs={counts} bflyPerStepSum={total} joinsPerStepSum={joins} accepted={ok}"
  (← IO.getStdout).flush
  return ok

def study : IO Unit := do
  for (p,goal,start) in [
      (2,256,(⟨-1001/1000,0⟩ : Parameter)), (3,256,⟨-123/1000,745/1000⟩),
      (43,512,⟨-0.7431325047313953,0.1317911288697174⟩),
      (256,4096,⟨-1.40114632582694617864728823871260634766,0⟩),
      (1024,8192,⟨-1.40115478254661784121861253772186469868,0⟩),
      (View.period,512,View.center),(View.period,8192,View.center)] do
    let mut base := start
    for _ in [:16] do
      let some (b,k,_) := proposal p (goal+192) .newton base | throw (IO.userError "control baseline")
      base := b
      if k > goal+32 then break
    let check ← checker p goal (goal+384) base
    let reference ← run p goal start check (some 53) true
    if !reference then throw (IO.userError "full-width common-disk control failed")
    for w in [none,some 53,some 128,some 0] do
      let _ ← run p goal start check w false

end ControllerStudy

def main (args : List String) : IO Unit := do
  match args with
  | ["--control"] => ControllerStudy.study
  | ["14"] => deep true
  | ["14-pilot"] => deep false
  | ["8094"] => viewFive 8094
  | [] =>
    -- Exact and nonreal centers use the same end-to-end decision.
    for (p,start) in [(2,(⟨-1001/1000,0⟩ : Parameter)),(3,⟨-123/1000,745/1000⟩),
        (4,⟨-13107/10000,0⟩)] do
      let some (base,_) := simulate p start (List.replicate 8 (432,.newton))
        | throw (IO.userError "simple baseline")
      let check ← checker p 256 512 base
      for width in [24,53,128] do
        -- Price only the first independently certified prefix. The scan
        -- is shared for this experiment, never inferred from the update.
        let mut x := start
        for i in [1:9] do
          let some (y,_,_) := proposal p 432 (.halley width) x | break
          x := y
          if check x then
            IO.println s!"period={p} H{width} first verified prefix={i}"
            break
      compareTrial p start check "H128" (List.replicate 6 (432,.halley 128)) (some true)
    viewFive 267
  | _ => throw (IO.userError "expected no arguments, --control, 8094, 14-pilot or 14")
