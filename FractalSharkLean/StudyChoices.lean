import FractalSharkProofs.ReferenceOrbit.GPU.Research.SolverPaths

/-! Numerical comparison of proposal generators. A full-width common scan
is split and resumed once per fixture. Neither a small step nor the solver
order is accepted in place of the final independent disk test. -/
open FractalSharkProofs.ReferenceOrbit
open GPU.Research
open PrecisionEstimate (Parameter)
open View (Point)

namespace Choices

def plus (a b : Point) : Point := ⟨a.x+b.x,a.y+b.y⟩
def sub (a b : Point) : Point := ⟨a.x-b.x,a.y-b.y⟩
def scale (n : Int) (a : Point) : Point := ⟨n*a.x,n*a.y⟩
def times (p : Nat) (a b : Point) : Point :=
  ⟨(a.x*b.x-a.y*b.y) >>> p,(a.x*b.y+a.y*b.x) >>> p⟩

inductive Method | newton | frozen | chord | halley | series | householder
  deriving BEq, Repr, Inhabited

structure Jet where
  z : Point := View.zero
  d : Point := View.zero
  h : Point := View.zero
  j : Point := View.zero
  deriving Inhabited

-- Derivatives of z²+c at the current point. Do not charge or compute
-- derivatives on residual-only evaluations.
def evaluate (n p : Nat) (c : Point) (order : Nat) : Option Jet := Id.run do
  let mul := times p
  let mut s : Jet := {}
  for _ in [:n] do
    if View.size s.z > 4*(1 <<< p) then return none
    let j := if order < 3 then View.zero else
      plus (scale 6 (mul s.d s.h)) (scale 2 (mul s.z s.j))
    let h := if order < 2 then View.zero else
      scale 2 (plus (mul s.d s.d) (mul s.z s.h))
    let d := if order < 1 then View.zero else View.deriv p s.z s.d
    s := ⟨View.update p c s.z,d,h,j⟩
  return some s

def order (m : Method) (first : Bool) :=
  match m with
  | .newton => 1
  | .frozen | .chord => if first then 1 else 0
  | .halley => 2
  | .series | .householder => 3

def delta (p : Nat) (m : Method) (s : Jet) (prior : Option (Point × Jet))
    (x : Point) : Option Point := do
  let mul := times p
  let one : Point := ⟨View.scale p,0⟩
  if let some (y,t) := prior then
    if m == .chord then
      let den := sub s.z t.z
      if den == View.zero then none
      -- Multiplying before division in fixed point would discard the
      -- residual at the final pass. Keep both products at double scale.
      return View.correction 0 (times 0 s.z (sub x y)) den
    if m == .frozen then
      if t.d == View.zero then none
      return View.correction p s.z t.d
  if s.d == View.zero then none
  let a := View.correction p s.z s.d
  if order m true == 1 then return a
  let b := View.correction p s.h (scale 2 s.d)
  let ba := mul b a
  let c := View.correction p s.j (scale 6 s.d)
  let caa := mul (mul c a) a
  if m == .series then return mul a (sub (plus (plus one ba) (scale 2 (mul ba ba))) caa)
  let den := if m == .halley then sub one ba else plus (sub one (scale 2 ba)) caa
  if View.square den * 4 < View.square one then none
  return View.correction p (if m == .halley then a else mul a (sub one ba)) den

def baseline (p n : Nat) (seed : Point) : Option Point := Id.run do
  let mut x := seed
  for _ in [:18] do
    let some s := evaluate n p x 1 | return none
    if s.d == View.zero then return none
    let a := View.correction p s.z s.d
    x := sub x a
    if View.size a < 2^80 then break
  return some x

def run (period goal : Nat) (start : Parameter) : IO Unit := do
  let p := goal+192
  let seed := View.encode p start
  let some base := baseline p period seed | throw (IO.userError "baseline")
  let center := View.decode p base
  let g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨goal+384⟩
  let ε := 1/(2:ℚ)^goal
  let r := 2*ε
  let cut := period/3
  let some a := Disk.scan g center r period cut 0 Disk.initial | throw (IO.userError "prefix")
  let some b := Disk.scan g center r period (period-cut) cut a | throw (IO.userError "continuation")
  let check := Disk.acceptPair g center b r ε center
  if !check center then throw (IO.userError "uncertified reference")
  for m in [Method.newton,.frozen,.chord,.halley,.series,.householder] do
    let mut x := seed
    let mut old := none
    let mut work := Array.replicate 4 0
    let mut accepted := false
    let mut attempts := 0
    let mut firstCheck := 0
    for i in [1:25] do
      let o := order m old.isNone
      let some s := evaluate period p x o | break
      work := work.set! o (work[o]!+1)
      let some dx := delta p m s old x | break
      if m != .frozen || old.isNone then old := some (x,s)
      x := sub x dx
      if firstCheck == 0 && check (View.decode p x) then firstCheck := i
      -- The correction trigger is deliberately common to all paths.
      -- A failed certification consumes another full pass.
      if View.size dx ≤ 2^(p-goal/4) then
        attempts := attempts+1
        let q := Control.finalWidth goal
        let y := View.encode q (View.decode p x)
        let some f := evaluate period q y 1 | break
        if f.d == View.zero then break
        if check (View.decode q (sub y (View.correction q f.z f.d))) then
          accepted := true
          break
    if m == .newton && !accepted then throw (IO.userError "Newton control")
    IO.println s!"period={period} goal={goal} {repr m} counts[residual,D,H,J]={work} finalAttempts={attempts} beforeFinal={firstCheck} verified={accepted}"
    (← IO.getStdout).flush

end Choices

def main (args : List String) : IO Unit := do
  if args.isEmpty then
    for (n,bits,x) in [(2,256,(⟨-1001/1000,0⟩ : Parameter)),(3,256,⟨-123/1000,745/1000⟩),
        (43,512,⟨-0.7431325047313953,0.1317911288697174⟩),
        (256,4096,⟨-1.40114632582694617864728823871260634766,0⟩),
        (1024,8192,⟨-1.40115478254661784121861253772186469868,0⟩),
        (View.period,512,View.center)] do Choices.run n bits x
  else if args == ["8192"] then Choices.run View.period 8192 View.center
  else throw (IO.userError "expected no arguments or 8192")
