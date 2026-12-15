import FractalSharkProofs.ReferenceOrbit.GPU.Research.DecisionCosts
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Control
import Std.Data.HashMap

/-! Compare pass schedules under explicit scenarios, never select a
runtime policy. A path certificate establishes optimality only among the
listed edges and prices. StudyChoices separately checks actual endpoints. -/
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open Schedule Solver

namespace JetSearch

structure Prices where
  sync : Nat
  mul : Nat
  jetPercent : Nat
  stale : Bool
  fail : Nat

-- One resident cooperative grid. Reuse the same provisional price for
-- modular multiplication and a butterfly. These are stress scenarios,
-- not measurements of transform throughput or derivative residency.
def stageCost (p : Prices) (s : Nat) (nr : Bool) :=
  let prod := work nr s+products nr*2^s
  let joins := if s ≤ 10 then 0 else matrixBarriers (dims nr true s)
  p.mul*prod+p.sync*joins

def stage (bits : Nat) :=
  let n := max 129 (rounds bits 32)
  (4*n-2).log2+1

def tangent (p : Prices) (f d : Nat) :=
  let z := stageCost p (stage f) false
  let s := stage f
  let both := stageCost p s true
  -- At a shared transform length, deleting low derivative limbs
  -- reduces packing traffic only. Do not discount the transform.
  z+(if d == 0 then 0 else both-z)

-- At the next two orders H'=2(D²+zH), J'=2(3DH+zJ). Price two
-- short products per additional channel with separate synchronization.
-- Lower input precision requires its own validated recurrence bound.
def extra (p : Prices) (bits : Nat) :=
  if bits == 0 then 0 else
    rounds (p.jetPercent*2*stageCost p (stage bits) false) 100

structure State where
  bits : Nat
  total : Nat
  path : List (String × Edge)
  deriving Inhabited

def axis (c : Search.Scenario) : List Nat := Id.run do
  let mut xs := Search.mesh c
  let mut b := c.goal
  let mut a := c.initial
  for _ in [:c.goal.log2+1] do
    a := min c.goal (4*a-c.loss)
    b := max c.initial (rounds (b+c.loss) 4)
    xs := a::b::xs
  return xs.eraseDups.mergeSort

def offers (c : Search.Scenario) (p : Prices) (b t order : Nat) : List (String × Nat) := Id.run do
  let f := t+c.loss
  let d := demand t c.loss b 1
  let h := demand t c.loss b 2
  let j := demand t c.loss b 3
  let dw := tangent p f d
  let mut rows := []
  if f ≤ 2*b then rows := ("N",dw)::rows
  if order ≥ 3 && f ≤ 3*b && h > 0 && t ≤ halleyBits b f d h c.loss then
    rows := ("H",dw+extra p h)::rows
  if order ≥ 4 && j > 0 && t ≤ SolverPaths.bits4 b f d h j c.loss then
    -- J denotes either fourth-order proposal. Their vector recurrences
    -- agree. Different scalar corrections must pay out of the margin.
    rows := ("J",dw+extra p h+extra p j)::rows
  -- A first full pass initializes the retained derivative. For a chord,
  -- previous precision is at least ceil((b+loss)/4) since all incoming
  -- edges gain at most fourth order. Both need external slope bounds.
  if p.stale && c.initial < b && f ≤ 2*b then
    if d ≤ c.initial then rows := ("F",tangent p f 0)::rows
    if d ≤ rounds (b+c.loss) 4 then rows := ("S",tangent p f 0)::rows
  return rows

def solve (c : Search.Scenario) (p : Prices) (order : Nat) : IO (Nat × String) := do
  let mut table : List State := [⟨c.initial,0,[]⟩]
  let mut v : Std.HashMap Nat Nat := {}
  let mut edges := []
  for t in axis c do
    if t ≤ c.initial then continue
    let mut best : Option State := none
    for old in table do
      if 4*old.bits < t+c.loss then continue
      for (label,time) in offers c p old.bits t order do
        let edge : Edge := ⟨t,old.bits,c.period*time⟩
        edges := edge::edges
        let cost := old.total+edge.fee
        if best.all (cost < ·.total) then
          best := some ⟨t,cost,(label,edge)::old.path⟩
    if let some win := best then
      v := v.insert t win.total
      table := win::table
  let win::_ := table | throw (IO.userError "empty")
  let path := win.path.map Prod.snd
  let value := fun k => v.getD k 0
  if win.bits != c.goal || !valid edges value || !audit edges c.initial c.goal path ||
      (path.map Edge.fee).sum + value c.initial != value c.goal then
    throw (IO.userError "optimality check")
  let width := Control.finalWidth c.goal
  let correction := c.period*tangent p width width
  -- A fresh correction and independent scan at every attempt. Express
  -- the scan as one full pass for this scenario. Reject the prediction
  -- if actual verification, scalar steps or replay exceed its margin.
  let check := c.period*tangent p (c.goal+384) (c.goal+384)
  let total := c.setup+win.total+(1+p.fail)*(correction+check)
  return (total,String.join (win.path.reverse.map Prod.fst))

def run : IO Unit := do
  let goals : List Nat := ([512,8192,21760,320000,380544] ++ supported.map (fun n => n*32-384)).eraseDups
  let cards : List (Nat × Nat) := [(Cooperative.syncLow,300),(Cooperative.syncHigh,4770)]
  let scales : List Nat := [25,50,100]
  for goal in goals do
    for (sync,mul) in cards do
      let period := if goal == 21760 then 116694 else 16045
      let c : Search.Scenario := {
        initial := 128,goal,loss := 16,period,scaling := .ntt,
        curvaturePercent := 100,hCap := goal}
      let control : Prices := ⟨sync,mul,100,false,0⟩
      let (base,n) ← solve c control 2
      for k in scales do
        let (third,h) ← solve c {control with jetPercent := k} 3
        let (fourth,j) ← solve c {control with jetPercent := k} 4
        let (reuse,r) ← solve c {control with jetPercent := k, stale := true} 4
        if third > base || fourth > third || reuse > fourth then throw (IO.userError "menu")
        let (retry,_) ← solve c {control with jetPercent := k, fail := 1} 4
        IO.println s!"bits={goal} sync={sync} mul={mul} jet={k}% control={n} third={h}/{10000*third/base} fourth={j}/{10000*fourth/base} stale={r}/{10000*reuse/base} retryBP={10000*retry/base}"

end JetSearch

def main : IO Unit := JetSearch.run
