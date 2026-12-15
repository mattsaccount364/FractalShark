module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Opportunities
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.StepBound
import Mathlib.Tactic.Ring

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Search

open Solver Schedule

/-! A finite backward search over output bit counts. An edge i → j asks
what it costs to reach i from j correct bits. Its direction is reversed
relative to numerical execution. A fresh result is always independently
checked. Reuse edges require an external bound on the stale value valid
at the *current* parameter. They are disabled in the ordinary search. -/

inductive Mode | newton | frozen | halley | reuse
  deriving BEq, Repr, Inhabited
inductive Scaling | flat | linear | quadratic | ntt
  deriving Repr, Inhabited

structure Scenario where
  initial : ℕ
  goal : ℕ
  loss : ℕ
  period : ℕ
  scaling : Scaling
  curvaturePercent : ℕ
  hCap : ℕ
  staleD : ℕ := 0
  staleH : ℕ := 0
  enableHalley : Bool := true
  setup : ℕ := 0
  check : ℕ := 0
  failed : ℕ := 0
  deriving Repr, Inhabited

-- Synthetic price units per update. The NTT scenario charges a minimum
-- active orbit width, asymmetric convolution support, input/output traffic
-- and barrier counts. The other scenarios are scaling controls. None of
-- these units is a measured GPU cycle.
def shapeWork (m : Scaling) (a b : ℕ) : ℕ :=
  match m with
  | .flat => 1
  | .linear => max a b
  | .quadratic => a*b
  | .ntt =>
    let s := ((2*a+2*b-2).log2)+1
    4*pairs s+3*2^s+2*(a+b)+(if s ≤ 10 then 0 else matrixBarriers (dims true true s)*4096)

structure Move where
  edge : Edge
  mode : Mode
  fBits : ℕ
  dBits : ℕ
  hBits : ℕ
  deriving Repr, Inhabited

def offer (c : Scenario) (input output : ℕ) (mode : Mode) : Option Move := do
  let f := output+c.loss
  let d := demand output c.loss input 1
  let h := demand output c.loss input 2
  let n := max 129 (rounds f 32)
  let m := max 1 (rounds d 32)
  let k := max 1 (rounds h 32)
  if input ≥ output || n > 524288 then none
  let zCost := shapeWork c.scaling n n
  let dCost := shapeWork c.scaling n m
  -- H'=2(D²+zH) needs two products. Clipping operands to the H budget
  -- is conditional on the recurrence error bound, including discarded bits.
  let hCost := 2*shapeWork c.scaling k k
  let regular := 100*(zCost+dCost)
  let fee ← match mode with
    | .newton => if f ≤ 2*input then some regular else none
    | .frozen => if f ≤ 2*input && d ≤ c.staleD && c.staleD > 0 then some (100*zCost) else none
    | .halley =>
      if c.enableHalley && h > 0 && h ≤ c.hCap && output ≤ halleyBits input f d h c.loss
      then some (regular+c.curvaturePercent*hCost) else none
    | .reuse =>
      if c.enableHalley && h > 0 && h ≤ c.staleH && output ≤ halleyBits input f d h c.loss
      then some regular else none
  return ⟨⟨output,input,c.period*fee⟩,mode,f,d,h⟩

-- Include the ascending and descending Newton and Halley ladders.
-- Comparison is over exactly this finite mesh, not all integer schedules.
def mesh (c : Scenario) : List ℕ := Id.run do
  let mut xs := [c.initial,c.goal]
  for order in [2,3] do
    let mut a := c.initial
    let mut b := c.goal
    for _ in [:c.goal.log2+2] do
      let up := min c.goal (order*a-c.loss)
      let down := max c.initial (rounds (b+c.loss) order)
      if up ≤ a && b ≤ down then break
      if a < up then
        a := up
        xs := a::xs
      if down < b then
        b := down
        xs := b::xs
  return xs.eraseDups.mergeSort

structure Candidate where
  target : ℕ
  cost : ℕ
  path : List Move
  deriving Repr, Inhabited

structure Report where
  result : Candidate
  nodes : ℕ
  edges : ℕ
  total : ℕ
  deriving Repr

def run (c : Scenario) : Except String (Option Report) := do
  if c.initial == 0 || c.goal ≤ c.initial || c.period == 0 then throw "invalid workload"
  let states := mesh c
  let mut table : List Candidate := [⟨c.initial,0,[]⟩]
  let mut edges : List Edge := []
  for target in states do
    let mut winner : Option Candidate := none
    for prior in table do
      for mode in [Mode.newton,.frozen,.halley,.reuse] do
        let some a := offer c prior.target target mode | continue
        edges := a.edge::edges
        let cost := prior.cost + a.edge.fee
        if winner.all (cost < ·.cost) then
          winner := some ⟨target,cost,a::prior.path⟩
    if let some row := winner then table := row::table
  let some chosen := table.find? (·.target == c.goal) | return none
  let potential := fun i => ((table.find? (·.target == i)).map Candidate.cost).getD 0
  let path := chosen.path.map Move.edge
  -- Solver.certificate turns these three executable checks into an
  -- optimality guarantee for the enumerated menu with these prices.
  if !valid edges potential || !audit edges c.initial c.goal path ||
      (path.map Edge.fee).sum + potential c.initial != potential c.goal then
    throw "Bellman certificate failed"
  return some ⟨chosen,table.length,edges.length,c.setup+chosen.cost+c.check+c.failed⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Search
