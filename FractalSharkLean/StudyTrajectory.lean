import FractalSharkProofs.ReferenceOrbit.GPU.Research.Production

/-! Integer-only, common decimal input. Normalized sign/magnitude and
fixed-grid proposals are compared with a finer outward disk. The staged
product experiment is a sensitivity control. OrbitAudit reads actual
MPIR and device limbs, including any additional host limbs. -/
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open View

namespace Trajectory

-- Truncate toward zero, including negative real components. Reject any
-- insufficient backing grid instead of assigning an artificial last bit.
def quant (p grid : Nat) (a : Int) : Int :=
  let d := a.natAbs.log2+1
  let m := a.natAbs >>> (d-p)
  let k := d-p-grid
  if a == 0 then 0 else
  if d < p+grid then panic! "increase the witness grid"
  else if a < 0 then -((m <<< k : Nat) : Int) else (m <<< k : Nat)

def step (p g : Nat) (z c : Point) (split : Bool) : Point :=
  let mul := fun x y : Int =>
    if split then quant p g (x*y) <<< g else x*y
  ⟨quant p g (mul z.x z.x - mul z.y z.y + (c.x <<< g)),
   quant p g (2*mul z.x z.y + (c.y <<< g))⟩

def distance (z w : Point) := (z.x-w.x).natAbs+(z.y-w.y).natAbs
def bin (g d : Nat) := if d == 0 then "exact" else toString ((d.log2:Int)-g)

-- With 96 significant bits in the larger component, round both absolute
-- components up, and restore the shift after taking the square root.
def norm (z : Point) :=
  let s := (size z).log2+1-96
  let ceil := fun x : Int => (x.natAbs+(1 <<< s)-1) >>> s
  (Nat.sqrt ((ceil z.x)^2+(ceil z.y)^2)+1) <<< s

-- The exact decimal parameter is encoded once on the finer grid. At
-- most two grid units from that encoding and two from the complex update.
def grow (z : Point) (r g : Nat) := (((2*norm z+r)*r + (1 <<< g)-1) >>> g)+4

structure Stats where
  z : Point := zero
  first : Nat := 0
  peak : Nat := 0
  last : Nat := 0
  relative : Int := -100000
  escape : Nat := 0
  deriving Inhabited

def see (s : Stats) (next w : Point) (r g i : Nat) : Stats :=
  let d := distance next w
  let first := if s.first == 0 && d > 2*r then i else s.first
  let rel := if size w > r && d > 0 then ((d+2*r).log2 : Int)+1-(size w-r).log2 else s.relative
  let esc := if s.escape == 0 && square next > (4 <<< (2*g)) then i else s.escape
  ⟨next, first, max s.peak (d+2*r), d+2*r, max s.relative rel, esc⟩

-- Force the endpoint comparison through the same independent witness.
-- A componentwise L1 bound is sufficient for an error upper bound. To
-- rank Euclidean distances, compare squared distances with a 2r margin.
def closer (a b w : Point) (r : Nat) :=
  let u := square ⟨a.x-w.x,a.y-w.y⟩
  let v := square ⟨b.x-w.x,b.y-w.y⟩
  let t := v-u-4*(r:Int)^2
  decide (0 < t ∧ 16*(r:Int)^2*u < t*t)

-- Test the conservative 2R rule on normalized fused results. For k
-- discarded diagonals each convolution contributes at most
-- k*(B-1)*(B^k-1). The derivative streams can have four contributions.
def risk (p : Nat) (x : Int) (r : Nat) :=
  let d := x.natAbs.log2+1-p
  let n := x.natAbs
  n ≤ r || ((n-r) >>> d) != ((n+r) >>> d) || (n-r).log2 != (n+r).log2

def inspect (p : Nat) : IO Unit := do
  let g := p+384
  let c := encode g center
  let input := fun b => Point.mk (quant b 0 c.x) (quant b 0 c.y)
  let a := input p
  let padded := input (p+64)
  let f := encode p center
  let mut rows : Array Stats := Array.replicate 4 {}
  let mut w := zero
  let mut r := 0
  let mut x := zero
  let mut slope := zero
  let mut winners := #[0,0,0]
  let mut fail := #[0,0,0,0]
  let mut nr := fail
  let mut longest := fail
  let mut run := fail
  let mut firstInput := 0
  let radii := (Array.range 4).map fun h =>
    let k := (p+31)/32-h
    4*k*((1 <<< 32)-1)*((1 <<< (32*k))-1)
  for i in [1:period+1] do
    r := grow w r g
    w := update g c w
    if r ≥ (1 <<< g) || size w > (4 <<< g) then throw (IO.userError "witness too wide")
    let y := step p g rows[0]!.z a false
    let q := step p g rows[1]!.z a true
    let t := step (p+64) g rows[2]!.z padded true
    let win := if closer y q w r then 0 else if closer q y w r then 1 else 2
    winners := winners.set! win (winners[win]!+1)
    if firstInput == 0 && y != q then firstInput := i
    let re := x.x*x.x-x.y*x.y+(f.x <<< p)
    let im := 2*x.x*x.y+(f.y <<< p)
    let dr := 2*(x.x*slope.x-x.y*slope.y)+(1 <<< (2*p))
    let di := 2*(x.x*slope.y+x.y*slope.x)
    for h in [:4] do
      let b := radii[h]!
      let danger := risk p re b || risk p im b
      if danger then fail := fail.set! h (fail[h]!+1)
      let any := danger || risk p dr (2*b) || risk p di (2*b)
      if any then nr := nr.set! h (nr[h]!+1)
      run := run.set! h (if any then run[h]!+1 else 0)
      longest := longest.set! h (max longest[h]! run[h]!)
    slope := ⟨dr >>> p,di >>> p⟩
    x := ⟨re >>> p,im >>> p⟩
    for next in [y,q,t,Point.mk (x.x <<< (g-p)) (x.y <<< (g-p))], j in [:4] do
      rows := rows.set! j (see rows[j]! next w r g i)
  IO.println s!"bits={p} steps={period} witness={bin g r} firstSplit={firstInput} closer[fused,split,unclear]={winners}"
  for name in ["normalized","staged","staged+64","fixed"], s in rows do
    IO.println s!"{name} first={s.first} worstBin={bin g s.peak} endBin={bin g s.last} relativeUpperExponent={s.relative} escape={s.escape}"
  IO.println s!"possibleRepairs guard=0..3 orbit={fail} orbitAndSlope={nr} longestBurst={longest}"
  (← IO.getStdout).flush

end Trajectory

def main : IO Unit := do
  for p in [256,267,512,1024,4096,8094,8192] do Trajectory.inspect p
