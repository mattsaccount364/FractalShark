import FractalSharkProofs.ReferenceOrbit.GPU.Research.ReducedProduct

/-! Exact arithmetic stress, deliberately independent of GPU availability.
The grid experiments include every prefix of View 5. A derivative along
this trajectory is not a converged periodic root. -/
open FractalSharkProofs.ReferenceOrbit.GPU.Research
namespace ShortStudy
open View

-- 4097 = 17 * 241, so a field-only inverse would be insufficient.
def small : FermatProduct.Plan :=
  ⟨12,2,3,4,by decide,by decide,by intro i hi j hj; norm_num; omega⟩

def ringControls : IO Unit := do
  for seed in [:16] do
    let a := fun (i : Nat) => (Int.ofNat ((seed*5+i*7)%21))-10
    let b := fun (i : Nat) => (Int.ofNat ((seed*17+i*2)%21))-10
    let c := fun (i : Nat) => (Int.ofNat ((seed*7+i*i)%19))-9
    let d := fun (i : Nat) => (Int.ofNat ((seed*3+i*11)%17))-8
    for (u,v) in [((1:Int),(-1:Int)),(2,0),(2,-2),(2,2)] do
      let lhs := FermatProduct.packed small.n 23 (FermatProduct.recover small u v 10 a b c d)
      let fast := FermatProduct.packed small.n 23 (FermatButterfly.fast small u v 10 a b c d)
      if fast != lhs then throw (IO.userError "butterfly disagreement")
      let f := FermatProduct.packed small.size 23
      if lhs != u*f a*f b + v*f c*f d then throw (IO.userError "signed shift inversion")
  -- Hitting either end of an ambiguous residue interval must not be
  -- resolved by a preferred sign. A common retained value *can* be used.
  let mut exact := 0
  let mut unresolved := 0
  for lo in [:21] do
    for length in [:18] do
      for q in [1:11] do
        for cut in [(1:Int),4,13] do
          let l := (lo : Int)-10
          let h := l+length
          for r in [:q] do
            let vals := ((List.range (length+1)).map (fun i => l+Int.ofNat i)).filter (·%q == (r:Int))
            let ans := BoundedLift.recover l h r q cut
            let oracle := vals.head?.bind fun v =>
              if vals.all (·/cut == v/cut) then some (v/cut) else none
            if ans != oracle then throw (IO.userError "residual lift")
            if ans.isSome then exact := exact+1 else unresolved := unresolved+1
  IO.println s!"composite=4097 channels=64 lifted={exact} unresolvedOrEmpty={unresolved}"

def stress : IO Unit := do
  let mut count := 0
  let mut retry := 0
  for x in [:63] do
    for y in [:63] do
      let a : Int := (x:Int)-31
      let b : Int := (y:Int)-31
      for k in [:4] do
        for cut in [1,4,8,16] do
          let hit := ShortProduct.decideHigh cut (ShortProduct.band 1 k a b)
          if hit.getD ((a*b) >>> cut) != (a*b) >>> cut then throw (IO.userError "rounding")
          count := count+1
          if hit.isNone then retry := retry+1
  if retry == 0 || retry == count then throw (IO.userError "missing controls")
  IO.println s!"signedProducts={count} repairs={retry}"

def run (bits k guard : Nat) : IO Unit := do
  let b := (bits-guard)/2^k
  if b == 0 then throw (IO.userError "invalid decomposition")
  let mut z := zero
  let mut d := zero
  let mut esc := 0
  let mut near := 0
  let threshold : Int := ⌊2*radius*scale bits⌋
  let mut zeroTailMisses := 0
  let mut missZ := 0
  let mut missD := 0
  let mut missBoth := 0
  let mut altZ := 0
  let mut altD := 0
  let mut altJoint := 0
  let mut excess := 0
  let c := encode bits center
  for i in [1:period+1] do
    let oz := ShortProduct.orbit bits b k c z
    let od := ShortProduct.slope bits b k z d
    let nz := update bits c z
    let nd := deriv bits z d
    if oz.getD nz != nz || od.getD nd != nd then throw (IO.userError s!"divergence {i}")
    let rz := ReducedProduct.decidePoint bits (ReducedProduct.squareBand b k z) c
    let rd := ReducedProduct.decidePoint bits (ReducedProduct.slopeBand b k z d) ⟨scale bits,0⟩
    if rz.getD nz != nz || rd.getD nd != nd then throw (IO.userError s!"shared divergence {i}")
    if rz.isNone then altZ := altZ+1
    if rd.isNone then altD := altD+1
    if rz.isNone || rd.isNone then altJoint := altJoint+1
    if oz.isNone then missZ := missZ+1
    if od.isNone then missD := missD+1
    if oz.isNone || od.isNone then missBoth := missBoth+1
    -- The native enum distinguishes a return test from an escape.
    -- Evaluate the two tests in the same order as the reference model.
    if near == 0 && esc == 0 then
      if (size nz : Int)*scale bits < threshold*(size nd : Int) then near := i
      else if square ⟨nz.x+c.x,nz.y+c.y⟩ > 256*(scale bits)^2 then esc := i
    -- At the first two steps the broad, non-divisibility-aware bound is
    -- pessimistic for the zero state and for products by the unit slope.
    if i ≤ 2 then
      let naive := fun (x y : Int) =>
        let h := ShortProduct.head b k x y
        (⟨h,h+ShortProduct.error b k⟩ : ShortProduct.Interval)
      let probe := fun (a : ShortProduct.Interval) => (ShortProduct.decideHigh bits a).isNone
      if probe (ShortProduct.minus (naive z.x z.x) (naive z.y z.y)) ||
          probe (ShortProduct.twice (ShortProduct.minus (naive z.x d.x) (naive z.y d.y))) ||
          probe (ShortProduct.twice (ShortProduct.plus (naive z.x d.y) (naive z.y d.x))) then
        zeroTailMisses := zeroTailMisses+1
    excess := max excess ((size nd).log2+1-bits)
    z := nz
    d := nd
  IO.println s!"view5 bits={bits} depth={k} guard={bits-b*2^k} returnAt={near} escape={esc} unsharpenedStart={zeroTailMisses} dExtra={excess} steps={period} repairRender={missZ} repairDerivative={missD} repairJoint={missBoth} reducedZ/D/Joint={altZ}/{altD}/{altJoint}"
  (← IO.getStdout).flush

end ShortStudy

def main (args : List String) : IO Unit := do
  if args != [] && args != ["--wide"] then throw (IO.userError "optional --wide")
  ShortStudy.ringControls
  ShortStudy.stress
  for bits in [256,320,512] do
    for g in [0,8,16,32] do
      ShortStudy.run bits 3 g
  if args == ["--wide"] then
    for bits in [1024,4096,8192] do
      for k in [2,4] do
        ShortStudy.run bits k 32
