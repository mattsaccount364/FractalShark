import FractalSharkProofs.ReferenceOrbit.GPU.Research.PartialTransforms

/-! Independent finite-field convolution checks. Small radix-two field
lets every spectrum cut run against a schoolbook product. Reconstruction
uses the known *time* suffix and no unobserved spectral values. -/

namespace Truncated

abbrev Row := Array Nat

-- 3 has order 256 in F_257. Tests below check each requested order.
def twiddle (n j : Nat) := 3^((256/n*j)%256)%257

def make (n : Nat) (f : Nat → Nat) : Row := (Array.range n).map f

def forward : Nat → Nat → Row → Row
  | 0,k,x => x.extract 0 k
  | s+1,k,x =>
    if k == 0 then #[] else
    let m := 2^s
    let a := make m fun i => (x[i]!+x[m+i]!)%257
    let b := make m fun i => ((x[i]!+257-x[m+i]!)*twiddle (2*m) i)%257
    forward s (min m k) a ++ forward s (k-m) b

-- At each child, entries of known before spectrum.size are poison.
-- In particular, there is no oracle for the missing output prefix.
def inverse : Nat → Row → Row → Row
  | 0,p,known => if p.isEmpty then known else p
  | s+1,p,known =>
    if p.isEmpty then known else
    let m := 2^s
    let k := p.size
    let sums := inverse s (p.extract 0 m)
      (make m fun j => if j < k then 999 else (known[j]!+known[m+j]!)%257)
    if k ≤ m then
      make (2*m) fun j => if j < k then (sums[j]!+257-known[m+j]!)%257 else known[j]!
    else
      let raw := make m fun j =>
        if m+j < k then 999 else
        ((sums[j]!+514-2*known[m+j]!)*twiddle (2*m) j)%257
      let diff := inverse s (p.extract m k) raw
      make (2*m) fun j =>
        let t := diff[j%m]!*twiddle (2*m) (2*m-j%m)%257
        -- 129 is the inverse of two in F_257.
        (sums[j%m]!+(if j < m then t else 257-t))*129%257

def run : IO Unit := do
  let mut cuts := 0
  let mut products := 0
  for s in [:9] do
    let n := 2^s
    if n > 1 && twiddle n (n/2) != 256 then throw (IO.userError "order")
    let x := make n fun i => (i^3 + 3*i + 5)%257
    for k in [:n+1] do
      let partialRow := forward s k x
      let known := make n fun j => if j < k then 999 else x[j]!
      if partialRow.size != k || inverse s partialRow known != x then
        throw (IO.userError s!"inverse {s}/{k}")
      cuts := cuts+1
    if s > 6 then continue
    for a in [1:n+1] do
      for b in [1:n+2-a] do
        let k := a+b-1
        if k ≤ n/2 then continue
        let y := make n fun i => if i < a then x[i]! else 0
        let z := make n fun i => if i < b then (19*i+33)%257 else 0
        let f := forward s k y
        let g := forward s k z
        let result := inverse s (make k fun i => f[i]!*g[i]!%257)
          (make n fun i => if i < k then 999 else 0)
        for j in [:n] do
          let expected := (List.range (j+1)).foldl (fun v i => v+y[i]!*z[j-i]!) 0
          if result[j]! != expected%257 then throw (IO.userError s!"product {s}/{a}/{b}")
        products := products+1
  IO.println s!"checked {cuts} inverse cuts with nonzero suffixes and {products} linear products"

end Truncated

def main : IO Unit := Truncated.run
