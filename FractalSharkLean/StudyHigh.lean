import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnFinish
import FractalSharkProofs.ReferenceOrbit.GPU.Research.CutBudget
import FractalSharkProofs.ReferenceOrbit.GPU.Research.EndpointCopy
import FractalSharkProofs.ReferenceOrbit.GPU.Research.RootTrace
import FractalSharkProofs.ReferenceOrbit.LAv3Viewport

/-! Reconstruct full storage-width floating-point steps on the CPU.
Inputs are preset coordinates and recorded Newton requests. Output
comparisons never supply data to the arithmetic or to the guard. -/
open FractalSharkProofs.ReferenceOrbit
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open AlignedHigh OutputGuard
open NativeWord (Word pack top)
open PrecisionEstimate (Parameter)

namespace HighStudy

-- Convert a general rational to signed, normalized leading bits.
def encode (bits : Nat) (x : ℚ) : Word :=
  if x == 0 then NativeWord.zero else
    let s := bits+x.den.log2+2
    let u := (x.num.natAbs <<< s)/x.den
    pack bits (-(s:Int)) (if x < 0 then -(u:Int) else u)

def input (bits : Nat) (c : Parameter) : Pair := ⟨encode bits c.x,encode bits c.y⟩

-- Bit-exact nearest-even conversion of the two-word unsigned head
-- of ToNormalizedHDRFloat. The denominator is the power of two 2^63.
def hdr (bits : Nat) (x : Word) : Int × Nat := Id.run do
  if x.mag == 0 then return (-268435456,0)
  let window := (top (bits-64) x).mag
  let sig := EndpointCopy.rounded window
  let exp := x.exp+bits-1
  let sign := if x.neg then 2^31 else 0
  if sig == 2^24 then return (exp+1,sign+127*2^23)
  return (exp,sign+126*2^23+sig)

def u64 (b : ByteArray) (i : Nat) : Nat := Id.run do
  let mut w := 0
  for j in [:8] do w := w+((b[8*i+j]!.toNat) <<< (8*j))
  return w

def sample (b : ByteArray) (i : Nat) : Int × Nat :=
  let e := u64 b i
  ((if e < 2^63 then (e:Int) else (e:Int)-2^64),u64 b (i+1))

def center : IO Parameter := do
  let b ← LAv3.Viewport.preset 5
  return ⟨(b[0]!+b[2]!)/2,(b[1]!+b[3]!)/2⟩

-- Width beyond two active operands required by the fused constant.
-- Multiplication by zero cannot widen a line through its left shift.
def pad (bits : Nat) (nr : Bool) (t : Task) : Nat :=
  let z := View.size t.z != 0
  let d := z && View.size t.d != 0
  let room := fun (live : Bool) (l : Line) =>
    max (if live then l.shift else 0) (l.addend.natAbs.log2+1-2*bits)
  max (max (room z t.re) (room z t.im))
    (if nr then max (room d t.slopeRe) (room d t.slopeIm) else 0)

def renderer (file : String) : IO Unit := do
  let b ← IO.FS.readBinFile file
  let n := View.period+1
  if b.size != (2+4*n)*8 || u64 b 0 != n || u64 b 1 != n then
    throw (IO.userError "published sample dimensions")
  let width := 32*129
  let c := input width (← center)
  let mut v : Values := (empty,empty)
  let mut miss := 0
  let mut extra := 0
  for i in [:n] do
    let x := hdr width v.1.x
    let y := hdr width v.1.y
    let u := sample b (2+i*4)
    let w := sample b (4+i*4)
    if (x,y) != (u,w) then
      if miss < 3 then IO.println s!"sample={i} model={x},{y} native={u},{w}"
      miss := miss+1
    if i+1 < n then
      let t := prepare v.1 v.2 c NativeWord.zero
      extra := max extra (pad width false t)
      v := keep (32*127) (full false (32*256) t)
  IO.println s!"render samples={n} mismatches={miss}"
  if miss != 0 then throw (IO.userError "render head mismatch")
  IO.println s!"align {View.period} 0 0 129 {extra}"
  (← IO.getStdout).flush

def agreement (bits : Nat) (x : Word) (y : ℚ) : Nat := Id.run do
  if y == 0 || x.mag == 0 then return if y == 0 && x.mag == 0 then bits else 0
  let b := encode bits y
  if x.exp != b.exp || x.neg != b.neg then return 0
  let diff := x.mag ^^^ b.mag
  return if diff == 0 then bits else bits-(diff.log2+1)

def endpoint (p : RootTrace.Pass) (period goal index : Nat) : IO Unit := do
  let some storage := Schedule.capacity ((p.bits+31)/32) | throw (IO.userError "storage")
  let bits := 32*p.active
  let c := input bits p.c
  let one := pack bits 0 1
  let mut result : Values := (empty,empty)
  let mut extra := 0
  for _ in [:period] do
    let v := keep (32*(storage-p.active)) result
    let t := prepare v.1 v.2 c one
    extra := max extra (pad bits true t)
    result := full true (32*storage) t
  let components := [(result.1.x,p.z.x),(result.1.y,p.z.y),(result.2.x,p.d.x),(result.2.y,p.d.y)]
  let same := fun off => components.all (fun (x,y) => EndpointCopy.asMpf ((goal+128+63)/64+off) x == y)
  let heads := components.map (fun (x,y) => agreement (32*storage) x y)
  IO.println s!"endpoint p={period} goal={goal} active={p.active} heads={heads} copies={[0,1,2].map same}"
  if !same 1 then throw (IO.userError "recorded Newton endpoint differs from the copy model")
  IO.println s!"align {period} {goal} {index} {p.active} {extra}"
  (← IO.getStdout).flush

def cases := [(43,512),(256,4096),(1024,8192),(16045,512),(16045,8192)]

def audit (dir pub : String) : IO Unit := do
  renderer (pub++"/orbit-5-20000.bin")
  for (period,goal) in cases do
    let rows ← RootTrace.readPasses s!"{dir}/gpu-{period}-{goal}.passes" period goal 64
    for p in rows, i in [:rows.size] do endpoint p period goal i
  IO.println "end align"

-- Deliberately force cancellation, opposite signs, exact zero, a carry
-- into the next binade, and ambiguous retained values. A repair has to
-- recover all four components, even if only one interval was ambiguous.
def stress : IO Unit := do
  let mut oneHits := 0
  let mut oneMisses := 0
  let mut hits := 0
  let mut misses := 0
  for x in [0:41] do
    for y in [0:35] do
      for f in [Formula.ordinary,.reduced] do
        for w in [3,6,11] do
          let x := (x:Int)-20
          let y := (y:Int)-17
          let l : Line := ⟨-12,1, -2*(x*x-y*y)+y⟩
          let t : Task := ⟨⟨x,y⟩,⟨x+y,x-y⟩,l,⟨-11,0,0⟩,⟨-12,2,4096⟩,⟨-4,0,0⟩⟩
          let c : Cut := ⟨2,1,f⟩
          let exact := full true w t
          for cap in [1,8,32] do
            match EndpointSpan.once cap true w c t with
            | some v =>
              if v != exact then throw (IO.userError "unsafe single scan")
              oneHits := oneHits+1
            | none => oneMisses := oneMisses+1
          match attempt true w c t with
          | none =>
            misses := misses+1
            if repaired true w c t != exact then throw (IO.userError "repair")
          | some v =>
            hits := hits+1
            if v != exact then throw (IO.userError "unsafe head")
  if hits == 0 || misses == 0 || oneHits == 0 || oneMisses == 0 then
    throw (IO.userError "missing branch")
  IO.println s!"adversarial joint hits={hits} repairs={misses} single={oneHits}/{oneMisses}"

/-- An exact full step is always computed in the audit. Failure counts
    are joint per iteration, and do not depend on the acceptance path. -/
def panel (p : Parameter) (period active storage w goal index : Nat) (nr : Bool)
    (window : Nat) : IO Unit := do
  let test := if window == 0 then attempt nr else EndpointSpan.once window nr
  let bits := 32*active
  let inc := input bits p
  let one := pack bits 0 1
  let mut v : Values := (empty,empty)
  let configs := [Formula.ordinary,.reduced].flatMap (fun f =>
    [16,32,64].map (fun g => (f,g,CutBudget.plan active active g w f)))
  let mut hits := Array.replicate configs.length 0
  let mut interior := Array.replicate configs.length 0
  let mut dependent := Array.replicate configs.length 0
  let mut raw := Array.replicate configs.length 0
  let mut rawChecks := 0
  let mut gap := 0
  let mut nonzero := 0
  for i in [:period] do
    let t := prepare v.1 v.2 inc one
    let exact := full nr (32*storage) t
    v := keep (32*(storage-active)) exact
    gap := max gap (max (View.size t.z).log2 (View.size t.d).log2 + 1 - bits)
    -- Full probes at the chunk boundary, including the terminal endpoint.
    let publish := (i+1)%1024 == 0 || i+1 == period
    if publish then rawChecks := rawChecks+1
    for (f,g,c) in configs, j in [:configs.length] do
      if i == 0 then continue
      if publish then
        let cut := CutBudget.plan active storage g w f
        if let some u := test (32*storage) cut t then
          if u != exact then throw (IO.userError s!"bad raw step at {i}")
          raw := raw.modify j (·+1)
      if let some u := test bits c t then
        if u != v then throw (IO.userError s!"bad active step at {i}")
        hits := hits.modify j (·+1)
        if !publish then interior := interior.modify j (·+1)
        -- Even the unmodified two-endpoint test failed here. This is a
        -- lower bound on avoided repairs for either checker.
        if nr && f == .reduced && axis t.z t.d &&
            (trial bits t.slopeRe t.slopeIm (rawSlope c t.z t.d)).isNone then
          dependent := dependent.modify j (·+1)
    if i > 0 then nonzero := nonzero+1
  for (f,g,c) in configs, j in [:configs.length] do
    let fullSkip := (CutBudget.plan active storage g w f).skip*w
    let flag := if f == .reduced then 1 else 0
    let miss := nonzero-rawChecks-interior[j]!
    IO.println s!"cut {nr.toNat} {period} {goal} {index} {active} {storage} {gap} {w} {flag} {g} {c.skip*w} {fullSkip} {nonzero-hits[j]!} {dependent[j]!} {miss} {rawChecks-raw[j]!} {rawChecks}"
  (← IO.getStdout).flush

def sweep (dir : String) (w window : Nat) : IO Unit := do
  if w == 0 || w > 32 then throw (IO.userError "tile width in words")
  stress
  if window != 0 then IO.println s!"window {window}"
  IO.println "cut nr period goal pass active storage gap tile reduced guard omit fullOmit allMiss saved interiorMiss rawMiss rawCount"
  panel (← center) View.period 129 256 w 0 0 false window
  -- Later passes can differ in their cancellation even at fixed width.
  for (period,goal) in cases do
    let rows ← RootTrace.readPasses s!"{dir}/gpu-{period}-{goal}.passes" period goal 64
    for p in rows, index in [:rows.size] do
      let some storage := Schedule.capacity ((p.bits+31)/32) | throw (IO.userError "storage")
      panel p.c period p.active storage w goal index true window
  if window == 0 then IO.println s!"complete {w}" else IO.println s!"complete {w} {window}"

-- Exercise the same signed two-word threshold over its full incoming
-- range, including every possible transition for extreme column sums.
def carryStress : IO Unit := do
  let mut seen := 0
  let b := GPU.FusedCarry.base
  for m in [0,1,2,131,262,524288,2^20] do
    let v := WideCarry.cap m
    let h := WideCarry.limit m
    let values := [0,1,-1,b-1,1-b,v,-v,h,-h].filter (fun a => |a| ≤ h)
    for x in values do
      for y in values do
        let cut := WideCarry.cut m x y
        let f := WideCarry.transfer m x y
        for c in [-v,-v+1,0,v-1,v,cut-1,cut,cut+1] do
          if |c| > v then continue
          let out := f.apply c
          if out != (x+c+b*y)/(b*b) || |out| > v || |x+c| ≥ 2^95 then
            throw (IO.userError "carry boundary")
          seen := seen+1
  IO.println s!"carry thresholds={seen}"

-- Construct the doubled, three-product difference in the reduced
-- derivative. This is the largest multiplicity in the column bound.
-- Destructive cancellation and a negative addend exercise the low bits
-- below the product exponent as well as the upper signed column.
def columnStress : IO Unit := do
  carryStress
  let mut tests := 0
  let mut hits := 0
  let mut fails := 0
  for m in [1,2,3,8,9,17,33,131,180,262] do
    let big : Int := 2^(32*m)
    for w in [1,8] do
      let maxCut := (m-1)/w
      for k in [0,maxCut/2,maxCut].eraseDups do
        let c := SignedStream.cut w k
        let x := 1-big
        let y := big-3
        let a := big/4
        let b := 5-big
        let u := big/2-1
        let v := 3-big/2
        let mid := fun i j => EndpointSpan.mul c i j
        let row := EndpointSpan.twice
          (EndpointSpan.minus c (EndpointSpan.minus c (mid x y) (mid a b)) (mid u v))
        let mul := SignedStream.product w k m
        let first := SignedStream.sub (mul x y) (mul a b) (SignedStream.units w k a b)
        let next := SignedStream.sub first (mul u v) (SignedStream.units w k u v)
        let tape := SignedStream.add next next
        let units := 2*(SignedStream.units w k x y+SignedStream.units w k a b+SignedStream.units w k u v)
        let exact := 2*(x*y-a*b-u*v)
        if units != row.units || tape.bias > units || units > 6*m ||
            TileStream.terms w m k m != HeadTiles.products m m w k then
          throw (IO.userError "head accounting")
        for shift in [0,1,31,32,33,63,74] do
          for offset in [-1,-big*2^shift+1,-exact*2^shift-1] do
            let line : Line := ⟨-91,shift,offset⟩
            let q := 2*m+1
            let xs := ColumnFinish.fused w k q line tape
            if xs.any (fun x => |x| > WideCarry.limit m) ||
                ColumnFinish.restore line (ColumnFinish.total m xs) != join line row.low then
              throw (IO.userError "signed carry or alignment")
            let bits := 32*m
            let trial := ColumnFinish.guarded w k m q 32 bits units tape line
            if trial != EndpointSpan.check 32 bits c line row then
              throw (IO.userError "guard refinement")
            if let some word := trial then
              if word != pack bits line.e (join line exact) then throw (IO.userError "unsafe stream")
              hits := hits+1
            else fails := fails+1
            tests := tests+1
    IO.println s!"columns m={m} cumulative={tests} hits={hits} repairs={fails}"
    (← IO.getStdout).flush
  if hits == 0 || fails == 0 then throw (IO.userError "missing column branch")

end HighStudy

def main (args : List String) : IO Unit := do
  match args with
  | ["--columns"] => HighStudy.columnStress
  | ["--audit",dir,pub] => HighStudy.audit dir pub
  | ["--sweep",dir,tile] =>
    let some w := tile.toNat? | throw (IO.userError "tile")
    HighStudy.sweep dir w 0
  | ["--window",dir,tile,look] =>
    let some w := tile.toNat? | throw (IO.userError "tile")
    let some bits := look.toNat? | throw (IO.userError "discarded bits")
    if bits == 0 || bits > 32 then throw (IO.userError "expected 1 to 32 guard bits")
    HighStudy.sweep dir w bits
  | _ => throw (IO.userError "expected --columns, --audit nrPassDir publishedDir, --sweep nrPassDir tileWords or --window nrPassDir tileWords discardedBits")
