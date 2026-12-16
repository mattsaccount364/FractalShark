import FractalSharkProofs.ReferenceOrbit.GPU.Research.OperandPlan
import Std.Data.HashMap

/-! lake env lean --run StudyWindows.lean [archive-dir]
The optional input is FractalSharkTest's orbit-*.bin and matching timing
file. HDR32 publication captures rounded components, never native Newton
derivatives. The latter are reconstructed proxies for schedule sensitivity. -/
open FractalSharkProofs.ReferenceOrbit.GPU
open Research Research.OperandPlan

namespace WindowStudy

def frame (s n d : Nat) (x y u v : Exponent) : Frame :=
  { storage := s, limbs := n, derivative := d, x, y, dx := u, dy := v
    cx := some (-(32*(n:Int))), cy := some (-(32*(n:Int)))
    one := if d == 0 then none else some (1-32*(n:Int)) }

def baseline (a : Frame) : Outcome :=
  let ref := trial a 16 false
  if a.derivative != 0 || 2*a.storage ≤ Production.singleBlockLimit then ref else
  let signed := Production.balancedBucket a.storage
  let w := if signed then 25 else Research.Packing.width (2*a.storage)
  let minimum := 2*a.storage
  let wideTrial := trial a w signed
  if (!signed && minimum > Research.Packing.limit w) || minimum ≥ 4*a.limbs-1 ||
      2*digits a.limbs w signed-1 > minimum then ref
  else match wideTrial with
    | .ok t _ => if t == minimum.log2 then wideTrial else ref
    | _ => ref

-- At most one width is required per allocation for each proposal family.
-- Wider signed cases can approach the half-prime cliff, so the full trial
-- is still mandatory for each frame.
def wide (s : Nat) (nr signed : Bool) : Nat :=
  let m := if nr then 2*s else s
  let w := (Production.candidate m).getD 16
  if signed then w+1 else w

def stage (x : Outcome) := match x with | .ok s _ => s | _ => 0

-- Use the same minimum-length guard for speculative variants of
-- the two-way pipeline. The independent Newton schedule keeps its
-- previous matrix threshold.
def eligible (s : Nat) (nr : Bool) :=
  if nr then decide (s > 512) else decide (2*s > Production.singleBlockLimit)

def stress : IO Unit := do
  for h in [1,2,4,8] do
    for x in [:(2*h)^4] do
      let a := Products.packDigits (2*h) 4 x
      let b := RadixWindow.recode h 0 a
      if b.length != 5 || Products.decode (2*h) b != x || b.any (·.natAbs > h) then
        throw (IO.userError "recoding")
  for s in [512,1024,2048] do
    let a := frame s (3*s/4) 0 (some 0) (some 0) none none
    let expected := if 2*s ≤ Production.singleBlockLimit then trial a 16 false else trial a 25 true
    if baseline a != expected then throw (IO.userError "single-block boundary")
  let f := frame 16384 11892 11892 (some (-10)) (some (-85)) (some (-3)) (some (-13))
  let g := {f with x := none,y := none}
  let a := {f with cx := some 0,cy := some 0,one := some 0}
  if trial g 16 false != .linear 16386 ||
      trial {a with valid := fun _ => false} 24 true != .missing ||
      trial {a with maxStage := 14} 24 true != .coefficients ||
      trial {a with maxStage := 15,cx := some 5000000} 24 true != .limbs ||
      stage (trial a 24 true) != 15 ||
      stage (trial {a with dy := some (-60000)} 24 true) ≤ 15 then
    throw (IO.userError "planner control")
  IO.println "exhaustive recoding and independent derivative alignment controls passed"

def sweep : IO Unit := do
  -- Monotone zero-gap bands. Explicitly test the last admitted active
  -- limb and first rejected neighbor. Compare against each native path.
  for nr in [false,true] do
    let mut all := 0
    let mut wins := 0
    for s in Schedule.supported do
      let w := wide s nr true
      let mut count := 0
      let mut edge := 0
      let half := s/2
      for i in [half+1:s+1] do
        let a := frame s i (if nr then i else 0) (some 0) (some 0)
          (if nr then some 0 else none) (if nr then some 0 else none)
        let b := baseline a
        let t := trial a w true
        if stage b == 0 then throw (IO.userError "missing native plan")
        if stage t == (2*s).log2 && eligible s nr then
          if edge != 0 && edge+1 != i then throw (IO.userError "disjoint band")
          edge := i
        if stage (choose b t) < stage b && eligible s nr then count := count+1
      all := all+half
      wins := wins+count
      IO.println s!"nr={nr} storage={s} signed=B{w} edge={edge} shorter={count}"
    if all != 524160 then throw (IO.userError "missing widths")
    IO.println s!"nr={nr} total={all} signedShorter={wins}"

-- Signed little-endian int64. Mantissas are bit_cast<uint32_t> into
-- nonnegative int64 slots. The HDR exponent may be an extreme zero sentinel.
def word (data : ByteArray) (i : Nat) : Int := Id.run do
  let mut x : Nat := 0
  for j in [:8] do x := x+((data[8*i+j]!.toNat) <<< (8*j))
  return if x < 2^63 then (x:Int) else (x:Int)-2^64

structure Scalar where
  m : Int
  e : Int
  deriving Inhabited

def get (data : ByteArray) (i : Nat) : IO Scalar := do
  let e := word data i
  let b := word data (i+1)
  let m := b.natAbs
  let field : Nat := (m / 8388608) % 256
  if b < 0 || m ≥ 2^32 || field == 255 then throw (IO.userError "bad HDR")
  let mag : Nat := m % 8388608 + (if field > 0 then 8388608 else 0)
  let v := Int.ofNat mag
  return ⟨if m ≥ 2^31 then -v else v, e+Int.ofNat (max 1 field)-150⟩

def align (a : Scalar) (e : Int) :=
  if a.m == 0 then 0 else if e ≥ a.e then a.m >>> (e-a.e).toNat
  else a.m <<< (a.e-e).toNat

def exponent (a : Scalar) : Exponent :=
  if a.m == 0 then none else some (a.e+a.m.natAbs.log2)

-- Keep at most width bits per component of the tangent. Products use
-- the published orbit. This is an exponent proxy only, never a root test.
def add (a b : Scalar) (width : Nat) : Scalar :=
  if a.m == 0 then b else if b.m == 0 then a else
  let top := max (a.e+a.m.natAbs.log2) (b.e+b.m.natAbs.log2)
  let e := top-(width:Int)+1
  ⟨align a e + align b e,e⟩

def mul (a b : Scalar) : Scalar := ⟨a.m*b.m,a.e+b.e+1⟩

def derive (x y u v : Scalar) (width : Nat) :=
  let t := mul y v
  (add (add (mul x u) ⟨-t.m,t.e⟩ width) ⟨1,0⟩ width,
   add (mul x v) (mul y u) width)

abbrev Key := Exponent × Exponent × Exponent × Exponent

def shift (x : Exponent) (bits : Nat) := x.map fun e => e+1-(bits:Int)

def file (dir : System.FilePath) (id limit width : Nat) : IO Unit := do
  let name := s!"orbit-{id}-{limit}"
  let data ← IO.FS.readBinFile (dir / (name++".bin"))
  let some line := (← IO.FS.lines (dir / (name++".txt")))[0]? | throw (IO.userError "timings")
  let some [i,l,bits,automatic,_,period,entries,_] :=
    (line.trimAscii.toString.splitOn " ").mapM String.toNat? | throw (IO.userError "fields")
  if i != id || l != limit || data.size != 16+32*entries || entries < 2 ||
      word data 0 != period || word data 1 != entries then throw (IO.userError "header")
  let mut hist : Std.HashMap Key Nat := {}
  let mut peak := 0
  let mut over := 0
  let mut u : Scalar := ⟨0,0⟩
  let mut v := u
  for j in [:entries-1] do
    let x ← get data (2+4*j)
    let y ← get data (4+4*j)
    let key := (exponent x,exponent y,exponent u,exponent v)
    if let (some a,some b,_,_) := key then
      let gap := (a-b).natAbs
      peak := max peak gap
      if gap > 128 then over := over+1
    hist := hist.insert key (hist.getD key 0+1)
    let (p,q) := derive x y u v width
    u := p
    v := q
  IO.println s!"view={id} gapMax={peak} over128={over} publishedFrames={entries-1}"
  let cx := exponent (← get data 6)
  let cy := exponent (← get data 8)
  let widths : List Nat := [max 129 ((bits+31)/32)] ++ (if id == 5 then [10000] else [])
  for n in widths.eraseDups do
    let some s := Schedule.capacity n | throw (IO.userError "width")
    let derivatives : List Nat := [0,n,n/2]
    for d in derivatives do
      let mut totals := Array.replicate 7 0
      let mut work := 0
      let mut saved := 0
      let w := wide s (d != 0) true
      for ((x,y,r,t),k) in hist.toList do
        let a := frame s n d (shift x (32*n)) (shift y (32*n))
          (if d == 0 then none else shift r (32*d)) (if d == 0 then none else shift t (32*d))
        let a := {a with cx := shift cx (32*n),cy := shift cy (32*n)}
        let old := baseline a
        let b := trial a w true
        let idx := match old,b with
          | .linear _,_ | .zero,_ => 0
          | .ok st _,.ok nt _ => if nt < st && eligible s (d != 0) then 1 else 2
          | .ok ..,.range => 3
          | .ok ..,_ => 4
          | _,_ => 5
        totals := totals.set! idx (totals[idx]!+k)
        if stage old > 0 then
          work := work+k*Schedule.work (d != 0) (stage old)
          if idx == 1 then saved := saved+k*(Schedule.work (d != 0) (stage old)-
            Schedule.work (d != 0) (stage b))
          let unsigned := trial a (w-1) false
          if stage (choose old unsigned) < stage old && eligible s (d != 0) then
            totals := totals.set! 6 (totals[6]!+k)
      if (totals.toList.take 6).sum != entries-1 then throw (IO.userError "accounting")
      IO.println s!"view={id} auto={automatic} precision={bits} tangentProxy={width} n={n} d={d} B{w} frames={entries-1} bins={hist.size} [linear,short,tieOrLong,range,resources,invalidBase,unsignedShort]={totals} savedButterfliesBP={10000*saved/(max 1 work)}"
    (← IO.getStdout).flush

end WindowStudy

def main (args : List String) : IO Unit := do
  WindowStudy.stress
  match args with
  | [] => WindowStudy.sweep
  | [dir,"30"] => WindowStudy.file dir 30 700000 128
  | [dir] =>
    for (i,n) in [(5,20000),(14,1024),(32,8192),(33,8192),(34,8192),(30,700000)] do
      for w in [64,128] do WindowStudy.file dir i n w
  | _ => throw (IO.userError "expected one capture directory or no arguments")
