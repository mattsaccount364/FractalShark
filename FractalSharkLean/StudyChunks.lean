import FractalSharkProofs.ReferenceOrbit.GPU.Research.View
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Published

/-! Check FS_REFERENCE_RECORD control archives for CudaReference_ExactSchedules.
These are the full-width oracles compared with fast schedules by the
native runner. The independent path below uses no FFT or carry code.
It checks the primary orbit, the NR first derivative, published HDR32
samples, rendering shadow derivative, terminal decisions and the
Newton HDR32 second derivative.
-/
open FractalSharkProofs.ReferenceOrbit.GPU
open FractalSharkProofs.ReferenceOrbit.GPU.Research
namespace ChunkReplay

structure D where
  m : Int
  e : Int
  deriving BEq, Inhabited

def u32 (b : ByteArray) (i : Nat) : Nat :=
  b[i]!.toNat + (b[i+1]!.toNat <<< 8) + (b[i+2]!.toNat <<< 16) + (b[i+3]!.toNat <<< 24)

def exponent (b : ByteArray) (i : Nat) : Int :=
  let u := u32 b i
  if u < 2^31 then u else (u:Int)-2^32

def read (b : ByteArray) (k n : Nat) : IO D := do
  if k+5+4*n > b.size || b[k+4]! > 1 then throw (IO.userError "invalid limb record")
  let mut x := 0
  for i in [:n] do x := (x <<< 32) + u32 b (k+5+4*(n-i-1))
  if x == 0 then
    -- The primary GPU format has a separate zero exponent sentinel.
    if exponent b k != -100000000 || b[k+4]! != 0 then throw (IO.userError "noncanonical zero")
    return ⟨0,0⟩
  if x != 0 && x.log2+1 != 32*n then throw (IO.userError "unnormalized")
  return ⟨if b[k+4]! == 1 then -(x:Int) else x,exponent b k⟩

def crop (bits : Nat) (x : D) : D :=
  let shift := Int.ofNat (x.m.natAbs.log2+1)-bits
  let v := if shift < 0 then x.m.natAbs <<< shift.natAbs else x.m.natAbs >>> shift.toNat
  if x.m == 0 then ⟨0,0⟩ else ⟨if x.m < 0 then -(v:Int) else v,x.e+shift⟩

def add (x y : D) : D :=
  let e := min x.e y.e
  ⟨(x.m <<< (x.e-e).toNat)+(y.m <<< (y.e-e).toNat),e⟩

def prod (x y : D) : D := ⟨x.m*y.m,x.e+y.e⟩
def neg (x : D) : D := ⟨-x.m,x.e⟩
def twice (x : D) : D := ⟨x.m,x.e+1⟩

-- View 5 coordinates are both in (-1,-1/2). Lose fractional
-- magnitude bits only once, when the active window is read.
def input (x : ℚ) (p : Nat) : D := ⟨-((x.num.natAbs <<< p)/x.den : Nat),-(p:Int)⟩

def finite (b : ByteArray) (i : Nat) : Bool :=
  (u32 b (i+4) / 2^23) % 256 != 255

-- Exact dyadics with a nearest-even binary32 significand and a separate
-- HDR exponent. Normalizing after each operation is value-preserving
-- here. An exponent gap above 120 cannot affect a rounded sum.
def round24 (x : D) : D :=
  if x.m == 0 then ⟨0,0⟩ else
  let d := x.m.natAbs.log2+1-24
  if d == 0 then crop 24 x else
  let high := x.m.natAbs >>> d
  let low := x.m.natAbs % (1 <<< d)
  let halfway := 1 <<< (d-1)
  let v := high + if low > halfway || (low == halfway && high%2 == 1) then 1 else 0
  crop 24 ⟨if x.m < 0 then -(v:Int) else v,x.e+d⟩

def plus (x y : D) : D :=
  if x.m == 0 then y else if y.m == 0 then x else
  if x.e-y.e > 120 then x else if y.e-x.e > 120 then y else round24 (add x y)

-- Both comparisons in the probe have nonnegative operands, each
-- normalized to 24 bits unless zero.
def lt (x y : D) : Bool :=
  if x.m == 0 then y.m != 0 else if y.m == 0 then false
  else x.e < y.e || (x.e == y.e && x.m < y.m)

def hdr : Trace.ShadowArithmetic D :=
  ⟨plus,fun x y => plus x (neg y),fun x y => round24 (prod x y),
   fun x => ⟨x.m.natAbs,x.e⟩,id,fun x y => if lt x y then y else x,lt,fun x y => lt y x,
   crop 24 ⟨1,0⟩,crop 24 ⟨2,0⟩,crop 24 ⟨256,0⟩⟩

-- NewtonDetail::UpdateD2 reads the pre-step state. Preserve the
-- separate roundings in 2 * (d² + z * d2), including both cross terms.
def updateD2 (x y u v : D) (d2 : D × D) : D × D :=
  let project := fun z => round24 (crop 64 z)
  let mul := fun a b => round24 (prod a b)
  let double := fun a => mul hdr.two a
  let r := project x
  let t := project y
  let f := project u
  let g := project v
  let dr := plus (mul f f) (neg (mul g g))
  let di := double (mul f g)
  let zr := plus (mul r d2.1) (neg (mul t d2.2))
  let zi := plus (mul r d2.2) (mul t d2.1)
  (double (plus dr zr),double (plus di zi))

def readHdr (b : ByteArray) (i : Nat) : D :=
  let raw := u32 b (i+4)
  let field : Nat := raw / 2^23 % 256
  let m : Nat := raw%2^23 + if field == 0 then 0 else 2^23
  crop 24 ⟨if raw ≥ 2^31 then -(m:Int) else m,exponent b i + (max 1 field:Int)-150⟩

-- ToNormalizedHDRFloat takes the top 64 bits, rounds this unsigned
-- integer to nearest-even binary32, then rescales and restores the sign.
def output (x : D) (bits : Nat) (b : ByteArray) (i : Nat) : Bool :=
  let hi := x.m.natAbs >>> (bits-64)
  let m := hi >>> 40
  let l := hi % 2^40
  let r := m + if l > 2^39 || (l == 2^39 && m%2 == 1) then 1 else 0
  let overflow := r == 2^24
  let exp := x.e + (bits:Int) - 1 + overflow.toNat
  let raw := (if x.m < 0 then 2^31 else 0) + 127*2^23 + (if overflow then 0 else r-2^23)
  if x.m == 0 then u32 b (i+4) == 0 else exponent b i == exp && u32 b (i+4) == raw

def verify (b : ByteArray) (nr : Bool) (active limit : Nat) : IO Unit := do
  if b.size < 16 then throw (IO.userError "short header")
  let storage := u32 b 0
  unless Schedule.capacity active == some storage && u32 b 4 == active && u32 b 8 == limit &&
      u32 b 12 == 0 && limit > 0 && limit ≤ View.period do throw (IO.userError "request")
  let p := 32*active
  let bits := 32*storage
  let stride := 5+4*storage
  let a := input View.center.x p
  let d := input View.center.y p
  let mut x := if nr then D.mk 0 0 else crop bits a
  let mut y := if nr then D.mk 0 0 else crop bits d
  let mut u := D.mk 0 0
  let mut v := D.mk 0 0
  let c := (round24 (crop 64 a),round24 (crop 64 d))
  let mut derivative := (if nr then D.mk 0 0 else hdr.one,D.mk 0 0)
  let mut i := 16
  let mut done := 0
  let mut chunks := 0
  let mut wide := 0
  while done < limit do
    let n := min (limit-done) (if done == 0 then 1 else if done == 1 then 7 else 1024)
    let size := 12+(if nr then 4 else 2)*stride+16+(if nr then 0 else n*16)
    if i+size > b.size then throw (IO.userError "truncated chunk")
    let status := u32 b i
    let terminal := !nr && done+n == View.period
    if status != (if terminal then 2 else 1) || u32 b (i+4) != n || u32 b (i+8) != 0 then
      throw (IO.userError s!"invalid status or chunk length at {done}")
    let shadow := i+12+2*stride
    if !finite b shadow || !finite b (shadow+8) then throw (IO.userError "nonfinite shadow")
    for j in [:n] do
      if !nr then
        if !output x bits b (shadow+16+j*16) || !output y bits b (shadow+24+j*16) then
          throw (IO.userError s!"published sample {done+j+1}")
        let z := (round24 (crop 64 x),round24 (crop 64 y))
        -- 1.4324005845884091f * 2^-148 in CompareOrbit.
        let (action,next) := Trace.shadowStep hdr ⟨12015847,-171⟩ z derivative c true
        let expected := if terminal && j+1 == n then Trace.Decision.nearReturn else .advance
        if action != expected then throw (IO.userError s!"shadow decision {done+j+1}")
        derivative := next
      if terminal && j+1 == n then break
      let r := crop p x
      let t := crop p y
      if nr then
        derivative := updateD2 x y u v derivative
        let f := crop p u
        let g := crop p v
        u := crop bits (add (twice (add (prod r f) (neg (prod t g)))) ⟨1,0⟩)
        v := crop bits (twice (add (prod r g) (prod t f)))
      else
        let gap := if r.m == 0 || t.m == 0 then 0 else (r.e-t.e).natAbs
        let space : Production.Space := {storage,limbs := active,gap,maxStage := (2*storage).log2+3}
        let some plan := Production.current space | throw (IO.userError "modeled planner")
        if plan.width != 16 then wide := wide+1
      x := crop bits (add (add (prod r r) (neg (prod t t))) a)
      y := crop bits (add (twice (prod r t)) d)
    done := done+n
    if x != (← read b (i+12) storage) || y != (← read b (i+12+stride) storage) then
      throw (IO.userError s!"orbit state {done}")
    if nr then
      if u != (← read b (shadow+16) storage) || v != (← read b (shadow+16+stride) storage) then
        throw (IO.userError s!"derivative state {done}")
    if derivative != (readHdr b shadow,readHdr b (shadow+8)) then
      throw (IO.userError s!"shadow derivative {done}")
    chunks := chunks+1
    i := i+size
  if i != b.size then throw (IO.userError "trailing chunk")
  IO.println s!"nr={nr} storage={storage} active={active} samples={done} chunks={chunks} modeledWide={wide}"
  (← IO.getStdout).flush

end ChunkReplay

def main (args : List String) : IO Unit := do
  let (modes,request) := match args with
    | "--render" :: tail => ([false],tail)
    | "--newton" :: tail => ([true],tail)
    | _ => ([false,true],args)
  let [dir,a,n] := request | throw (IO.userError "expected archive directory, active limbs and length")
  let some active := a.toNat? | throw (IO.userError "limbs")
  let some limit := n.toNat? | throw (IO.userError "length")
  for nr in modes do
    let label := if nr then "nr" else "render"
    let b ← IO.FS.readBinFile s!"{dir}/{label}-{active}-{limit}.bin"
    ChunkReplay.verify b nr active limit
