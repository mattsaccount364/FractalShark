module

public import FractalSharkProofs.ReferenceOrbit.LAv3ATDyadic

/-! View 28 arithmetic replay. One integer unit is 2^(-640). An
intermediate scalar product is on the doubled grid until after rounding.
No floating-point arithmetic from the machine running Lean is used. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ATReplay
open ATDyadic

def grid : Nat := 640
def scale : Nat := 1 <<< grid
def steps : Nat := 16045

structure Z where
  x : Int
  y : Int
  -- Propagate any failed exact rescaling to the output. A comparison
  -- must reject that run before reporting bits on the finite grid.
  exactGrid : Bool
  deriving BEq, Inhabited, Repr

def point (x y : Int) : Z := ⟨x,y,true⟩

def fromProduct (x y : Int) (ok : Bool) : Z :=
  let a := x >>> grid
  let b := y >>> grid
  ⟨a,b,ok && a <<< grid == x && b <<< grid == y⟩

def Z.mag (p : Z) := max p.x.natAbs p.y.natAbs
def Z.sub (p q : Z) : Z := ⟨p.x-q.x,p.y-q.y,p.exactGrid && q.exactGrid⟩
def Z.twice (p : Z) : Z := ⟨2*p.x,2*p.y,p.exactGrid⟩
def Z.map (p : Z) (f : Int → Int) : Z := ⟨f p.x,f p.y,p.exactGrid⟩
def Z.sq (p : Z) := p.x.natAbs^2 + p.y.natAbs^2
def one : Z := point scale 0

-- The View 28 decimal endpoints are exact integers times -10^(-98).
-- Use the midpoint, with a separate uncertainty budget for the camera.
def center : Z :=
  let mid (a b : Nat) : Int := -Int.ofNat (even ((a+b)*scale) (2*10^98))
  let left :=
    54820574807047570845821256754673302937669927499287325074403026784136146158613437596334009499566999
  let right :=
    54820574807047570845821256754673302937669927499285756222573292062768568705702095943792838057103099
  let bottom :=
    57757083890360384280510898220185055867555172854045665290176278505246929025739738078012702647180541
  let top :=
    57757083890360384280510898220185055867555172854045011601913889038010438420360012389453881212820582
  point (mid left right) (mid bottom top)

def advance (c z : Z) : Z :=
  point (c.x + roundShift (z.x*z.x-z.y*z.y) grid)
    (c.y + roundShift (2*z.x*z.y) grid)

inductive Source where
  | truncate
  | window
  | nearest (width : Nat)
  deriving Repr, BEq

def chop (width : Nat) (x : Int) : Int :=
  let shift := x.natAbs.log2 + 1 - width
  signed (x < 0) ((x.natAbs >>> shift) <<< shift)

def project : Source → Int → Int
  | .truncate => chop 53
  | .window => fun x => precision 53 (chop 64 x)
  | .nearest w => precision w

/-- At most the omitted tail of an even midpoint needs examination. -/
def inspect (x : Int) : Bool :=
  let bits := x.natAbs.log2+1
  bits > 64 && ((x.natAbs >>> (bits-64)) % 4096 == 1024)

def repaired (x : Int) : Int :=
  let t := chop 64 x
  if inspect x && x != t then
    project .window x + signed (x < 0) (1 <<< (x.natAbs.log2+1-53))
  else project .window x

-- The integer radius is rounded outward. Its unit is the same as the
-- coordinates. The common input perturbation plus arithmetic errors
-- at any one step are assumed at most 2^-300 in Euclidean norm.
def inputAllowance : Nat := 1 <<< (grid-300)
def nextRadius (z : Z) (r : Nat) : Nat :=
  let upper := z.sq.sqrt + 1
  ((r*(2*upper+r) + scale-1) >>> grid) + inputAllowance + 1

structure Orbit where
  zs : Array Z
  maxRadius : Nat
  tailReads : Nat
  windowMisses : Nat
  roundedUp : Nat
  minBits : Nat
  deriving Inhabited

/-- Verify both component endpoints for each monotone projection.
The pass checks the interior term at every step, including z_N, but
uses only z_1 through z_(N-1) in the two derivative products. -/
def orbit : Except String Orbit := do
  let mut z := point 0 0
  let mut zs := #[z]
  let mut r := 0
  let mut biggest := 0
  let mut small := grid
  let mut reads := 0
  let mut misses := 0
  let mut up := 0
  for i in [1:steps+1] do
    let u := z.sq.sqrt + 1
    unless z.sq < u^2 do throw "norm bound"
    r := nextRadius z r
    z := advance center z
    biggest := max biggest r
    for x in [z.x,z.y] do
      small := min small (x.natAbs.log2 + 1)
      for mode in [Source.truncate,.window,.nearest 53,.nearest 64] do
        let lo := project mode (x-r)
        let hi := project mode (x+r)
        unless lo == hi && lo == project mode x do throw s!"projection straddle at {i}"
      let n := precision 53 x
      unless repaired x == n do throw s!"incorrect sticky repair at {i}"
      if inspect x then reads := reads+1
      if project .window x != n then misses := misses+1
      if chop 53 x != n then up := up+1
    zs := zs.push z
  return ⟨zs,biggest,reads,misses,up,small⟩

-- A scalar product or a sum may round before the next operation.
-- With one terminal rounding per component the two exact products
-- are first combined at double grid width.
inductive Products where
  | split
  | combined
  deriving Repr, BEq

structure Arithmetic where
  width : Nat
  products : Products
  deriving Repr

def Arithmetic.mul (p : Arithmetic) (a b : Z) : Z :=
  let term := match p.products with
    | .split => precision p.width
    | .combined => id
  let re := precision p.width (term (a.x*b.x) - term (a.y*b.y))
  let im := precision p.width (term (a.x*b.y) + term (a.y*b.x))
  fromProduct re im (a.exactGrid && b.exactGrid)

def Arithmetic.add (p : Arithmetic) (a b : Z) : Z :=
  ⟨precision p.width (a.x+b.x),precision p.width (a.y+b.y),a.exactGrid && b.exactGrid⟩

-- The reciprocal first forms a rounded norm squared. Compute the
-- correctly rounded scalar reciprocal by dividing on its output grid.
def Arithmetic.inverse (p : Arithmetic) (a : Z) : Z :=
  let rn := precision p.width
  let d := (rn (rn (a.x*a.x) + rn (a.y*a.y))).natAbs
  let k := 3*grid - d.log2 - p.width
  let inv : Int := Int.ofNat (even (1 <<< (3*grid-k)) d <<< k)
  fromProduct (rn (a.x*inv)) (rn (-a.y*inv)) (a.exactGrid && d > 0 && d.log2+p.width ≤ 3*grid)

structure Row where
  a : Z
  b : Z
  deriving BEq, Repr, Inhabited

def seed : Row := ⟨one,one⟩

def step (p : Arithmetic) (l : Row) (z : Z) : Row :=
  ⟨p.mul z.twice l.a, p.add (p.mul z.twice l.b) one⟩

def join (p : Arithmetic) (l : Row) (z : Z) (r : Row) : Row :=
  ⟨p.mul (p.mul z.twice l.a) r.a, p.add (p.mul (p.mul z.twice l.b) r.a) r.b⟩

def serial (p : Arithmetic) (zs : Array Z) (start stop : Nat) : Row := Id.run do
  let mut ab := seed
  for i in [start+1:stop] do ab := step p ab zs[i]!
  return ab

structure Frame where
  a : Z
  ref : Z
  coeff : Z
  inv : Z
  deriving BEq, Repr, Inhabited

def frame (p : Arithmetic) (ab : Row) (c : Z) : Frame :=
  ⟨ab.a,p.mul c ab.a,p.mul ab.a ab.b,p.inverse ab.a⟩

def Frame.parts (f : Frame) := #[f.a,f.ref,f.coeff,f.inv]
def Frame.map (f : Frame) (g : Int → Int) : Frame :=
  ⟨f.a.map g,f.ref.map g,f.coeff.map g,f.inv.map g⟩

def controlZ (c : ATCases.Cell) : Z :=
  point (c.re <<< (grid+c.reShift : Int).toNat) (c.im <<< (grid+c.imShift : Int).toNat)

def checkControls (f : Frame) : Bool :=
  ATCases.controls.all fun c =>
    let z := if c.key == "RefC" then f.ref else if c.key == "CCoeff" then f.coeff else f.inv
    z.map (precision c.width) == controlZ c

-- The View 28 coordinates are in range of the fixed grid. Check the
-- remainder so an incomplete shift cannot masquerade as exact decoding.
def captured (pair : Bool) : Option Frame := do
  let readField (key : String) : Option Z := do
    let field ← ATCases.view28.find? (·.key == key)
    let readPart (c : ATCases.Component) : Option Int := do
      let x ← if pair then do pure ((← decode c.high) + (← decode c.low)) else decode c.source
      let k := (1074-grid : Int)-field.exponent
      guard (0 ≤ k && x % (1 <<< k.toNat) == 0)
      return x >>> k.toNat
    return point (← readPart (← field.parts[0]?)) (← readPart (← field.parts[1]?))
  return ⟨← readField "ZCoeff",← readField "RefC",← readField "CCoeff",← readField "InvZCoeff"⟩

/-- Largest b with 2^b * gap ≤ size. Equal dyadics are shown explicitly. -/
def relative (size gap : Nat) : String :=
  if gap == 0 then "exact"
  else if size < gap then "<0"
  else toString (size/gap).log2

def score (a b : Z) := relative a.mag (a.sub b).mag
def scores (a b : Frame) :=
  String.intercalate " " ((a.parts.zipWith score b.parts).toList)

end FractalSharkProofs.ReferenceOrbit.ATReplay
