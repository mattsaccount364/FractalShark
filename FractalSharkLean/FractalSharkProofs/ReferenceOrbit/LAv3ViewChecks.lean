module

public import FractalSharkProofs.ReferenceOrbit.LAv3Comparison
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! LA-only two-return comparisons. All numerators below share the same
binary denominator except the original decimal viewport coordinates.
The finite scan is a regression check, separate from the real theorems. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Views

structure View where
  id : Nat
  den : Int
  lx : Int
  ly : Int
  ux : Int
  uy : Int

-- Exact concatenated decimal literals in GetViewPreset, padded to 120 places.
def view5 : View :=
  ⟨5, 10^120,
   -548205748070475708458212567546733029376699278637323932787860368510369107357663992406257053055723741951365216836802745000,
   -577570838903603842805108982201850558675551730113738529364698265412779545002113555345006591372870167386914495276370477000,
   -548205748070475708458212567546733029376699270608440974861029300679622892004126590193193065891870627722769935443412950000,
   -577570838903603842805108982201850558675551726802772104952059640378694274662197291893029522164691495936927144187595881000⟩
def view26 : View :=
  ⟨26, 10^120,
   -160526109343819888919830183319738315263462462792401809911933162274415058217964800000000000000000000000000000000000000000,
   -1037616767084875731043652452075011878717204406363659116578730306577073971695717000000000000000000000000000000000000000000,
   -160526109343819883895922099103357035941744198448885637742573529671755560574773200000000000000000000000000000000000000000,
   -1037616767084875726019744367858630599395486142020142944409370673974414474052526000000000000000000000000000000000000000000⟩
def view28 : View :=
  ⟨28, 10^120,
   -548205748070475708458212567546733029376699274992873250744030267841361461586134375963340094995669990000000000000000000000,
   -577570838903603842805108982201850558675551728540456652901762785052469290257397380780127026471805410000000000000000000000,
   -548205748070475708458212567546733029376699274992857562225732920627685687057020959437928380571030990000000000000000000000,
   -577570838903603842805108982201850558675551728540450116019138890380104384203600123894538812128205820000000000000000000000⟩

def unit : Int := 2^384

structure Point where
  x : Int
  y : Int

def Point.cheb (z : Point) : Int := max |z.x| |z.y|
def Point.sq (z : Point) := z.x*z.x + z.y*z.y
def Point.upper (z : Point) : Int := (Nat.sqrt z.sq.toNat : Int) + 1
def Point.add (z w : Point) : Point := ⟨z.x+w.x,z.y+w.y⟩
def Point.mul (z w : Point) : Point :=
  ⟨(z.x*w.x-z.y*w.y)/unit,(z.x*w.y+z.y*w.x)/unit⟩
def Point.twice (z : Point) := z.add z

def anchor (v : View) : Point :=
  ⟨(v.ux+v.lx)*unit/(2*v.den),(v.uy+v.ly)*unit/(2*v.den)⟩

def offset (v : View) (i j : Int) : Point :=
  ⟨i*(v.ux-v.lx)*unit/(8*v.den),j*(v.uy-v.ly)*unit/(8*v.den)⟩

def up (n : Int) := (n+unit-1)/unit
def power (n : Int) : Int :=
  if n ≤ 1 then n else 2^((n-1).toNat.log2+1)

-- A fine row is seeded after its first nonlinear update.
structure Fine where
  a : Point := ⟨unit,0⟩
  b : Point := ⟨unit,0⟩
  p : Int := unit
  c : Int := unit

def restrictGate (prev z b : Int) : Int :=
  if b = 0 then prev else min prev (z*unit/(2^24*b))

def Fine.extend (w : Fine) (z : Point) : Fine :=
  ⟨z.twice.mul w.a, (z.twice.mul w.b).add ⟨unit,0⟩,
   restrictGate w.p z.cheb w.a.cheb,restrictGate w.c z.cheb w.b.cheb⟩

structure Weights where
  f : Int
  g : Int
  u : Int
  v : Int

def Weights.join (l r : Weights) : Weights :=
  ⟨max l.f r.f,max l.g r.g,max l.u r.u,max l.v r.v⟩

/-- Eight ulps per step cover midpoint quantization, orbit and affine
coefficient truncation for the dyadic model with inputs below one. -/
def Weights.next (w : Weights) (h a b : Int) : Weights :=
  ⟨up (h*w.f)+8,up (h*w.g),up (h*w.u+2*a*a),up (h*w.v+2*b*b)⟩

structure Scan where
  left : Fine := {}
  right : Fine := {}
  junction : Point := ⟨0,0⟩
  peak : Weights
  last : Weights
  margin : Bool := true

def half := 16045

def scan (v : View) (bits split stop : Nat) : Scan := Id.run do
  let c := anchor v
  let P := power (2*(offset v 4 4).upper)
  let R := unit / 2^bits
  let guardWeight := (R*unit*unit + P*P-1)/(P*P)
  let mut peak : Weights := ⟨0,unit,guardWeight,guardWeight⟩
  let mut last : Weights := ⟨8,4*unit+R,0,0⟩
  let mut z := c
  let mut all : Fine := {}
  let mut left : Fine := {}
  let mut right : Fine := {}
  let mut junction := z
  let mut safe := true
  for k in [1:stop] do
    peak := peak.join last
    let a := all.a.upper
    let b := all.b.upper
    let m := z.upper + up ((a+b)*P)
    safe := safe && decide (m+R < 2*unit)
    last := last.next (2*m+R) a b
    if k == split then
      junction := z
      left := all
    if k > split then right := right.extend z
    all := all.extend z
    z := (z.mul z).add c
  safe := safe && decide (z.upper+up ((all.a.upper+all.b.upper)*P)+R < 2*unit)
  return ⟨left,right,junction,peak.join last,last,safe⟩

def Scan.coarse (s : Scan) : Int :=
  let first := s.left.extend s.junction
  let b := (s.junction.twice.mul s.left.b).cheb
  if b = 0 then first.c else min first.c (s.right.p*unit/b)

def finePass (s : Scan) (o : Point) : Bool :=
  let d := s.left.b.mul o
  let z := s.junction.add d
  let reset := z.cheb < d.cheb
  let prepared := if reset then z.mul z else d.mul (s.junction.twice.add d)
  let w := if reset then s.left else s.right
  decide (o.cheb < s.left.c ∧ o.cheb < w.c ∧ prepared.cheb < w.p ∧ 0 < s.left.p)

-- Positive integers on this grid have exponent at least -384.
-- 32766 is the largest usable exponent after reserving the top word.
def Weights.representable (w : Weights) : Bool :=
  [w.f,w.g,w.u,w.v].all fun a => decide (0 ≤ a ∧ power a ≤ 2^(32766+384))

-- Return accepted counts, peak exponents and minimum whole bits of
-- available fixed and incoming headroom over the complete nonzero grid.
-- A log value of -999 in these fixtures denotes nonpositive slack.
def compareRows (v : View) (bits : Nat) : Nat × Nat × Nat × Bool × Int × Int × Int × Int := Id.run do
  let s := scan v bits half (2*half)
  let mut old := 0
  let mut fine := 0
  let mut newCount := 0
  let mut slack := unit
  for i in [:8] do
    for j in [:8] do
      let o := offset v ((i:Int)-4) (4-(j:Int))
      if o.cheb == 0 then continue
      if o.cheb < s.coarse then old := old+1
      if finePass s o then fine := fine+1
      let used := power s.peak.f + up (power s.peak.v * up o.sq)
      let free := unit / 2^bits - used
      slack := min slack free
      if free ≥ 0 && s.margin && s.peak.representable && s.last.representable then newCount := newCount+1
  let log (a : Int) : Int := if a ≤ 0 then -999 else (a.toNat.log2:Int)-384
  return (old,fine,newCount,s.margin,log (power s.peak.v),log (power s.last.v),
    log slack,log (slack*unit / power s.peak.g))

/-- Kernel checks on the original decimal extents, independent of grid
quantization. Reserve half the budget for all terms other than V q². -/
def fits (v : View) (bits weight : Nat) : Bool :=
  decide (2^(bits+weight+1)*((v.ux-v.lx)^2+(v.uy-v.ly)^2) ≤ 4*v.den^2)

def exceeds (v : View) (bits weight : Nat) : Bool :=
  decide (64*v.den^2 < 2^(bits+weight)*min ((v.ux-v.lx)^2) ((v.uy-v.ly)^2))

theorem view5_grid : fits view5 24 268 ∧ fits view5 48 244 ∧ exceeds view5 80 229 := by
  decide +kernel
theorem view26_grid : fits view26 24 88 ∧ fits view26 48 64 ∧ exceeds view26 80 57 := by
  decide +kernel
theorem view28_grid : fits view28 24 306 ∧ fits view28 48 282 ∧ fits view28 80 250 := by
  decide +kernel

/-- Lift the exact decimal test to the real row theorem. The supplied
certificate must cover the row and meet the audited weight bounds.
The half-diagonal condition is on squared Euclidean distance. -/
theorem preset_sound (v : View) {bits weight : Nat} (ok : fits v bits weight)
    (den : 0 < (v.den : ℝ)) (d : RowData) {y : ℕ → ℂ} {target output : ℂ}
    {q budget : ℝ} (cost : (2:ℝ)^bits * budget = 1)
    (corner : 4*(v.den : ℝ)^2*q^2 ≤
      ((v.ux : ℝ)-v.lx)^2 + ((v.uy : ℝ)-v.ly)^2)
    (h : d.Contract y target output 0 q) (start : y 0 = 0)
    (hf : d.maximum.f ≤ budget/2) (hv : d.maximum.v ≤ 2^weight)
    (hr : budget ≤ d.R) :
    (∀ k ≤ d.length, ‖y k-orbit target k‖ ≤ budget) ∧
    ‖output-orbit target d.length‖ ≤ budget := by
  unfold fits at ok
  have hh : (2:ℝ)^(bits+weight+1)*(((v.ux : ℝ)-v.lx)^2+((v.uy : ℝ)-v.ly)^2)
      ≤ 4*(v.den : ℝ)^2 := by exact_mod_cast of_decide_eq_true ok
  have hb := (mul_le_mul_of_nonneg_left corner
    (by positivity : 0 ≤ (2:ℝ)^(bits+weight+1))).trans hh
  have hq : (2:ℝ)^weight*q^2 ≤ budget/2 := by
    apply le_of_mul_le_mul_left _ (by positivity : 0 < 8*(v.den : ℝ)^2*(2:ℝ)^bits)
    rw [pow_succ,pow_add] at hb
    linarith only [hb,congrArg (fun u : ℝ => 4*(v.den : ℝ)^2*u) cost]
  have accept : d.maximum.eval 0 0 q ≤ budget := by
    unfold Form.eval
    linarith only [hf,(mul_le_mul_of_nonneg_right hv (sq_nonneg q)).trans hq]
  have hin : ‖y 0-orbit target 0‖ ≤ 0 := by simp [start,orbit]
  obtain ⟨mid,he,hend⟩ := d.sound h hin accept hr
  simpa using And.intro mid (he.trans hend)

-- Expanding capture, with the native threshold and the worst grid norm.
theorem expansion : (6755399441055743:ℚ)*2^142 < 2^201 ∧
    (2:ℚ)^253 * (1/2^139)^2 + 1/2^46 ≤ 1/2^24 ∧ 16*4 < (65:Nat) := by
  decide +kernel

-- Compute the short witness also in the kernel, without square roots.
-- At -2 the two affine coefficients are real integers. After update
-- one, H ≤ 5 whenever both input caps are 2^-138 for this span.
def expandingBounds : Nat → Int × Int × Int × Bool
  | 0 => (1,1,0,true)
  | k+1 =>
    let (a,b,v,ok) := expandingBounds k
    let m := if k = 0 then -4 else 4
    let w := 5*v + 2*b*b
    (m*a,m*b+1,w,ok && decide (|a|+|b| ≤ 2^136 ∧ w ≤ 2^253))

theorem expansion_prefixes : (expandingBounds 64).2.2.2 = true := by
  decide +kernel

-- Keep the long scan executable. No native-decide axiom enters the library.
-- Tuple order: coarse v2, two fine v2, coarse v3, bailout margin,
-- peak V, endpoint V, fixed slack and incoming slack (floor log2).
def expected : List (List (Nat × Nat × Nat × Bool × Int × Int × Int × Int)) :=
  [[(0,63,63,true,268,240,-25,-175),(0,63,63,true,244,229,-49,-154),
    (0,63,0,true,229,229,-999,-999)],
   [(63,63,63,true,88,52,-25,-41),(63,63,63,true,64,52,-49,-65),
    (63,63,0,true,57,52,-999,-999)],
   [(0,63,63,true,306,240,-25,-175),(0,63,63,true,282,229,-49,-154),
    (0,63,63,true,250,229,-81,-160)]]

#eval show IO Unit from do
  let observed := [view5,view26,view28].map fun v => [24,48,80].map (compareRows v)
  unless observed == expected do throw (IO.userError s!"LA v3 view mismatch {repr observed}")
  let expanding : View := ⟨0,2^140,-2*2^140-1,-1,-2*2^140+1,1⟩
  let s := scan expanding 24 64 65
  -- At c = -2 even the first candidate fails the physical margin.
  unless !s.margin && power s.peak.v ≤ unit*2^253 && power s.peak.f ≤ unit/2^46 do
    throw (IO.userError "expanding certificate exceeded its bounds")

-- A budget that admits the zero-input state can reject an incoming error.
example : (Form.mk 0 4 0 0).eval 0 0 0 ≤ 1 ∧
    1 < (Form.mk 0 4 0 0).eval (1/2) 0 0 := by norm_num [Form.eval]
example : ¬ (guard 1 1 1).eval 0 2 0 ≤ 1 := by norm_num [guard,Form.eval]
example : decode 0 = some 0 ∧ decode 65535 = none := by
  exact ⟨by simp [decode],disabled⟩

#print axioms preset_sound
#print axioms packed_sound
#print axioms affine_contract
#print axioms walk_sound
#print axioms zero_junction
#print axioms rounded_defect
#print axioms expansion_prefixes
#print axioms view28_grid

end FractalSharkProofs.ReferenceOrbit.LAv3.Views
