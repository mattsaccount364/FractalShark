module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.FinalAcceptance
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Independent
import Mathlib.Data.Rat.Floor
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Integer intermediate state of NewtonCertificate::Scan. The denominator
is positive, so signed Int division agrees with MPIR fdiv, including for
negative products. The native 2^(bits-1) divisors are written with doubled
numerators to use the same denominator throughout. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.IntegerScan
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap Disk
abbrev G := FractalSharkProofs.DirectPrecision.ReturnMap.Grid

structure Pair where
  x : ℤ
  y : ℤ
  deriving Inhabited, BEq

structure State where
  z : Pair
  d : Pair
  e : ℤ
  r : ℤ
  t : ℤ
  deriving Inhabited, BEq

def unit (g : G) : ℕ := 2^g.fractionBits
def read (g : G) (n : ℤ) := (n : ℚ)/g.scale
def pair (g : G) (a : Pair) : Parameter := ⟨read g a.x,read g a.y⟩
def box (g : G) (a : State) : Disk.Box :=
  ⟨pair g a.z,pair g a.d,read g a.e,read g a.r,read g a.t⟩

def down (g : G) (a b : ℤ) := a / unit g + b
def up (g : G) (a b : ℤ) := -((-a) / unit g) + b

theorem scale (g : G) : (unit g : ℚ) = g.scale := by simp [unit,Grid.scale]

theorem floor (g : G) (a b : ℤ) :
    read g (down g a b) = g.down ((a:ℚ)/g.scale^2+read g b) := by
  have pos := g.scale_pos.ne'
  have h : ((a:ℚ)/g.scale^2+read g b)*g.scale = (a:ℚ)/unit g+b := by
    rw [scale,read]; field_simp
  rw [Grid.down,h,Int.floor_add_intCast,Rat.floor_intCast_div_natCast]
  rfl

theorem ceil (g : G) (a b : ℤ) :
    read g (up g a b) = g.up ((a:ℚ)/g.scale^2+read g b) := by
  have pos := g.scale_pos.ne'
  have h : ((a:ℚ)/g.scale^2+read g b)*g.scale = (a:ℚ)/unit g+b := by
    rw [scale,read]; field_simp
  rw [Grid.up,h,Int.ceil_add_intCast,Rat.ceil_intCast_div_natCast]
  rfl

-- ScaledNorm returns a short nonnegative significand. Restore its
-- shift exactly before the only upward division of the combined terms.
def upper (g : G) (keep : ℕ) (a : Pair) : ℤ :=
  let x := FinalAcceptance.magnitude g (pair g a).x
  let y := FinalAcceptance.magnitude g (pair g a).y
  let j := if keep = 0 then 0 else max x.log2 y.log2+1-keep
  Int.ofNat (Certified.upper (Certified.ceilDiv x (2^j)) (Certified.ceilDiv y (2^j))*2^j)

theorem magnitude (g : G) (n : ℤ) :
    FinalAcceptance.magnitude g (read g n) = n.natAbs := by
  have h := g.scale_pos
  rw [FinalAcceptance.magnitude,read,abs_div,abs_of_pos h,div_mul_cancel₀ _ h.ne',
    ← Int.cast_abs,Int.ceil_intCast]
  rw [← Int.natCast_natAbs,Int.toNat_natCast]

theorem norm (g : G) (keep : ℕ) (a : Pair) :
    (FinalAcceptance.scaled g keep).eval (pair g a) = read g (upper g keep a) := by
  simp [FinalAcceptance.scaled,upper,read]

def step (g : G) (keep : ℕ) (c : Pair) (radius : ℤ) (s : State) : State :=
  let x := s.z.x
  let y := s.z.y
  let u := 2*upper g keep s.z
  let v := upper g keep s.d
  ⟨⟨down g (x*x-y*y) c.x,down g (2*x*y) c.y⟩,
    ⟨down g (2*(x*s.d.x-y*s.d.y)) (unit g), down g (2*(x*s.d.y+y*s.d.x)) 0⟩,
    up g ((u+s.e)*s.e) 2,up g ((u+s.r)*s.r) (radius+2),
    up g (u*s.t+2*s.r*(v+s.t)) 2⟩

theorem step_eq (g : G) (keep : ℕ) (c : Pair) (radius : ℤ) (s : State) :
    box g (step g keep c radius s) =
      Certified.next g (FinalAcceptance.scaled g keep) (pair g c) (read g radius) (box g s) := by
  have pos := g.scale_pos.ne'
  simp only [box,step,Certified.next,advance,norm]
  simp only [pair,Grid.quantize,add,two,mul,one,ceil,floor,Grid.slack]
  unfold read
  push_cast
  rw [scale]
  congr 1
  all_goals first | apply congrArg (Grid.up g) | (congr 1 <;> apply congrArg (Grid.down g))
  all_goals field_simp
  all_goals ring

-- Restrict cancellation to the native polling positions. A rejection or
-- cancellation returns no state that could be accepted as an endpoint.
def scan (g : G) (keep : ℕ) (c : Pair) (radius : ℤ) (p : ℕ) (cancel : ℕ → Bool) :
    ℕ → ℕ → State → Option State
  | 0, _, s => some s
  | n+1,i,s =>
    if i%64 = 0 ∧ cancel i then none
    else if (box g s).r > 1 || (i > 0 && p%i == 0 && !separated (box g s)) then none
    else scan g keep c radius p cancel n (i+1) (step g keep c radius s)

theorem refinement (g : G) (keep : ℕ) (c : Pair) (radius : ℤ) (p : ℕ)
    (cancel : ℕ → Bool) (n i : ℕ) (s out : State)
    (ok : scan g keep c radius p cancel n i s = some out) :
    Certified.run g (FinalAcceptance.scaled g keep) (pair g c) (read g radius)
      p n i (box g s) = some (box g out) := by
  induction n generalizing s i with
  | zero => simp only [scan,Option.some.injEq] at ok; rw [ok,Certified.run]
  | succ n ih =>
    rw [scan] at ok
    split at ok
    · contradiction
    split at ok
    · contradiction
    next skip =>
      rw [Certified.run,ite_eq_right skip,← step_eq]
      exact ih _ _ ok

-- Integer comparison after the double-grid residual has been rounded
-- up. U is the residual norm, E the center error, H the displacement,
-- T the secant error, L the lower derivative, A the tolerance in units.
theorem residual (g : G) (U E H T L A : ℤ) :
    (U+E)*(unit g : ℤ)+H*T ≤ (L-T)*A ↔
    read g U+read g E+read g H*read g T ≤ (read g L-read g T)*read g A := by
  have pos := g.scale_pos
  rw [← Int.cast_le (R := ℚ)]
  push_cast
  rw [scale]
  unfold read
  field_simp

-- Uniqueness on the original search disk identifies even an incumbent
-- obtained by a completely different solver. A small recovered disk alone
-- does not establish this implication.
theorem identity {r : FinalAcceptance.Request} {c : Parameter} {ρ : ℚ} {b : Disk.Box}
    (pass : FinalAcceptance.Valid r c ρ b) (seed : dist c.value r.seed.value ≤ r.radius)
    (cover : 2*r.radius ≤ ρ)
    {z : ℂ} (target : dist z r.seed.value ≤ r.radius) (fixed : orbit z r.period = 0) :
    Period.LeastPeriod z r.period ∧ dist c.value z ≤ (r.ε : ℝ) := by
  obtain ⟨root,_,least,_,unique,both,_⟩ := pass
  have distC := (both c (by simp)).2.2
  -- The proposal also needs to be in the seed region. The construction
  -- checks this before admitting a wide disk.
  have twice : (2:ℝ)*r.radius ≤ ρ := by exact_mod_cast cover
  have hz : z ∈ Disk.ball c ρ := by
    apply Metric.mem_closedBall.mpr
    exact (dist_triangle z r.seed.value c.value).trans (by
      rw [dist_comm r.seed.value]
      linarith)
  rw [unique z hz fixed]
  exact ⟨least,distC⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.IntegerScan
