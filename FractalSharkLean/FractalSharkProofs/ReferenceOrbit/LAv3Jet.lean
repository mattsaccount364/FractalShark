module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.FrontierBridge
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Build a sparse quadratic LA row once and apply it many times. The
variables are u = delta*(2*z+delta) at Prepare and v = dc. The first
square is already included in u. Reapplying it would double charge it. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Jet
open GPU.Research.FrontierBridge

noncomputable def init : Row := ⟨1,1,0,0,0⟩

noncomputable def push (r : Row) (z : ℂ) : Row :=
  ⟨2*z*r.a,2*z*r.b+1,2*z*r.xx+r.a^2,2*z*r.xy+2*r.a*r.b,2*z*r.yy+r.b^2⟩

theorem local_rule (r : Row) (z : ℂ) :
    push r z = compose r ⟨2*z,1,1,0,0⟩ := by
  simp only [push,compose,Row.mk.injEq]
  repeat' constructor
  all_goals ring

noncomputable def evolve (u v : ℂ) (zs : List ℂ) : ℂ × ℂ :=
  zs.foldl (fun s z => (2*z*s.1+v,2*z*s.2+s.1^2)) (u+v,0)

theorem forward (zs : List ℂ) (r : Row) (u v : ℂ) :
    (lin (zs.foldl push r) u v,quad (zs.foldl push r) u v) =
      zs.foldl (fun s z => (2*z*s.1+v,2*z*s.2+s.1^2)) (lin r u v,quad r u v) := by
  induction zs generalizing r with
  | nil => rfl
  | cons z tail ih =>
    rw [List.foldl_cons,List.foldl_cons,ih,local_rule,(coefficients ..).1,(coefficients ..).2]
    simp [lin,quad]

theorem row (zs : List ℂ) (u v : ℂ) :
    (lin (zs.foldl push init) u v,quad (zs.foldl push init) u v) = evolve u v zs := by
  rw [forward]
  simp [evolve,lin,quad,init]

-- Five complex multiplies, without forming tiny u², uv and v² first.
noncomputable def horner (r : Row) (u v : ℂ) :=
  (r.a+r.xx*u+r.xy*v)*u + (r.b+r.yy*v)*v

theorem value (r : Row) (u v : ℂ) : horner r u v = lin r u v + quad r u v := by
  unfold horner lin quad
  ring

theorem expansion (zs : List ℂ) (u v : ℂ) :
    horner (zs.foldl push init) u v = (evolve u v zs).1+(evolve u v zs).2 := by
  rw [value,← row]

-- Sparse omission changes the row by its quadratic part. Treat all
-- storage, reference and evaluation rounding as a separate enclosure.
theorem omission (r : Row) (u v exact approx : ℂ) {loss rounding : ℝ}
    (l : ‖exact-horner r u v‖ ≤ loss) (e : ‖lin r u v-approx‖ ≤ rounding) :
    ‖exact-approx‖ ≤ loss + ‖quad r u v‖ + rounding := by
  have eq : exact-approx = (exact-horner r u v) + quad r u v + (lin r u v-approx) := by
    rw [value]; ring
  rw [eq]
  exact (norm_add_le _ _).trans (add_le_add
    ((norm_add_le _ _).trans (add_le_add l (le_refl _))) e)

-- Uniform signed significand truncation for sensitivity, never an
-- assertion about the native FMA sequence. Zero requested bits means
-- the untrimmed work grid.
def trim (bits : ℕ) (x : ℤ) :=
  let shift := if bits = 0 then 0 else x.natAbs.log2+1-bits
  let a := (x.natAbs >>> shift) * 2^shift
  if x < 0 then -(a : ℤ) else a

theorem trim_bound (bits : ℕ) (x : ℤ) :
    |x-trim bits x| < (2:ℤ)^(if bits = 0 then 0 else x.natAbs.log2+1-bits) := by
  let n := if bits = 0 then 0 else x.natAbs.log2+1-bits
  have h := Nat.mod_add_div x.natAbs (2^n)
  have lt := Nat.mod_lt x.natAbs (by positivity : 0 < (2:ℕ)^n)
  rw [Nat.mul_comm] at h
  change |x-trim bits x| < (2:ℤ)^n
  rw [show (2:ℤ)^n = ((2:ℕ)^n : ℕ) by norm_cast]
  let a := x.natAbs / 2^n * 2^n
  have small : a ≤ x.natAbs ∧ x.natAbs < a+2^n := by unfold a; omega
  have qeq : trim bits x = if x < 0 then -(a:ℤ) else a := by
    simp only [trim,Nat.shiftRight_eq_div_pow,a,n]
  rw [qeq, abs_lt]
  split <;> omega

-- The original coefficients and Prepare are common. Every marked
-- row adds three complex storage cells and each marked visit adds
-- three complex multiplies. Reducing replay is the only credit here.
theorem payback (common marked visits cell product avoided replay other : ℕ) :
    common + 3*marked*cell + 3*visits*product + other < common+avoided*replay ↔
    3*(marked*cell+visits*product)+other < avoided*replay := by
  rw [mul_add,← mul_assoc,← mul_assoc 3 visits]
  omega

-- Partial rows may keep only the most valuable monomials. A mask
-- applies to prepared variables, so x² here means u², not delta².
structure Mask where
  xx : Bool
  xy : Bool
  yy : Bool
  deriving BEq, Repr

def Mask.cells (m : Mask) := m.xx.toNat + m.xy.toNat + m.yy.toNat

noncomputable def filter (m : Mask) (r : Row) : Row :=
  {r with
    xx := if m.xx then r.xx else 0
    xy := if m.xy then r.xy else 0
    yy := if m.yy then r.yy else 0}

noncomputable def omitted (m : Mask) (r : Row) (u v : ℂ) :=
  (if m.xx then 0 else ‖r.xx‖ * ‖u‖^2) +
  (if m.xy then 0 else ‖r.xy‖ * ‖u‖ * ‖v‖) +
  (if m.yy then 0 else ‖r.yy‖ * ‖v‖^2)

theorem partial_row (m : Mask) (r : Row) (u v : ℂ) :
    ‖horner r u v - horner (filter m r) u v‖ ≤ omitted m r u v := by
  let a := if m.xx then 0 else r.xx*u^2
  let b := if m.xy then 0 else r.xy*u*v
  let c := if m.yy then 0 else r.yy*v^2
  have h : horner r u v - horner (filter m r) u v = a+b+c := by
    simp only [value,lin,quad,filter,a,b,c]
    split_ifs <;> ring
  rw [h]
  refine (norm_add_le _ _).trans ((add_le_add (norm_add_le _ _) (le_refl _)).trans ?_)
  simp [a,b,c,omitted,apply_ite norm,norm_pow]

-- Storage and evaluation need not use the same number of terms when
-- different rows are visited at different frequencies.
theorem sparse_payback (common buildTerms visits storage mul avoided replay other : ℕ) :
    common + buildTerms*storage + visits*mul + other < common + avoided*replay ↔
    buildTerms*storage + visits*mul + other < avoided*replay := by omega

-- The first Prepare uses a reference z and an incoming delta d.
-- A cache-stored z or a rounded d changes the polynomial's inputs.
theorem prepare_change (d z a b : ℂ) :
    d*(2*z+d) - a*(2*b+a) = (d-a)*(2*z+d+a) + 2*a*(z-b) := by ring

-- Keeping only the prepared-square term needs a single new
-- coefficient. Its recurrence is independent of both omitted terms.
noncomputable def squareStep (s : ℂ × ℂ) (z : ℂ) : ℂ × ℂ := (2*z*s.1,2*z*s.2+s.1^2)
def squarePair (r : Row) := (r.a,r.xx)

theorem sparse_build (r : Row) (zs : List ℂ) :
    squarePair (zs.foldl push r) = zs.foldl squareStep (squarePair r) := by
  induction zs generalizing r with
  | nil => rfl
  | cons z tail ih =>
    rw [List.foldl_cons,ih,List.foldl_cons]
    rfl

-- Split uncertainty between the two inputs and five coefficients,
-- including setting unused cells to zero. The coefficients multiply
-- the *stored* inputs. No assumption of relative accuracy near zero.
noncomputable def variation (r s : Row) (u v a b : ℂ) : ℝ :=
  ‖r.a+r.xx*(u+a)+r.xy*v‖*‖u-a‖ + ‖r.b+r.yy*(v+b)+r.xy*a‖*‖v-b‖ +
  ‖r.a-s.a‖*‖a‖ + ‖r.b-s.b‖*‖b‖ + ‖r.xx-s.xx‖*‖a‖^2 +
  ‖r.xy-s.xy‖*‖a‖*‖b‖ + ‖r.yy-s.yy‖*‖b‖^2

theorem sensitivity (r s : Row) (u v a b : ℂ) :
    ‖horner r u v-horner s a b‖ ≤ variation r s u v a b := by
  have h : horner r u v-horner s a b =
      (r.a+r.xx*(u+a)+r.xy*v)*(u-a) + (r.b+r.yy*(v+b)+r.xy*a)*(v-b) +
      (r.a-s.a)*a + (r.b-s.b)*b + (r.xx-s.xx)*a^2 +
      (r.xy-s.xy)*a*b + (r.yy-s.yy)*b^2 := by
    unfold horner
    ring
  rw [h]
  unfold variation
  have more (x y : ℂ) (p : ℝ) (e : ‖x‖ ≤ p) :
      ‖x+y‖ ≤ p+‖y‖ := (norm_add_le _ _).trans (add_le_add e (le_refl _))
  simp only [← norm_pow,← norm_mul]
  repeat' apply more
  exact le_refl _

theorem row_loss (r s : Row) (u v a b exact approx : ℂ) {tail math : ℝ}
    (omitted : ‖exact-horner r u v‖ ≤ tail) (roundoff : ‖horner s a b-approx‖ ≤ math) :
    ‖exact-approx‖ ≤ tail + variation r s u v a b + math := by
  have eq : exact-approx =
      (exact-horner r u v) + (horner r u v-horner s a b) + (horner s a b-approx) := by ring
  rw [eq]
  exact (norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans
    (add_le_add omitted (sensitivity ..))) roundoff)

end FractalSharkProofs.ReferenceOrbit.LAv3.Jet
