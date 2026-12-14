module

public import FractalSharkProofs.ReferenceOrbit.LAv2Omission
public import FractalSharkProofs.ReferenceOrbit.LAv2Derivatives
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-! A second-order jet in the *prepared* displacement and the pixel offset.
The row length is one plus the number of tail steps. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.QA
open LAv2Handoff
noncomputable section

structure Row where
  a : ℂ
  b : ℂ
  u : ℂ
  v : ℂ
  w : ℂ

def seed : Row := ⟨1,1,0,0,0⟩
def identity : Row := ⟨1,0,0,0,0⟩
def Row.lin (r : Row) (p q : ℂ) := r.a*p+r.b*q
def Row.quad (r : Row) (p q : ℂ) := r.u*p^2+r.v*p*q+r.w*q^2
def Row.eval (r : Row) (p q : ℂ) := r.lin p q+r.quad p q

/-- Substitute the output of x into the first argument of y, keeping degrees ≤ 2. -/
def Row.subst (x y : Row) : Row :=
  ⟨y.a*x.a,y.a*x.b+y.b,y.a*x.u+y.u*x.a^2,
    y.a*x.v+2*y.u*x.a*x.b+y.v*x.a,y.a*x.w+y.u*x.b^2+y.v*x.b+y.w⟩

def junction (z : ℂ) : Row := ⟨2*z,0,1,0,0⟩
def Row.merge (x : Row) (z : ℂ) (y : Row) := (x.subst (junction z)).subst y
def Row.step (x : Row) (z : ℂ) := x.merge z seed

theorem identities (x : Row) : x.subst identity = x ∧ identity.subst x = x := by
  cases x
  simp [Row.subst, identity]

theorem associative (x y z : Row) : (x.subst y).subst z = x.subst (y.subst z) := by
  simp only [Row.subst, Row.mk.injEq]
  constructor <;> repeat' first | constructor | ring

theorem join_associative (x y z : Row) (s t : ℂ) :
    (x.merge s y).merge t z = x.merge s (y.merge t z) := by
  simp only [Row.merge, associative]

theorem recurrence (x : Row) (z p q : ℂ) :
    (x.step z).lin p q = 2*z*x.lin p q+q ∧
    (x.step z).quad p q = 2*z*x.quad p q+(x.lin p q)^2 := by
  simp only [Row.step,Row.merge,Row.subst,seed,junction,Row.lin,Row.quad]
  constructor <;> ring

def build (z : ℕ → ℂ) : ℕ → Row
  | 0 => seed
  | n+1 => (build z n).step (z (n+1))

theorem direct_merge (z : ℕ → ℂ) (m n : ℕ) :
    build z (m+1+n) = (build z m).merge (z (m+1)) (build (fun i => z (m+1+i)) n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [← Nat.add_assoc,build,ih,build]
    simp only [Row.step,join_associative,Nat.add_assoc]

theorem linear_agreement (z : ℕ → ℂ) (n : ℕ) :
    (⟨(build z n).a,(build z n).b⟩ : Coefficients) = coefficients z n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [build,coefficients,← ih]
    simp [Row.step,Row.merge,Row.subst,seed,junction]

theorem two_exact (z p q : ℂ) :
    (seed.step z).eval p q = 2*z*(p+q)+(p+q)^2+q := by
  rw [Row.eval,(recurrence seed z p q).1,(recurrence seed z p q).2]
  simp [Row.lin,Row.quad,seed]
  ring

/-- The pure parameter coefficients are the first and half the second derivative. -/
theorem derivatives (c : ℂ) (n : ℕ) :
    (build (orbit c) n).b = exactDerivative c (n+1) ∧
    2*(build (orbit c) n).w = FeatureEndpoint.exactSecond c (n+1) := by
  induction n with
  | zero =>
    simp [build,seed,FeatureEndpoint.exactSecond,FeatureEndpoint.secondUpdate,orbit,exactDerivative]
  | succ n ih =>
    rw [build,FeatureEndpoint.exactSecond,exactDerivative,← ih.1,← ih.2]
    simp only [Row.step,Row.merge,Row.subst,junction,seed,FeatureEndpoint.secondUpdate]
    constructor <;> ring

theorem omission (r : Row) (z p q : ℂ) :
    2*z*r.eval p q+(r.eval p q)^2+q-(r.step z).eval p q =
      2*r.lin p q*r.quad p q + (r.quad p q)^2 := by
  simp only [Row.eval,(recurrence r z p q).1,(recurrence r z p q).2]
  ring

theorem homogeneous (r : Row) (s p q : ℂ) :
    r.lin (s*p) (s*q) = s*r.lin p q ∧
    r.quad (s*p) (s*q) = s^2*r.quad p q := by
  simp only [Row.lin,Row.quad]
  constructor <;> ring

theorem factored (r : Row) (p q : ℂ) :
    4*r.u*r.quad p q-(2*r.u*p+r.v*q)^2 = (4*r.u*r.w-r.v^2)*q^2 := by
  unfold Row.quad
  ring

theorem rank_one (r : Row) (p q : ℂ) (h : r.v^2=4*r.u*r.w) (hu : r.u ≠ 0) :
    r.quad p q = (2*r.u*p+r.v*q)^2/(4*r.u) := by
  rw [eq_div_iff (mul_ne_zero (by norm_num) hu),mul_comm]
  exact sub_eq_zero.mp (by rw [factored,h,sub_self,zero_mul])

/-- Parameter corrections can be hoisted out of a full-period loop. -/
def scale (r : Row) (q : ℂ) := r.a+r.v*q
def bias (r : Row) (z q : ℂ) := z+r.b*q+r.w*q^2

theorem transformed (r : Row) (z q d : ℂ) :
    scale r q*(z+r.eval (prepare 0 d) q) =
      (scale r q*d)^2 + scale r q*bias r z q + scale r q*r.u*d^4 := by
  unfold scale bias Row.eval Row.lin Row.quad prepare
  ring

theorem reduced_decode (r : Row) (z q d : ℂ) (ha : scale r q ≠ 0) :
    z+r.eval (prepare 0 d) q -
      ((scale r q*d)^2 + scale r q*bias r z q)/scale r q = r.u*d^4 := by
  rw [sub_eq_iff_eq_add]
  apply mul_left_cancel₀ ha
  rw [transformed,mul_add (scale r q) (r.u*d^4),mul_div_cancel₀ _ ha]
  ring

/-- Examples include both directions of the accuracy tradeoff. At q = -1
the third critical iterate at c = 0 has cancellation of the whole LA defect. -/
theorem cancellation :
    let a := build (fun _ => 0) 2
    a.lin 0 (-1) = orbit (-1) 3 ∧ a.eval 0 (-1) ≠ orbit (-1) 3 := by
  norm_num [build,Row.step,Row.merge,Row.subst,junction,seed,Row.eval,Row.lin,Row.quad,orbit]

theorem period_two (d q : ℂ) :
    (seed.step (-1)).eval (prepare 0 d) q = (-1+d^2+q)^2-1+q := by
  rw [two_exact,prepare]
  ring

theorem neutral (n : ℕ) : (build (fun _ => 1/2) n).a=1 ∧
    (build (fun _ => 1/2) n).u=n := by
  induction n with
  | zero => simp [build,seed]
  | succ n ih =>
    simp only [build,Row.step,Row.merge,Row.subst,junction,seed,ih.1,ih.2,Nat.cast_succ]
    constructor <;> ring

end
end FractalSharkProofs.ReferenceOrbit.QA
