module

public import FractalSharkProofs.ReferenceOrbit.FeatureEndpoint
public import FractalSharkProofs.ReferenceOrbit.CertifiedReturnMap
public import FractalSharkProofs.ReferenceOrbit.InterpolatedReturnMap
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Research model for a hybrid Feature Finder. A moving observation is a
value, its parameter derivative, and its full second derivative.
The algebra is local to this namespace.
It allows differentiation of an entire interpolant, including its nodes,
via truncated power series without postulating a slope or curvature for
a value-only reference. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridJet
noncomputable section

open FeatureEndpoint

/-- Product rule through the second derivative. -/
def times (x y : Jet) : Jet :=
  ⟨x.z*y.z, x.d*y.z+x.z*y.d, x.q*y.z+2*x.d*y.d+x.z*y.q⟩

def plus (x y : Jet) : Jet := ⟨x.z+y.z,x.d+y.d,x.q+y.q⟩

def neg (x : Jet) : Jet := ⟨-x.z,-x.d,-x.q⟩

def scalar (a : ℂ) : Jet := ⟨a,0,0⟩

theorem same {x y : Jet} (z : x.z = y.z) (d : x.d = y.d) (q : x.q = y.q) : x = y := by
  cases x
  cases y
  simp_all

scoped instance : Zero Jet := ⟨Jet.zero⟩
scoped instance : One Jet := ⟨scalar 1⟩
scoped instance : Add Jet := ⟨plus⟩
scoped instance : Mul Jet := ⟨times⟩
scoped instance : Neg Jet := ⟨neg⟩

/-- The second jet ring ℂ[ε]/(ε³) has nonzero elements with zero
cube, which rules out a field instance. -/
scoped instance jetRing : CommRing Jet where
  add := plus
  zero := Jet.zero
  neg := neg
  mul := times
  one := scalar 1
  nsmul := nsmulRec
  zsmul := zsmulRec
  add_assoc x y z := by
    change plus (plus x y) z = plus x (plus y z)
    apply same <;> simp [plus,add_assoc]
  zero_add x := by
    change plus Jet.zero x = x
    apply same <;> simp [plus,Jet.zero]
  add_zero x := by
    change plus x Jet.zero = x
    apply same <;> simp [plus,Jet.zero]
  neg_add_cancel x := by
    change plus (neg x) x = Jet.zero
    apply same <;> simp [plus,neg,Jet.zero]
  add_comm x y := by
    change plus x y = plus y x
    apply same <;> simp [plus,add_comm]
  mul_assoc x y z := by
    change times (times x y) z = times x (times y z)
    apply same <;> dsimp [times] <;> ring
  one_mul x := by
    change times (scalar 1) x = x
    apply same <;> simp [times,scalar]
  mul_one x := by
    change times x (scalar 1) = x
    apply same <;> simp [times,scalar]
  mul_comm x y := by
    change times x y = times y x
    apply same <;> dsimp [times] <;> ring
  left_distrib x y z := by
    change times x (plus y z) = plus (times x y) (times x z)
    apply same <;> dsimp [times,plus] <;> ring
  right_distrib x y z := by
    change times (plus x y) z = plus (times x z) (times y z)
    apply same <;> dsimp [times,plus] <;> ring
  zero_mul x := by
    change times Jet.zero x = Jet.zero
    apply same <;> simp [times,Jet.zero]
  mul_zero x := by
    change times x Jet.zero = Jet.zero
    apply same <;> simp [times,Jet.zero]

theorem nilpotent {x : Jet} (zero : x.z = 0) : x^3 = 0 := by
  rw [pow_succ,pow_two]
  change times (times x x) x = Jet.zero
  apply same <;> simp [times,zero,Jet.zero]

/-- The constant term alone decides invertibility. Construct a
right inverse from a geometric series of length three. -/
def reciprocal (x : Jet) : Jet :=
  let r := scalar (x.z)⁻¹
  let h := 1 - x*r
  r * (1 + h + h^2)

theorem reciprocal_mul {x : Jet} (nz : x.z ≠ 0) : x * reciprocal x = 1 := by
  let r := scalar (x.z)⁻¹
  have h : (1-x*r).z = 0 := by
    rw [sub_eq_add_neg]
    change (plus (scalar 1) (neg (times x r))).z = 0
    simp [plus,scalar,neg,times,r,nz]
  have tail := nilpotent h
  change x * (r * (1 + (1-x*r) + (1-x*r)^2)) = 1
  rw [show x * (r * (1 + (1-x*r) + (1-x*r)^2)) = 1-(1-x*r)^3 by ring, tail, sub_zero]

theorem unit_iff (x : Jet) : IsUnit x ↔ x.z ≠ 0 := by
  constructor
  · rintro ⟨u,rfl⟩ z
    have h : (times (↑u) (↑u⁻¹)).z = 1 :=
      congrArg Jet.z (Units.mul_inv u)
    simp [times,z] at h
  · intro h
    exact ⟨⟨x,reciprocal x,reciprocal_mul h,(mul_comm _ _).trans (reciprocal_mul h)⟩,rfl⟩

theorem add_data (x y : Jet) : x+y = plus x y := rfl
theorem mul_data (x y : Jet) : x*y = times x y := rfl
theorem sub_data (x y : Jet) : x-y = plus x (neg y) := by rw [sub_eq_add_neg]; rfl

theorem sub_value (x y : Jet) : (x-y).z = x.z-y.z := by
  rw [sub_data,sub_eq_add_neg]
  rfl

/-- The derivative of the parameter is one. A frozen copy of c gives
the same values but the wrong forcing term in every derivative. -/
def variableAt (c : ℂ) : Jet := ⟨c,1,0⟩

theorem step_eq (c : ℂ) (x : Jet) :
    x.step c = x^2 + variableAt c := by
  rw [pow_two,mul_data,add_data]
  apply same <;> dsimp [Jet.step,firstUpdate,secondUpdate,plus,times,variableAt] <;> ring

theorem square_data (x : Jet) :
    x^2 = (⟨x.z^2,2*x.z*x.d,2*(x.d^2+x.z*x.q)⟩ : Jet) := by
  rw [pow_two,mul_data]
  apply same <;> dsimp [times] <;> ring

/-- A block of length k+1. The argument is the squared input,
including both of its derivatives. -/
def response (c : ℂ) (t : Jet) : ℕ → Jet
  | 0 => variableAt c + t
  | i+1 => (response c t i)^2 + variableAt c

theorem response_zero (c : ℂ) (k : ℕ) :
    response c 0 k = exactJet c (k+1) := by
  induction k with
  | zero =>
    rw [response,add_zero,exactJet_succ,step_eq]
    change variableAt c = (0:Jet)^2+variableAt c
    simp
  | succ k ih => rw [response,ih,exactJet_succ c (k+1),step_eq]

theorem response_exact (c : ℂ) (start k : ℕ) :
    response c ((exactJet c start)^2) k = exactJet c (start+(k+1)) := by
  induction k with
  | zero => rw [response,exactJet_succ,step_eq,add_comm]
  | succ k ih =>
    rw [response,ih,← Nat.add_assoc start (k+1) 1,exactJet_succ c (start+(k+1)),step_eq]

/-- Any partition into nonempty blocks, with optional single steps,
returns the exact value, derivative and curvature at the specified
index. No divisibility or common block length is assumed. -/
def run (c : ℂ) : Jet → List ℕ → Jet
  | x, [] => x
  | x, k::ks => run c (response c (x^2) k) ks

def length (ks : List ℕ) : ℕ := (ks.map Nat.succ).sum

theorem run_exact (c : ℂ) (ks : List ℕ) (start : ℕ) :
    run c (exactJet c start) ks = exactJet c (start+length ks) := by
  induction ks generalizing start with
  | nil => rfl
  | cons k ks ih =>
    rw [run,response_exact,ih]
    simp only [length,List.map_cons,List.sum_cons,Nat.succ_eq_add_one,Nat.add_assoc]

theorem whole_derivatives (c : ℂ) (ks : List ℕ) :
    let out := run c Jet.zero ks
    out.z = orbit c (length ks) ∧
    HasDerivAt (fun a => orbit a (length ks)) out.d c ∧
    HasDerivAt (fun a => exactDerivative a (length ks)) out.q c := by
  have h := run_exact c ks 0
  rw [Nat.zero_add] at h
  change run c Jet.zero ks = _ at h
  dsimp only
  rw [h]
  exact ⟨rfl, exact_derivatives _ _⟩

/-- Reuse at c of a template generated at a. It is essential to subtract
a as a constant from the moving parameter. The supplied template can
even be approximate if its local residual is paid at the next step. -/
def difference (base : ℕ → ℂ) (c : ℂ) (t : Jet) : ℕ → Jet
  | 0 => t + (variableAt c - scalar (base 1))
  | j+1 =>
    let h := scalar (base (j+1))
    let d := difference base c t j
    (h+h+d)*d + (h^2+variableAt c-scalar (base (j+2)))

theorem rebase (base : ℕ → ℂ) (c : ℂ) (t : Jet) (k : ℕ) :
    scalar (base (k+1)) + difference base c t k = response c t k := by
  induction k with
  | zero => rw [difference,response];ring
  | succ k ih =>
    rw [difference,response,← ih]
    ring

/-- Specialization of the previous identity when the stored base
satisfies the exact recurrence. -/
theorem fixed_shift (a c : ℂ) (i : ℕ) :
    (scalar (orbit a i))^2 + variableAt c - scalar (orbit a (i+1)) =
      variableAt (c-a) := by
  rw [orbit,pow_two,mul_data,add_data,sub_data]
  apply same <;> dsimp [plus,neg,times,variableAt,scalar] <;> ring

/-- Critical squaring kills the incoming first derivative at zero but
normally leaves a second-order term. -/
theorem at_return {x : Jet} (zero : x.z = 0) :
    (x^2).z = 0 ∧ (x^2).d = 0 ∧ (x^2).q = 2*x.d^2 := by
  rw [square_data]
  simp [zero]

/-- The critical orbit of -1 provides a real counterexample to
copying a projected endpoint and slope into a Halley calculation. -/
theorem curvature_matters :
    (exactJet (-1) 1).z = (exactJet (-1) 3).z ∧
    (exactJet (-1) 1).d = (exactJet (-1) 3).d ∧
    (exactJet (-1) 1).q = 0 ∧ (exactJet (-1) 3).q = 2 := by
  norm_num [exactJet,orbit,exactDerivative,exactSecond,secondUpdate]

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridJet
