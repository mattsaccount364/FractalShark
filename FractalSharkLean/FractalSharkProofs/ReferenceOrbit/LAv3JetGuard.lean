module

public import FractalSharkProofs.ReferenceOrbit.LAv3Jet
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Build and carry the error of a selective quadratic LA row. The
inputs are Prepare's output u and parameter shift v. The stored
reference need not satisfy the recurrence exactly. The extra coefficient
is Q_uu. The two omitted mixed/parameter terms remain in the bound. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.JetGuard
open GPU.Research.FrontierBridge
noncomputable section

-- z is the old reference. Include a one-step defect for a rounded
-- reference or a restarted row, in units of the physical orbit.
structure Stage where
  z : ℂ
  defect : ℂ

def stage (p c z : ℂ) : Stage := ⟨p,p^2+c-z⟩

def advance (v d : ℂ) (s : Stage) := 2*s.z*d+d^2+v+s.defect

theorem physical (p c z v d : ℂ) :
    z+advance v d (stage p c z) = (p+d)^2+(c+v) := by
  unfold advance stage
  ring

structure Bound where
  l : ℂ
  q : ℂ
  err : ℝ

def push (v : ℂ) (a : Bound) (s : Stage) : Bound :=
  ⟨2*s.z*a.l+v,2*s.z*a.q+a.l^2,
    a.err*(2*‖s.z‖+2*‖a.l+a.q‖+a.err)+‖a.q‖*(2*‖a.l‖+‖a.q‖)+‖s.defect‖⟩

def encloses (a : Bound) (d : ℂ) := ‖d-(a.l+a.q)‖ ≤ a.err

-- Keep all terms of degree three and higher. Input error is transported
-- through the true square and can grow even in an accepted row.
theorem one (v d : ℂ) (a : Bound) (s : Stage) (h : encloses a d) :
    encloses (push v a s) (advance v d s) := by
  let e := d-(a.l+a.q)
  have err : ‖e‖ ≤ a.err := h
  have split : advance v d s - ((push v a s).l+(push v a s).q) =
      e*(2*s.z+2*(a.l+a.q)+e) + a.q*(2*a.l+a.q) + s.defect := by
    simp only [e,advance,push]
    ring
  unfold encloses
  rw [split]
  simp only [push]
  refine (norm_add_le ..).trans (add_le_add ((norm_add_le ..).trans ?_) le_rfl)
  rw [norm_mul,norm_mul]
  refine add_le_add (mul_le_mul err ?_ (norm_nonneg _) ((norm_nonneg _).trans err))
    (mul_le_mul_of_nonneg_left ?_ (norm_nonneg _))
  · refine (norm_add_le ..).trans (add_le_add ((norm_add_le ..).trans ?_) err)
    simp only [norm_mul,Complex.norm_ofNat,le_refl]
  · exact (norm_add_le ..).trans (by simp only [norm_mul,Complex.norm_ofNat,le_refl])

theorem chain (v d : ℂ) (a : Bound) (zs : List Stage) (h : encloses a d) :
    encloses (zs.foldl (push v) a) (zs.foldl (advance v) d) := by
  induction zs generalizing d a with
  | nil => exact h
  | cons z zs ih => exact ih _ _ (one v d a z h)

theorem coefficients (v : ℂ) (a : Bound) (zs : List Stage) :
    let r := zs.foldl (push v) a
    (r.l,r.q) = (zs.map Stage.z).foldl
      (fun t z => (2*z*t.1+v,2*z*t.2+t.1^2)) (a.l,a.q) := by
  induction zs generalizing a with
  | nil => rfl
  | cons z zs ih => exact ih (push v a z)

def initial (u v defect : ℂ) : Bound := ⟨u+v,0,‖defect‖⟩
def ideal (zs : List Stage) := (zs.map Stage.z).foldl Jet.push Jet.init
def envelope (zs : List Stage) (u v defect : ℂ) :=
  (zs.foldl (push v) (initial u v defect)).err

-- A computable recipe for the previously external remainder premise of
-- Jet.row_loss. Both the reference defects and the input error matter.
theorem remainder (zs : List Stage) (u v defect : ℂ) :
    ‖zs.foldl (advance v) (u+v+defect)-Jet.horner (ideal zs) u v‖ ≤
      envelope zs u v defect := by
  let t := zs.foldl (push v) (initial u v defect)
  have ok := chain v (u+v+defect) (initial u v defect) zs (by simp [encloses,initial])
  have h : (t.l,t.q) = Jet.evolve u v (zs.map Stage.z) := coefficients v (initial u v defect) zs
  rw [ideal,Jet.expansion,← h]
  exact ok

-- 'stored' may have zero xy and yy or even zero xx. In the latter
-- case this is also a linear-row repair condition. Neither the rule
-- choosing the mask nor the source of the error bound can use truth.
theorem selected (zs : List Stage) (stored : Row) (u v defect a b y : ℂ)
    {math : ℝ} (rounded : ‖Jet.horner stored a b-y‖ ≤ math) :
    ‖zs.foldl (advance v) (u+v+defect)-y‖ ≤
      envelope zs u v defect + Jet.variation (ideal zs) stored u v a b + math :=
  Jet.row_loss _ _ _ _ _ _ _ _ (remainder ..) rounded

-- A build step transports reference and coefficient quantization
-- together. The last term accounts for the actual local rounding.
theorem build_error (z w q r a b stored : ℂ) :
    ‖(2*z*q+a^2)-stored‖ ≤
      2*‖z‖*‖q-r‖ + 2*‖z-w‖*‖r‖ + ‖a-b‖*‖a+b‖ + ‖(2*w*r+b^2)-stored‖ := by
  have eq : 2*z*q+a^2-stored =
      2*z*(q-r) + 2*(z-w)*r + (a-b)*(a+b) + (2*w*r+b^2-stored) := by ring
  rw [eq]
  refine (norm_add_le ..).trans (add_le_add ((norm_add_le ..).trans
    (add_le_add ((norm_add_le ..).trans ?_) ?_)) le_rfl)
  all_goals simp only [norm_mul,Complex.norm_ofNat,le_refl]

-- A relative threshold is only a work selector. This inequality
-- bounds the *increment* of dropping xx, not the whole physical error.
def sparse (a b q u v : ℂ) := (a+q*u)*u+b*v

theorem drop_cost (a b q u v : ℂ) : ‖sparse a b q u v - (a*u+b*v)‖ = ‖q‖*‖u‖^2 := by
  rw [show sparse a b q u v - (a*u+b*v) = q*u^2 by unfold sparse; ring,norm_mul,norm_pow]

theorem skip {a b q u v exact : ℂ} {e fee : ℝ}
    (ok : ‖exact-sparse a b q u v‖ ≤ e) (small : ‖q‖*‖u‖^2 ≤ fee) :
    ‖exact-(a*u+b*v)‖ ≤ e+fee := by
  have h := dist_triangle exact (sparse a b q u v) (a*u+b*v)
  simp only [dist_eq_norm] at h
  refine h.trans (add_le_add ok ?_)
  rwa [drop_cost]

end
end FractalSharkProofs.ReferenceOrbit.LAv3.JetGuard
