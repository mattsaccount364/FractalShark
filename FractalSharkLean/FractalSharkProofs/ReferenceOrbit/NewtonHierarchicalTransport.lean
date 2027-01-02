module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridNorm
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Euclidean disks in the hierarchical Feature Finder. The value and first
derivative keep their own widths even when curvature uses an HDR subtype.
The residual of an ordinary step includes every conversion, including any
difference between the loaded parameter and the requested parameter. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalTransport
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm

structure Radii where
  z : ℝ
  d : ℝ
  q : ℝ

def Radii.Holds (e : Radii) (x y : Jet) : Prop :=
  ‖x.z-y.z‖ ≤ e.z ∧ ‖x.d-y.d‖ ≤ e.d ∧ ‖x.q-y.q‖ ≤ e.q

def Radii.Above (u : Radii) (x : Jet) : Prop :=
  ‖x.z‖ ≤ u.z ∧ ‖x.d‖ ≤ u.d ∧ ‖x.q‖ ≤ u.q

def Radii.Dom (e f : Radii) : Prop := e.z ≤ f.z ∧ e.d ≤ f.d ∧ e.q ≤ f.q

def Radii.zero : Radii := ⟨0,0,0⟩

def Radii.merge (e f : Radii) : Radii := ⟨e.z+f.z,e.d+f.d,e.q+f.q⟩

def Radii.weight (e : Radii) (r : ℝ) : ℝ := e.z+r*e.d+r^2/2*e.q

def split (r m : ℝ) : Radii := ⟨m,m/r,2*m/r^2⟩

/-- The exact real recurrence under Transport::Advance. Native arithmetic
may charge larger radii, including a transfer to a new working width. -/
def propagate (u e noise : Radii) : Radii :=
  ⟨(2*u.z+e.z)*e.z + noise.z,
    2*((u.z+e.z)*e.d + u.d*e.z) + noise.d,
    2*((u.z+e.z)*e.q + (u.q*e.z + (2*u.d+e.d)*e.d)) + noise.q⟩

variable {x y w : Jet} {c : ℂ} {r m : ℝ} {u e f noise : Radii}

theorem Radii.refl (x : Jet) : Radii.zero.Holds x x := by
  simp [Radii.Holds,Radii.zero]

theorem Radii.Holds.widen (h : e.Holds x y) (larger : e.Dom f) : f.Holds x y :=
  ⟨h.1.trans larger.1,h.2.1.trans larger.2.1,h.2.2.trans larger.2.2⟩

theorem Radii.Holds.transfer (a : e.Holds x y) (b : f.Holds y w) :
    (e.merge f).Holds x w :=
  ⟨(norm_sub_le_norm_sub_add_norm_sub _ _ _).trans (add_le_add a.1 b.1),
   (norm_sub_le_norm_sub_add_norm_sub _ _ _).trans (add_le_add a.2.1 b.2.1),
   (norm_sub_le_norm_sub_add_norm_sub _ _ _).trans (add_le_add a.2.2 b.2.2)⟩

theorem Radii.Holds.weighted (h : e.Holds x y) (pos : 0 ≤ r) : size r (x-y) ≤ e.weight r := by
  rw [sub_data]
  simp only [size,plus,neg,← sub_eq_add_neg,Radii.weight]
  exact add_le_add (add_le_add h.1 (mul_le_mul_of_nonneg_left h.2.1 pos))
    (mul_le_mul_of_nonneg_left h.2.2 (by positivity))

theorem unweight (pos : 0 < r) (h : size r (x-y) ≤ m) : (split r m).Holds x y :=
  components pos h

theorem actual {a b : ℂ} {A E : ℝ} (upper : ‖a‖ ≤ A) (err : ‖a-b‖ ≤ E) :
    ‖b‖ ≤ A+E := by
  have h := (norm_sub_le a (a-b)).trans (add_le_add upper err)
  rwa [sub_sub_cancel] at h

/-- Each term uses the old state. The quadratic cross term is paid
once, inside (A+E)*F. -/
theorem pair {a b v t : ℂ} {A E V F : ℝ} (ha : ‖a‖ ≤ A) (he : ‖a-b‖ ≤ E)
    (hv : ‖v‖ ≤ V) (hf : ‖v-t‖ ≤ F) :
    ‖a*v-b*t‖ ≤ (A+E)*F+V*E := by
  rw [show a*v-b*t = b*(v-t)+v*(a-b) by ring]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [norm_mul]
    exact mul_le_mul (actual ha he) hf (norm_nonneg _) ((norm_nonneg _).trans (actual ha he))
  · rw [norm_mul]
    exact mul_le_mul hv he (norm_nonneg _) ((norm_nonneg _).trans hv)

theorem square_disk {a b : ℂ} {A E : ℝ} (ha : ‖a‖ ≤ A) (he : ‖a-b‖ ≤ E) :
    ‖a^2-b^2‖ ≤ (2*A+E)*E := by
  rw [pow_two,pow_two]
  exact (pair ha he ha he).trans_eq (by ring)

/-- Changes of engine and precision are unrestricted provided that
the old norms, discarded inputs and local residuals are covered. -/
theorem ordinary (h : e.Holds x y) (norms : u.Above x)
    (localStep : noise.Holds w (x.step c)) :
    (propagate u e noise).Holds w (y.step c) := by
  obtain ⟨hz,hd,hq⟩ := h
  obtain ⟨uz,ud,uq⟩ := norms
  obtain ⟨lz,ld,lq⟩ := localStep
  have prodD := pair uz hz ud hd
  have prodQ := pair uz hz uq hq
  have sqD := square_disk ud hd
  unfold propagate Radii.Holds
  refine ⟨?_,?_,?_⟩
  · refine (norm_sub_le_norm_sub_add_norm_sub _ (x.step c).z _).trans ((add_le_add lz ?_).trans_eq (add_comm _ _))
    simpa only [Jet.step,add_sub_add_right_eq_sub] using square_disk uz hz
  · refine (norm_sub_le_norm_sub_add_norm_sub _ (x.step c).d _).trans ((add_le_add ld ?_).trans_eq (add_comm _ _))
    simp only [Jet.step,firstUpdate,add_sub_add_right_eq_sub,← mul_sub,norm_mul,
      Complex.norm_ofNat]
    exact mul_le_mul_of_nonneg_left prodD (by norm_num)
  · refine (norm_sub_le_norm_sub_add_norm_sub _ (x.step c).q _).trans ((add_le_add lq ?_).trans_eq (add_comm _ _))
    simp only [Jet.step,secondUpdate,← mul_sub,norm_mul,Complex.norm_ofNat]
    rw [show x.d^2+x.z*x.q-(y.d^2+y.z*y.q) =
          (x.d^2-y.d^2)+(x.z*x.q-y.z*y.q) by ring]
    refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
    exact ((norm_add_le _ _).trans (add_le_add sqD prodQ)).trans_eq (by ring)

/-- The measured quotient residual, evaluated with a new divisor disk,
bounds the quotient even if the trial division was poorly conditioned. -/
theorem quotient {a b q : ℂ} {residual lower : ℝ} (sep : 0 < lower)
    (den : lower ≤ ‖b‖) (check : ‖a - b*q‖ ≤ residual) :
    b ≠ 0 ∧ ‖q - a/b‖ ≤ residual / lower := by
  have nz : b ≠ 0 := norm_pos_iff.mp (sep.trans_le den)
  refine ⟨nz,(le_div_iff₀ sep).mpr ?_⟩
  refine (mul_le_mul_of_nonneg_left den (norm_nonneg (q - a/b))).trans ?_
  rw [← norm_mul,show (q-a/b)*b = -(a-b*q) by field_simp; ring, norm_neg]
  exact check

theorem stored {a b q v : ℂ} {residual lower tolerance : ℝ} (sep : 0 < lower)
    (den : lower ≤ ‖b‖) (check : ‖a-b*q‖ ≤ residual)
    (rounded : ‖v-q‖ + residual/lower ≤ tolerance) :
    ‖v-a/b‖ ≤ tolerance :=
  (norm_sub_le_norm_sub_add_norm_sub _ q _).trans ((add_le_add (le_refl _) (quotient sep den check).2).trans rounded)

/-- Leading words provide an upper magnitude, independently of sign.
The higher precision center need not be moved back to the host. -/
theorem head {x t h ε : ℝ} (magnitude : |x| = (h+t)*ε)
    (unit : 0 ≤ ε) (tail : t ≤ 1) : |x| ≤ (h+1)*ε := by
  rw [magnitude]
  exact mul_le_mul_of_nonneg_right (add_le_add_right tail h) unit

/-- A stored roll-back checkpoint can widen each disk independently.
The index is unchanged, and the discarded suffix contributes no state. -/
theorem resume {n : ℕ} {s : Jet} (save : e.Holds x (exactJet c n))
    (encoding : f.Holds s x) (rounded : (f.merge e).Dom noise) :
    noise.Holds s (exactJet c n) :=
  (encoding.transfer save).widen rounded

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalTransport
