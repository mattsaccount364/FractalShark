module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridNorm
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Analytic error for interpolation of a moving parameter jet. The
fixed objects in the calculation are the stored triples, interpreted as
quadratic germs. Both the divided differences and their arguments move.
At no point does the proof divide by a jet of zero constant term. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridInterpolation
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm

/-- Upper bound on the ℓ¹ coefficient sum with a second scale R
for the squared state t. The degree need never be expanded. -/
inductive Weighted (r R : ℝ) : (Jet → Jet) → ℝ → Prop where
  | const (x : Jet) : Weighted r R (fun _ => x) (size r x)
  | input : Weighted r R (fun t => t) R
  | add {f g : Jet → Jet} {M N : ℝ} :
      Weighted r R f M → Weighted r R g N → Weighted r R (fun t => f t + g t) (M + N)
  | mul {f g : Jet → Jet} {M N : ℝ} :
      Weighted r R f M → Weighted r R g N → Weighted r R (fun t => f t * g t) (M * N)
  | up {f : Jet → Jet} {M N : ℝ} : Weighted r R f M → M ≤ N → Weighted r R f N

variable {r R M N : ℝ} {f g : Jet → Jet} {a t : Jet} {xs : List Jet}

theorem Weighted.at_point (h : Weighted r R f M) (hr : 0 ≤ r) (inside : size r t ≤ R) :
    size r (f t) ≤ M := by
  induction h with
  | const => exact le_rfl
  | input => exact inside
  | add _ _ left right => exact (triangle hr _ _).trans (add_le_add left right)
  | mul _ _ left right =>
    exact (product hr _ _).trans
      (mul_le_mul left right (nonneg hr _) ((nonneg hr _).trans left))
  | up _ larger ih => exact ih.trans larger

/-- Synthetic division does not use an inverse. The extra term
size(f a) is needed to avoid doubling the bound for each product. -/
theorem Weighted.divide (h : Weighted r R f M) (hr : 0 ≤ r) (inside : size r a ≤ R) :
    ∃ (q : Jet → Jet) (Q : ℝ), Weighted r R q Q ∧
      (∀ z, f z = f a + (z-a)*q z) ∧ size r (f a) + (R-size r a)*Q ≤ M := by
  induction h with
  | const z => refine ⟨_, _, .const 0, ?_, ?_⟩ <;> simp
  | input => refine ⟨_, _, .const 1, ?_, ?_⟩ <;> simp
  | @add f g M N _ _ left right =>
    obtain ⟨p,P,hp,ep,bp⟩ := left
    obtain ⟨q,Q,hq,eq,bq⟩ := right
    refine ⟨_, _, .add hp hq, ?_, ?_⟩
    · intro z
      dsimp only
      rw [ep z, eq z]
      ring
    · linarith only [triangle hr (f a) (g a), bp, bq]
  | @mul f g M N _ hg left right =>
    obtain ⟨p,P,hp,ep,bp⟩ := left
    obtain ⟨q,Q,hq,eq,bq⟩ := right
    refine ⟨_, _, .add (.mul hp hg) (.mul (.const (f a)) hq), ?_, ?_⟩
    · intro z
      dsimp only
      rw [ep z, eq z]
      ring
    · have n := (nonneg hr _).trans (hg.at_point hr inside)
      linarith only [product hr (f a) (g a),mul_le_mul_of_nonneg_right bp n,
        mul_le_mul_of_nonneg_left bq (nonneg hr (f a))]
  | up _ larger ih =>
    obtain ⟨q,Q,hq,eq,bq⟩ := ih
    exact ⟨q,Q,hq,eq,bq.trans larger⟩

/-- In the computational form only previously observed node values
are used. The quotient at the removed node is never needed. -/
def divided (f : Jet → Jet) (a y : Jet) : Jet := (f y - f a) * reciprocal (y-a)

def interpolate : List Jet → (Jet → Jet) → Jet → Jet
  | [], _, _ => 0
  | a::ys, f, t => f a + (t-a)*interpolate ys (divided f a) t

theorem from_samples (t : Jet) (h : ∀ i ∈ xs, f i = g i) :
    interpolate xs f t = interpolate xs g t := by
  induction xs generalizing f g with
  | nil => rfl
  | cons a ys ih =>
    have ha := h a List.mem_cons_self
    rw [interpolate,interpolate,ha]
    congr 2
    apply ih
    intro y hy
    rw [divided,divided,ha,h y (List.mem_cons_of_mem _ hy)]

theorem peel (t : Jet) (distinct : ∀ y ∈ xs, a.z ≠ y.z)
    (h : ∀ z, f z = f a + (z-a)*g z) :
    interpolate (a::xs) f t = f a + (t-a)*interpolate xs g t := by
  rw [interpolate]
  congr 2
  refine from_samples _ fun y hy => ?_
  have nz : (y-a).z ≠ 0 := by rw [sub_value]; exact sub_ne_zero.mpr (distinct y hy).symm
  rw [divided,h y,add_sub_cancel_left,mul_comm (y-a),mul_assoc,reciprocal_mul nz,mul_one]

/-- Unlike a uniform half-radius estimate, retain each node's
actual slack. The product can certify an exact hit. -/
def factor (r R : ℝ) (t : Jet) : List Jet → ℝ
  | [] => 1
  | x::ys => size r (t-x)/(R-size r x) * factor r R t ys

theorem factor_nonneg (hr : 0 ≤ r) (t : Jet) (inside : ∀ y ∈ xs, size r y < R) :
    0 ≤ factor r R t xs := by
  induction xs with
  | nil => simp [factor]
  | cons a ys ih =>
    rw [factor]
    exact mul_nonneg (div_nonneg (nonneg hr _) (sub_nonneg.mpr (inside a List.mem_cons_self).le))
      (ih fun y hy => inside y (List.mem_cons_of_mem _ hy))

theorem remainder (hr : 0 ≤ r) (target : size r t ≤ R)
    (inside : ∀ y ∈ xs, size r y < R) (distinct : xs.Pairwise (fun x y => x.z ≠ y.z))
    (h : Weighted r R f M) :
    size r (f t - interpolate xs f t) ≤ M * factor r R t xs := by
  induction xs generalizing f M with
  | nil => simpa [interpolate,factor] using h.at_point hr target
  | cons a ys ih =>
    obtain ⟨head,tail⟩ := List.pairwise_cons.mp distinct
    have ha := inside a List.mem_cons_self
    have hy : ∀ y ∈ ys, size r y < R := fun y h => inside y (List.mem_cons_of_mem _ h)
    obtain ⟨q,Q,hq,eq,bq⟩ := h.divide hr ha.le
    have bound : Q ≤ M/(R-size r a) := by
      rw [le_div_iff₀ (sub_pos.mpr ha)]
      linarith only [bq,nonneg hr (f a)]
    have rem := ih hy tail hq
    rw [peel t head eq,eq t,add_sub_add_left_eq_sub,← mul_sub,factor]
    refine (product hr _ _).trans ((mul_le_mul_of_nonneg_left (rem.trans
      (mul_le_mul_of_nonneg_right bound (factor_nonneg hr t hy))) (nonneg hr _)).trans ?_)
    exact le_of_eq (by ring)

/-- Centering avoids charging an order-one reference value for a tiny
correction. It is exact for any nonempty stencil. -/
theorem translate (ne : xs ≠ []) (f : Jet → Jet) (h t : Jet) :
    interpolate xs (fun y => f y - h) t = interpolate xs f t - h := by
  cases xs with
  | nil => contradiction
  | cons a ys =>
    have w : divided (fun y => f y-h) a = divided f a := by
      funext y
      simp [divided]
    rw [interpolate,interpolate,w]
    ring

theorem centered (hr : 0 ≤ r) (target : size r t ≤ R)
    (inside : ∀ y ∈ xs, size r y < R) (distinct : xs.Pairwise (fun x y => x.z ≠ y.z))
    (ne : xs ≠ []) (h : Weighted r R (fun y => f y - a) M) :
    size r (f t - interpolate xs f t) ≤ M * factor r R t xs := by
  have z := remainder hr target inside distinct h
  rwa [translate ne, sub_sub_sub_cancel_right] at z

/-- Number of usable samples for a desired geometric reduction,
before any allowance for measurement and evaluation errors. -/
theorem geometric (hr : 0 ≤ r) (inside : ∀ y ∈ xs, size r y < R)
    {u : ℝ} (hu : 0 ≤ u) (small : ∀ y ∈ xs, size r (t-y) ≤ u * (R-size r y)) :
    factor r R t xs ≤ u^xs.length := by
  induction xs with
  | nil => simp [factor]
  | cons a ys ih =>
    have ha := inside a List.mem_cons_self
    have hy : ∀ y ∈ ys, size r y < R := fun y h => inside y (List.mem_cons_of_mem _ h)
    rw [factor,List.length_cons,pow_succ']
    exact mul_le_mul ((div_le_iff₀ (sub_pos.mpr ha)).mpr (small a List.mem_cons_self))
      (ih hy fun y h => small y (List.mem_cons_of_mem _ h)) (factor_nonneg hr t hy) hu

/-- A minimal example. The degree-one response is exact even when
the arguments have nonzero slope and curvature. -/
theorem linear (f₀ f₁ a b t : Jet) (h : a.z ≠ b.z) :
    interpolate [a,b] (fun x => f₀ + f₁*x) t = f₀ + f₁*t := by
  rw [peel (g := fun _ => f₁) t (by simpa using h) (fun z => by ring)]
  simp only [interpolate, mul_zero, add_zero]
  ring

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridInterpolation
