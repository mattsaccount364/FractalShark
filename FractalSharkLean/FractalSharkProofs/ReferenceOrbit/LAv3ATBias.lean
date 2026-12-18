module

public import FractalSharkProofs.ReferenceOrbit.LAv3Rebuild
public import FractalSharkProofs.ReferenceOrbit.LAv3Publication
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! A one-sided effect of publishing samples toward zero. The radial
shrinkage of the scale A cannot cancel between complex rotations. A
second identity attributes the endpoint and derivative independently
of A, and accounts for the error of the reciprocal used to undo it. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.ATBias
open GPU.Research.FrontierBridge
noncomputable section

def scale : List ℂ → ℂ
  | [] => 1
  | z :: zs => (2*z) * scale zs

theorem forward (zs : List ℂ) (r : Row) :
    (zs.foldl Jet.push r).a = scale zs * r.a := by
  induction zs generalizing r with
  | nil => simp [scale]
  | cons z zs ih =>
    rw [List.foldl_cons,ih,scale]
    simp only [Jet.push]
    ring

theorem grouped (t : Rebuild.Tree) : (Rebuild.build t).a = scale (Rebuild.serial t) := by
  rw [Rebuild.equivalent]
  simp [Rebuild.extract,forward,Jet.init]

theorem inward {z w : ℂ} (x : |w.re| ≤ |z.re|) (y : |w.im| ≤ |z.im|) :
    ‖w‖^2 ≤ ‖z‖^2 := by
  rw [← Complex.normSq_eq_norm_sq,← Complex.normSq_eq_norm_sq,
      Complex.normSq_apply,Complex.normSq_apply]
  exact add_le_add (by simpa [sq] using (sq_le_sq.mpr x)) (by simpa [sq] using (sq_le_sq.mpr y))

-- Each nonnegative weight is a lower bound on the fractional loss
-- in squared norm, measured against the projected squared norm.
structure Sample where
  original : ℂ
  published : ℂ
  weight : ℝ

def Valid (s : Sample) : Prop :=
  0 ≤ s.weight ∧ (1+s.weight)*‖s.published‖^2 ≤ ‖s.original‖^2

-- Only a lower bound on the true magnitude is required. It follows
-- from the center disk by the reverse triangle inequality.
theorem disk {z u w : ℂ} {b r t : ℝ} (close : ‖u-z‖ ≤ r)
    (lower : b+r ≤ ‖u‖) (hb : 0 ≤ b) (ht : 0 ≤ t)
    (test : (1+t)*‖w‖^2 ≤ b^2) : Valid ⟨z,w,t⟩ := by
  have h : b ≤ ‖z‖ := by linarith [norm_sub_norm_le u z]
  exact ⟨ht,test.trans (pow_le_pow_left₀ hb h _)⟩

def sum (xs : List Sample) := (xs.map Sample.weight).sum

theorem accumulate (xs : List Sample) (h : ∀ s ∈ xs, Valid s) :
    0 ≤ sum xs ∧
    (1+sum xs)*‖scale (xs.map Sample.published)‖^2 ≤ ‖scale (xs.map Sample.original)‖^2 := by
  induction xs with
  | nil => simp [sum,scale]
  | cons s xs ih =>
    obtain ⟨hs,hl⟩ := h s List.mem_cons_self
    obtain ⟨hx,ha⟩ := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    have add : sum (s::xs) = s.weight+sum xs := by simp [sum]
    rw [add]
    refine ⟨add_nonneg hs hx,?_⟩
    simp only [List.map_cons,scale,norm_mul,mul_pow]
    have hsx : 1+(s.weight+sum xs) ≤ (1+s.weight)*(1+sum xs) := by
      nlinarith only [mul_nonneg hs hx]
    apply (mul_le_mul_of_nonneg_right hsx (by positivity :
      0 ≤ ‖(2:ℂ)‖^2*‖s.published‖^2*‖scale (xs.map Sample.published)‖^2)).trans
    have p := mul_le_mul_of_nonneg_left
      (mul_le_mul hl ha (by positivity) (sq_nonneg _)) (sq_nonneg ‖(2:ℂ)‖)
    convert p using 1 <;> ring

theorem unavoidable {a b : ℂ} {t ρ : ℝ} (a0 : a ≠ 0) (t0 : 0 ≤ t) (h : ρ ≤ 1)
    (loss : (1+t)*‖b‖^2 ≤ ‖a‖^2) (test : 1 < (1+t)*(1-ρ)^2) :
    ρ*‖a‖ < ‖a-b‖ := by
  by_contra! small
  have lo : (1-ρ)*‖a‖ ≤ ‖b‖ := by linarith [norm_sub_norm_le a b]
  have m := mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (mul_nonneg (sub_nonneg.mpr h) (norm_nonneg _)) lo 2)
    (show 0 ≤ 1+t by linarith)
  have g := mul_lt_mul_of_pos_right test (sq_pos_of_pos (norm_pos_iff.mpr a0))
  linarith only [loss,m,g]

-- The two exact builds can even use different trees. No such lower
-- bound is asserted for a rounded implementation with arbitrary local
-- arithmetic errors. Those errors are accounted for separately.
theorem projected (xs : List Sample) (t u : Rebuild.Tree) (ρ : ℝ)
    (left : Rebuild.serial t = xs.map Sample.original)
    (right : Rebuild.serial u = xs.map Sample.published)
    (h : ∀ s ∈ xs, Valid s) (nz : (Rebuild.build t).a ≠ 0)
    (le : ρ ≤ 1) (test : 1 < (1+sum xs)*(1-ρ)^2) :
    ρ*‖(Rebuild.build t).a‖ < ‖(Rebuild.build t).a-(Rebuild.build u).a‖ := by
  rw [grouped,left] at nz
  rw [grouped,grouped,left,right]
  obtain ⟨pos,loss⟩ := accumulate xs h
  exact unavoidable nz pos le loss test

-- The per-step integer tests in StudyAT supply the hypothesis on S.
-- Check the strict numerical implication with the kernel as well.
theorem view28_loss {t : ℝ}
    (w : (3623416929247624879373660:ℝ)/2^120 ≤ t) :
    1 < (1+t)*(1-1362/10^15)^2 := by
  have h := mul_le_mul_of_nonneg_right (add_le_add_right w (1:ℝ))
    (sq_nonneg (1-(1362:ℝ)/10^15))
  exact lt_of_lt_of_le (by norm_num) h

end
end FractalSharkProofs.ReferenceOrbit.LAv3.ATBias
