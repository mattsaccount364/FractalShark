module
public import FractalSharkProofs.ReferenceOrbit.QuadraticRow
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.QA
open LAv2Acceptance LAv2Handoff LAv2Omission
noncomputable section

/-- D and H bound the first and second homogeneous parts on the original box. -/
def first (r : Row) (P C : ℝ) := norm1 r.a*P+norm1 r.b*C
def second (r : Row) (P C : ℝ) := norm1 r.u*P^2+norm1 r.v*P*C+norm1 r.w*C^2

theorem parts (r : Row) (p q : ℂ) {s P C : ℝ}
    (hp : norm1 p ≤ s*P) (hq : norm1 q ≤ s*C) :
    norm1 (r.lin p q) ≤ s*first r P C ∧ norm1 (r.quad p q) ≤ s^2*second r P C := by
  have mul (x y : ℂ) {a b : ℝ} (hx : norm1 x ≤ a) (hy : norm1 y ≤ b) :
      norm1 (x*y) ≤ a*b :=
    (norm1_mul_le x y).trans (mul_le_mul hx hy (norm1_nonneg _) ((norm1_nonneg _).trans hx))
  constructor
  · unfold Row.lin first
    exact (norm1_add_le _ _).trans ((add_le_add (mul _ _ le_rfl hp)
      (mul _ _ le_rfl hq)).trans (le_of_eq (by ring)))
  · unfold Row.quad second
    rw [pow_two p,pow_two q]
    refine (norm1_add_le _ _).trans ((add_le_add ((norm1_add_le _ _).trans
      (add_le_add (mul _ _ le_rfl (mul _ _ hp hp)) (mul _ _ (mul _ _ le_rfl hp) hq)))
      (mul _ _ le_rfl (mul _ _ hq hq))).trans (le_of_eq ?_))
    ring

def envelope (z : ℕ → ℂ) (P C : ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 =>
    let d := first (build z n) P C
    let h := second (build z n) P C
    let e := envelope z P C n
    (2*(norm1 (z (n+1))+d+h)+e)*e+(2*d+h)*h

def error (z : ℕ → ℂ) (x q : ℂ) (n : ℕ) :=
  exactDelta z x q (n+1)-(build z n).eval (prepare (z 0) x) q

theorem propagate (z : ℕ → ℂ) (x q : ℂ) (n : ℕ) :
    let p := prepare (z 0) x
    let l := (build z n).lin p q
    let h := (build z n).quad p q
    let e := error z x q n
    error z x q (n+1) = (2*z (n+1)+2*l+2*h+e)*e+(2*l+h)*h := by
  intro p l h e
  unfold error
  rw [exactDelta,build,Row.eval,(recurrence _ _ _ _).1,(recurrence _ _ _ _).2]
  unfold e error Row.eval h l p
  ring

theorem scaled_step (z l h e : ℂ) {s D H E : ℝ} (hs : 0 ≤ s) (ho : s ≤ 1)
    (hd : 0 ≤ D) (hh : 0 ≤ H) (he : 0 ≤ E)
    (a : norm1 l ≤ s*D) (b : norm1 h ≤ s^2*H) (c : norm1 e ≤ s^3*E) :
    norm1 ((2*z+2*l+2*h+e)*e+(2*l+h)*h) ≤
      s^3*((2*(norm1 z+D+H)+E)*E+(2*D+H)*H) := by
  have hz := norm1_nonneg z
  have a' := a.trans (mul_le_of_le_one_left hd ho)
  have b' := b.trans (mul_le_mul_of_nonneg_right (show s^2 ≤ s by nlinarith) hh)
  have b'' := b'.trans (mul_le_of_le_one_left hh ho)
  have c' := c.trans (mul_le_of_le_one_left he (pow_le_one₀ hs ho))
  have f : norm1 (2*z+2*l+2*h+e) ≤ 2*(norm1 z+D+H)+E := by
    refine (norm1_add_le _ _).trans ((add_le_add ((norm1_add_le _ _).trans
      (add_le_add (norm1_add_le _ _) le_rfl)) le_rfl).trans ?_)
    linarith only [a',b'',c',norm1_double_le z,norm1_double_le l,norm1_double_le h]
  have g : norm1 (2*l+h) ≤ s*(2*D+H) := by
    refine (norm1_add_le _ _).trans ?_
    linarith only [a,b',norm1_double_le l]
  refine (norm1_add_le _ _).trans ((add_le_add
    ((norm1_mul_le _ _).trans (mul_le_mul f c (norm1_nonneg _) (by positivity)))
    ((norm1_mul_le _ _).trans (mul_le_mul g b (norm1_nonneg _) (by positivity)))).trans ?_)
  exact le_of_eq (by ring)

/-- Complete nonlinear remainder, including feedback of all earlier omissions. -/
theorem cubic (z : ℕ → ℂ) (x q : ℂ) {s P C : ℝ}
    (hs : 0 ≤ s) (ho : s ≤ 1) (hp : 0 ≤ P) (hc : 0 ≤ C)
    (p : norm1 (prepare (z 0) x) ≤ s*P) (c : norm1 q ≤ s*C) (n : ℕ) :
    0 ≤ envelope z P C n ∧ norm1 (error z x q n) ≤ s^3*envelope z P C n := by
  induction n with
  | zero =>
    have h : error z x q 0 = 0 := by
      simp only [error,exactDelta,prepare,build,seed,Row.eval,Row.lin,Row.quad]
      ring
    simp [h,envelope,norm1_zero]
  | succ n ih =>
    have d : 0 ≤ first (build z n) P C := add_nonneg
      (mul_nonneg (norm1_nonneg _) hp) (mul_nonneg (norm1_nonneg _) hc)
    have v : 0 ≤ second (build z n) P C := add_nonneg (add_nonneg
      (mul_nonneg (norm1_nonneg _) (sq_nonneg _))
      (mul_nonneg (mul_nonneg (norm1_nonneg _) hp) hc))
      (mul_nonneg (norm1_nonneg _) (sq_nonneg _))
    have hz := norm1_nonneg (z (n+1))
    have he := ih.1
    obtain ⟨a,b⟩ := parts (build z n) _ _ p c
    rw [propagate,envelope]
    exact ⟨by positivity, scaled_step _ _ _ _ hs ho d v he a b ih.2⟩

/-- Each halving buys a factor eight in the ideal local certificate. -/
def shift {α : Type} [Semiring α] [PartialOrder α] [FloorSemiring α] [Div α]
    (bound budget : α) := Nat.clog 8 ⌈bound/budget⌉₊

theorem shift_iff {α : Type} [Field α] [LinearOrder α] [IsStrictOrderedRing α]
    [FloorSemiring α] {S eps : α} (he : 0 < eps) (m : ℕ) :
    shift S eps ≤ m ↔ ((1/2 : α)^m)^3*S ≤ eps := by
  rw [shift,Nat.clog_le_iff_le_pow (by decide : 1 < 8),Nat.ceil_le,Nat.cast_pow]
  norm_num only [Nat.cast_ofNat]
  rw [div_le_iff₀ he,← pow_mul,Nat.mul_comm,pow_mul,show (1/2 : α)^3=1/8 by norm_num,
    div_pow,one_pow,div_mul_eq_mul_div,one_mul,div_le_iff₀ (by positivity : (0:α)<8^m),mul_comm eps]

theorem tighter {S lo hi : ℝ} (h : 0 ≤ S) (p : 0 < lo) (le : lo ≤ hi) :
    shift S hi ≤ shift S lo :=
  Nat.clog_mono_right 8 (Nat.ceil_mono (div_le_div_of_nonneg_left h p le))

theorem all_prefixes (z : ℕ → ℂ) (x q : ℂ) {P C eps : ℝ} (hp : 0 ≤ P) (hc : 0 ≤ C)
    (he : 0 < eps) (n : ℕ) :
    let S := prefixMaximum (envelope z P C) n
    let s := (1/2 : ℝ)^shift S eps
    0 < s ∧ (norm1 (prepare (z 0) x) ≤ s*P → norm1 q ≤ s*C →
      ∀ i ≤ n, norm1 (error z x q i) ≤ eps) := by
  intro S s
  have pos : 0 < s := by unfold s; positivity
  refine ⟨pos,fun p c i hi => ?_⟩
  have h := cubic z x q pos.le (dyadicMultiplier_le_one _) hp hc p c i
  exact h.2.trans ((mul_le_mul_of_nonneg_left (le_prefixMaximum _ hi) (by positivity : 0 ≤ s^3)).trans
    ((shift_iff he _).mp (le_refl (shift S eps))))

end
end FractalSharkProofs.ReferenceOrbit.QA
