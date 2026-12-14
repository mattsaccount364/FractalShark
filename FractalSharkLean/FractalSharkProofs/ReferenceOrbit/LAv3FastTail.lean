module

public import FractalSharkProofs.ReferenceOrbit.LAv3Pipeline
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Same-format scalar fast path. The update, reference load, and all
ambiguous decisions retain the original evaluator. No new table field. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.FastTail
open LAv2Handoff ScalarRebase
noncomputable section

def Bin (x : ℂ) (e : ℤ) : Prop :=
  (2:ℝ)^e ≤ chebyshev x ∧ chebyshev x < (2:ℝ)^(e+1)

/-- A zero is recognized by its mantissa, independently of its exponent. -/
def Screen (z d : ℂ) (e : ℤ) : Prop :=
  Bin z e ∧ e ≤ 2 ∧ (d = 0 ∨ ∃ f, Bin d f ∧ f+3 ≤ e)

theorem window {z d : ℂ} {e : ℤ} (pass : Screen z d e) :
    let u := (2:ℝ)^e
    0 < u ∧ u ≤ 4 ∧ u ≤ chebyshev z ∧ chebyshev z ≤ 2*u ∧ chebyshev d ≤ u/4 := by
  obtain ⟨⟨lo,hi⟩,top,gap⟩ := pass
  refine ⟨by positivity, ?_, lo, ?_, ?_⟩
  · exact (zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2) top).trans (by norm_num)
  · rw [zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), zpow_one, mul_comm] at hi
    exact hi.le
  · rcases gap with rfl | ⟨f,hf,h⟩
    · simp [chebyshev]; positivity
    · apply hf.2.le.trans
      rw [le_div_iff₀ (by norm_num : (0:ℝ) < 4), show (4:ℝ) = 2^(2:ℤ) by norm_num,
        ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
      exact zpow_le_zpow_right₀ (by norm_num) (by omega)

theorem triangle (x y : ℂ) : chebyshev (x+y) ≤ chebyshev x + chebyshev y := by
  unfold chebyshev
  exact max_le ((abs_add_le _ _).trans (add_le_add (le_max_left _ _) (le_max_left _ _)))
    ((abs_add_le _ _).trans (add_le_add (le_max_right _ _) (le_max_right _ _)))

theorem square (x : ℂ) :
    chebyshev x ^ 2 ≤ Complex.normSq x ∧ Complex.normSq x ≤ 2 * chebyshev x ^ 2 := by
  have h₁ := pow_le_pow_left₀ (abs_nonneg x.re) (le_max_left |x.re| |x.im|) 2
  have h₂ := pow_le_pow_left₀ (abs_nonneg x.im) (le_max_right |x.re| |x.im|) 2
  rw [sq_abs] at h₁ h₂
  rw [Complex.normSq_apply, chebyshev]
  constructor
  · rcases le_total |x.re| |x.im| with h | h
    · rw [max_eq_right h, sq_abs]; nlinarith [sq_nonneg x.re]
    · rw [max_eq_left h, sq_abs]; nlinarith [sq_nonneg x.im]
  · nlinarith

/-- Independent local tolerances are intentionally loose. They apply to
the reconstruction and norm implementations that would have executed.
No condition on the accuracy of d relative to the true orbit is needed. -/
structure Accuracy (a : Arithmetic) (z d : ℂ) (u : ℝ) : Prop where
  add : chebyshev (a.reconstruct z d - (z+d)) ≤ u / 8
  mag : |a.normSq (a.reconstruct z d) - Complex.normSq (a.reconstruct z d)| ≤ u^2/16
  delta : |a.normSq d - Complex.normSq d| ≤ u^2/16

theorem exact_accuracy (z d : ℂ) (u : ℝ) (hu : 0 ≤ u) : Accuracy exact z d u := by
  constructor <;> simp [exact, chebyshev] <;> positivity

theorem safe {a : Arithmetic} {z d : ℂ} {e : ℤ}
    (pass : Screen z d e) (ok : Accuracy a z d (2^e)) :
    a.normSq (a.reconstruct z d) ≤ 256 ∧ a.normSq d ≤ a.normSq (a.reconstruct z d) := by
  let u := (2:ℝ)^e
  let x := a.reconstruct z d
  let err := x-(z+d)
  obtain ⟨hp,hu,hlo,hhi,hd⟩ := window pass
  have he : chebyshev err ≤ u/8 := ok.add
  have neg (v : ℂ) : chebyshev (-v) = chebyshev v := by simp [chebyshev]
  have h₁ := triangle x (-d)
  have h₂ := triangle (x + -d) (-err)
  rw [neg] at h₁
  rw [show x + -d + -err = z by unfold err; ring, neg] at h₂
  have h₃ := triangle (z+d) err
  rw [show z+d+err = x by unfold err; ring] at h₃
  have low : 5*u/8 ≤ chebyshev x := by linarith only [h₁,h₂,he,hd,hlo]
  have high : chebyshev x ≤ 19*u/8 := by linarith only [h₃,he,hd,hhi,triangle z d]
  have hn (y : ℂ) : 0 ≤ chebyshev y := (abs_nonneg _).trans (le_max_left _ _)
  have hl := (pow_le_pow_left₀ (by positivity) low 2).trans (square x).1
  have hh := (square x).2.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (hn _) high 2) (by norm_num))
  have hdd := (square d).2.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (hn _) hd 2) (by norm_num))
  obtain ⟨hxl,hxu⟩ := abs_le.mp ok.mag
  have hdu := (abs_le.mp ok.delta).2
  constructor
  · nlinarith only [hh,hxu,pow_le_pow_left₀ hp.le hu 2]
  · nlinarith only [hl,hxl,hdd,hdu,sq_nonneg u]

variable {p : Prefix} {a : Arithmetic} {dc : ℂ}

/-- The shortcut never consumes a terminal reference. A failed vote may
force every lane down the slow path without affecting any result. -/
structure Policy (p : Prefix) (a : Arithmetic) (dc : ℂ) where
  take : ScalarRebase.State p → Bool
  proof : ∀ s, take s = true →
    s.cursor.val+1 < p.last ∧ ∃ e : ℤ,
      Screen (p.sample s.cursor.succ) (nextDelta a dc s) e ∧
      Accuracy a (p.sample s.cursor.succ) (nextDelta a dc s) (2^e)

def loop (q : Policy p a dc) : ℕ → ScalarRebase.State p → Result p
  | 0,s => .limit s
  | n+1,s =>
    if h : q.take s = true then
      loop q n ⟨s.iteration+1, ⟨s.cursor.val+1,(q.proof s h).1⟩, nextDelta a dc s⟩
    else if 256 < a.normSq (evaluated a dc s) then .escape s (evaluated a dc s)
    else loop q n (commit a dc s)

/-- Equality of full finite runs, including the final state or attempted
escape. Valid even if a previous LA jump has already introduced error. -/
theorem identical (q : Policy p a dc) (n : ℕ) (s : ScalarRebase.State p) :
    loop q n s = ScalarRebase.run a dc n s := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    rw [loop, ScalarRebase.run]
    split
    next h =>
      obtain ⟨live,e,test,ok⟩ := q.proof s h
      have hs := safe test ok
      have hn : ¬shouldRebase a dc s :=
        not_or_intro (not_lt.mpr hs.2) live.ne
      have go : ¬a.normSq (evaluated a dc s) > 256 := not_lt.mpr hs.1
      rw [ite_eq_right go, ih, commit, dite_eq_right hn]
    next => simp only [ih]

end

/-- Only unanimous active passes retire the expensive path in the SIMT
model. Prices include the check on misses and the branch on every pass. -/
def saves (passes hits check removed : ℕ) : Prop := passes*check < hits*removed

theorem minimum_hits (passes check removed hits : ℕ) (h : 0 < removed) :
    saves passes hits check removed ↔ passes*check/removed + 1 ≤ hits := by
  rw [saves, ← Nat.div_lt_iff_lt_mul h]
  rfl

theorem no_gain (passes hits check removed : ℕ) (h : hits ≤ passes) (bad : removed ≤ check) :
    ¬saves passes hits check removed := not_lt.mpr (Nat.mul_le_mul h bad)

end FractalSharkProofs.ReferenceOrbit.LAv3.FastTail
