module

public import FractalSharkProofs.ReferenceOrbit.Basic
public import Mathlib.Analysis.Complex.Norm
public import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact critical returns and least-period certificates. These are
independent of the finite-precision radius-based rendering cutoff. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.Period

def LeastPeriod (c : ℂ) (p : ℕ) : Prop :=
  0 < p ∧ orbit c p = 0 ∧ ∀ n, 0 < n → n < p → orbit c n ≠ 0

theorem return_shift {c : ℂ} {p : ℕ} (h : orbit c p = 0) (n : ℕ) :
    orbit c (p + n) = orbit c n := by
  induction n with
  | zero => simpa [orbit] using h
  | succ n ih => rw [Nat.add_succ, orbit, orbit, ih]

theorem return_multiple {c : ℂ} {p : ℕ} (h : orbit c p = 0) (k n : ℕ) :
    orbit c (p * k + n) = orbit c n := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Nat.mul_succ, show p * k + p + n = p + (p * k + n) by omega, return_shift h, ih]

theorem least_dvd_return {c : ℂ} {p n : ℕ} (h : LeastPeriod c p) (hn : orbit c n = 0) : p ∣ n := by
  have hd : n % p + p * (n / p) = n := Nat.mod_add_div n p
  have he : orbit c (n % p) = 0 := by
    rw [← return_multiple h.2.1 (n / p) (n % p), Nat.add_comm, hd, hn]
  apply Nat.dvd_of_mod_eq_zero
  by_contra hz
  exact h.2.2 _ (Nat.pos_of_ne_zero hz) (Nat.mod_lt _ h.1) he

theorem of_proper_divisors {c : ℂ} {p : ℕ} (hp : 0 < p) (hr : orbit c p = 0)
    (h : ∀ d, 0 < d → d < p → d ∣ p → orbit c d ≠ 0) : LeastPeriod c p := by
  let returns : ℕ → Prop := fun n => 0 < n ∧ orbit c n = 0
  classical
  have hex : ∃ n, returns n := ⟨p, hp, hr⟩
  let q := Nat.find hex
  have hq : returns q := Nat.find_spec hex
  have hleast : LeastPeriod c q := ⟨hq.1, hq.2, fun n hn hlt hret =>
    Nat.not_le_of_gt hlt (Nat.find_min' hex (show returns n from ⟨hn, hret⟩))⟩
  have hqp : q ≤ p := Nat.find_min' hex (show returns p from ⟨hp, hr⟩)
  have hqeq : q = p := by
    by_contra hne
    exact h q hq.1 (lt_of_le_of_ne hqp hne) (least_dvd_return hleast hr) hq.2
  rwa [hqeq] at hleast

theorem period_two : LeastPeriod (-1) 2 := by
  refine of_proper_divisors (by decide) ?_ ?_
  · norm_num [orbit]
  · intro d hd hl _
    have he : d = 1 := by omega
    rw [he]
    norm_num [orbit]

theorem positive_real_no_return (x : ℝ) (hx : 0 < x) (n : ℕ) :
    0 < (orbit (x : ℂ) (n + 1)).re := by
  have him : ∀ k, (orbit (x : ℂ) k).im = 0 := by
    intro k
    induction k with
    | zero => simp [orbit]
    | succ k ih => simp [orbit, pow_two, Complex.mul_im, ih]
  rw [orbit]
  simp only [pow_two, Complex.add_re, Complex.mul_re, him, Complex.ofReal_re, mul_zero, sub_zero]
  nlinarith only [sq_nonneg (orbit (x : ℂ) n).re, hx]

theorem norm_step_lower (c z : ℂ) :
    ‖z‖ ^ 2 - ‖c‖ ≤ ‖z ^ 2 + c‖ := by
  have h := norm_sub_le (z ^ 2 + c) c
  rw [add_sub_cancel_right, pow_two, Complex.norm_mul, ← pow_two] at h
  rw [show z ^ 2 = z * z from pow_two z]
  linarith only [h]

/-- The exact escape test implies a norm above two when the parameter lies
in the radius-two disk. The represented comparison needs an enclosure
before applying this result. -/
theorem escape_above_two {c z : ℂ} (hc : ‖c‖ ≤ 2) (h : 256 < ‖z + c‖ ^ 2) : 2 < ‖z‖ := by
  by_contra hz
  have hsize : ‖z + c‖ ≤ 16 := by
    have hbound := norm_add_le z c
    linarith only [hbound, hc, le_of_not_gt hz]
  have hs := pow_le_pow_left₀ (norm_nonneg _) hsize 2
  norm_num at hs
  linarith only [hs, h]

theorem escaped_growth (c : ℂ) (start : ℕ) (hc : ‖c‖ ≤ 2) (hs : 2 < ‖orbit c start‖) :
    ∀ n : ℕ, ‖orbit c start‖ + (n : ℝ) * (‖orbit c start‖ - 2) ≤ ‖orbit c (start + n)‖ := by
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
    have hnonneg := mul_nonneg (Nat.cast_nonneg n : 0 ≤ (n : ℝ)) (sub_pos.mpr hs).le
    have hbase : ‖orbit c start‖ ≤ ‖orbit c (start + n)‖ := by linarith only [ih, hnonneg]
    have h := norm_step_lower c (orbit c (start + n))
    have hinc := mul_nonneg (norm_nonneg (orbit c (start + n)))
      (show 0 ≤ ‖orbit c (start + n)‖ - 2 by linarith only [hbase, hs])
    rw [← Nat.add_assoc start n 1,
      show orbit c (start + n + 1) = orbit c (start + n) ^ 2 + c from rfl, Nat.cast_succ]
    nlinarith only [hc, hs, ih, hbase, h, hinc]

theorem certified_escape {c : ℂ} {start : ℕ} {shadowSize allowance : ℝ}
    (hc : ‖c‖ ≤ 2) (hsize : |shadowSize - ‖orbit c start + c‖ ^ 2| ≤ allowance)
    (hgap : 256 + allowance < shadowSize) :
    2 < ‖orbit c start‖ ∧
      ∀ n : ℕ, ‖orbit c start‖ + (n : ℝ) * (‖orbit c start‖ - 2) ≤ ‖orbit c (start + n)‖ := by
  have hs : 2 < ‖orbit c start‖ :=
    escape_above_two hc (by linarith only [(abs_le.mp hsize).2, hgap])
  exact ⟨hs, escaped_growth c start hc hs⟩

private noncomputable def cubicOrbit (x : ℝ) : ℝ := x ^ 4 + 2 * x ^ 3 + x ^ 2 + x

private theorem orbit_three_real (x : ℝ) : orbit (x : ℂ) 3 = (cubicOrbit x : ℂ) := by
  apply Complex.ext <;>
    simp [orbit, cubicOrbit, pow_succ, Complex.mul_re, Complex.mul_im]
  ring

/-- A one-picounit interval for the real period-three center. The signs are
checked as exact rational inequalities by the kernel. -/
theorem period_three_center :
    ∃ x : ℝ, x ∈ Set.Icc (-1754877666247 / 10 ^ 12) (-1754877666246 / 10 ^ 12) ∧
      LeastPeriod (x : ℂ) 3 := by
  let a : ℝ := -1754877666247 / 10 ^ 12
  let b : ℝ := -1754877666246 / 10 ^ 12
  have hcont : Continuous cubicOrbit := by unfold cubicOrbit; fun_prop
  have h : 0 ∈ Set.Icc (cubicOrbit b) (cubicOrbit a) := by norm_num [a, b, cubicOrbit]
  obtain ⟨x, hx, hroot⟩ := intermediate_value_Icc' (show a ≤ b by norm_num [a, b])
    hcont.continuousOn h
  refine ⟨x, hx, of_proper_divisors (by decide) ?_ ?_⟩
  · rw [orbit_three_real, hroot, Complex.ofReal_zero]
  · intro d hd hlt hdiv
    have hd' : d = 1 := by
      have hdvd : d ≠ 2 := by intro he; rw [he] at hdiv; exact (by decide : ¬ 2 ∣ 3) hdiv
      omega
    rw [hd', orbit, orbit, zero_pow (by decide : (2 : ℕ) ≠ 0), zero_add]
    intro he
    have hreal := congrArg Complex.re he
    simp at hreal
    have hxb := hx.2
    norm_num [b] at hxb
    linarith

end FractalSharkProofs.ReferenceOrbit.GPU.Period
