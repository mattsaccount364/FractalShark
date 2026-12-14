module
public import FractalSharkProofs.ReferenceOrbit.LAv2Displacement
public import FractalSharkProofs.ReferenceOrbit.Schedule
import Mathlib.Analysis.Complex.Basic
import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! A local inverse for a *finite critical-orbit endpoint*. The time and
target are fixed. No global injectivity or equality of escape counts follows. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.EndpointDisk
noncomputable section

def rem (c : ℂ) (n : ℕ) (x : ℂ) :=
  orbit (c+x) n - orbit c n - exactDerivative c n * x

def lip (c : ℂ) (r : ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 => 2*‖orbit c n‖*lip c r n + 2*r*(‖exactDerivative c n‖+lip c r n)^2

theorem zero (c : ℂ) (n : ℕ) : rem c n 0 = 0 := by simp [rem]

theorem difference (c : ℂ) {r : ℝ} (hr : 0 ≤ r) (n : ℕ) :
    0 ≤ lip c r n ∧ ∀ x y : ℂ, ‖x‖ ≤ r → ‖y‖ ≤ r →
      ‖rem c n x - rem c n y‖ ≤ lip c r n * ‖x-y‖ := by
  induction n with
  | zero => simp [lip,rem,orbit,exactDerivative]
  | succ n ih =>
    obtain ⟨hk,h⟩ := ih
    let f (x : ℂ) := orbit (c+x) n - orbit c n
    let a := ‖exactDerivative c n‖+lip c r n
    have ha : 0 ≤ a := by unfold a; positivity
    have df (x y : ℂ) (hx : ‖x‖ ≤ r) (hy : ‖y‖ ≤ r) : ‖f x-f y‖ ≤ a*‖x-y‖ := by
      rw [show f x-f y = exactDerivative c n*(x-y)+(rem c n x-rem c n y) by
        unfold f rem; ring,show a = ‖exactDerivative c n‖+lip c r n from rfl,add_mul,← norm_mul]
      exact (norm_add_le _ _).trans (add_le_add le_rfl (h x y hx hy))
    have bound (x : ℂ) (hx : ‖x‖ ≤ r) : ‖f x‖ ≤ a*r := by
      have l := df x 0 hx (by simpa)
      rw [show f 0=0 by simp [f],sub_zero,sub_zero] at l
      exact l.trans (mul_le_mul_of_nonneg_left hx ha)
    rw [lip]
    refine ⟨by positivity,fun x y hx hy => ?_⟩
    rw [show rem c (n+1) x - rem c (n+1) y =
      2*orbit c n*(rem c n x-rem c n y)+(f x+f y)*(f x-f y) by
        simp only [rem,f,orbit,exactDerivative]; ring]
    apply (norm_add_le _ _).trans
    simp only [norm_mul,show ‖(2:ℂ)‖ = 2 by norm_num]
    exact (add_le_add (mul_le_mul_of_nonneg_left (h _ _ hx hy) (by positivity))
      (mul_le_mul ((norm_add_le _ _).trans (add_le_add (bound x hx) (bound y hy)))
        (df x y hx hy) (norm_nonneg _) (by positivity))).trans (le_of_eq (by unfold a; ring))

/-- The correction map divides by the exact derivative. The recursive
Lipschitz certificate supplies both a self-map and a strict contraction. -/
theorem inverse (c e : ℂ) (n : ℕ) {r : ℝ} (hr : 0 ≤ r)
    (small : lip c r n < ‖exactDerivative c n‖)
    (fits : ‖e‖ + lip c r n*r ≤ r*‖exactDerivative c n‖) :
    ∃ x : ℂ, ‖x‖ ≤ r ∧ orbit (c+x) n = orbit c n + e := by
  obtain ⟨hk,h⟩ := difference c hr n
  have hd := hk.trans_lt small
  let s := Metric.closedBall (0:ℂ) r
  have mem (x : ℂ) : x ∈ s ↔ ‖x‖ ≤ r := by simp [s,Metric.mem_closedBall]
  let f (x : ℂ) := (e-rem c n x)/exactDerivative c n
  have maps : Set.MapsTo f s s := by
    intro x hx
    apply (mem _).mpr
    rw [show f x = (e-rem c n x)/exactDerivative c n from rfl,norm_div,div_le_iff₀ hd]
    have l := h x 0 ((mem x).mp hx) (by simpa)
    rw [zero,sub_zero,sub_zero] at l
    exact (norm_sub_le _ _).trans ((add_le_add le_rfl
      (l.trans (mul_le_mul_of_nonneg_left ((mem x).mp hx) hk))).trans fits)
  let k : NNReal := ⟨lip c r n/‖exactDerivative c n‖,by positivity⟩
  have contract : ContractingWith k (maps.restrict f s s) := by
    refine ⟨?_,lipschitzWith_iff_dist_le_mul.mpr ?_⟩
    · change lip c r n/‖exactDerivative c n‖ < 1
      exact (div_lt_one hd).mpr small
    intro x y
    change dist (f x.val) (f y.val) ≤ lip c r n/‖exactDerivative c n‖ * dist x.val y.val
    rw [dist_eq_norm,dist_eq_norm]
    unfold f
    rw [← sub_div,sub_sub_sub_cancel_left, norm_div,div_mul_eq_mul_div]
    rw [norm_sub_rev (rem c n y.val)]
    exact div_le_div_of_nonneg_right (h _ _ ((mem _).mp x.property)
      ((mem _).mp y.property)) hd.le
  obtain ⟨x,hx,fix,_⟩ := ContractingWith.exists_fixedPoint' Metric.isClosed_closedBall.isComplete
    maps contract ((mem 0).mpr (by simpa)) (edist_ne_top _ _)
  have eq := (div_eq_iff (norm_pos_iff.mp hd)).mp (show f x=x from fix)
  refine ⟨x,(mem _).mp hx,?_⟩
  unfold rem at eq
  linear_combination -eq

theorem pixels (c output : ℂ) (n : ℕ) {r pitchX pitchY budget : ℝ} (hr : 0 ≤ r)
    (hx : 0 < pitchX) (hy : 0 < pitchY)
    (small : lip c r n < ‖exactDerivative c n‖)
    (err : ‖output - orbit c n‖ ≤ budget)
    (fits : budget + lip c r n*r ≤ r*‖exactDerivative c n‖) :
    ∃ x : ℂ, orbit (c+x) n = output ∧
      |(LAv2Displacement.screenShift pitchX pitchY x).1| ≤ r/pitchX ∧
      |(LAv2Displacement.screenShift pitchX pitchY x).2| ≤ r/pitchY := by
  obtain ⟨x,l,e⟩ := inverse c (output-orbit c n) n hr small ((add_le_add err le_rfl).trans fits)
  refine ⟨x,by simpa using e,?_,?_⟩
  · simp only [LAv2Displacement.screenShift,abs_div,abs_of_pos hx]
    exact div_le_div_of_nonneg_right ((Complex.abs_re_le_norm x).trans l) hx.le
  · simp only [LAv2Displacement.screenShift,abs_div,abs_neg,abs_of_pos hy]
    exact div_le_div_of_nonneg_right ((Complex.abs_im_le_norm x).trans l) hy.le

end
end FractalSharkProofs.ReferenceOrbit.EndpointDisk
