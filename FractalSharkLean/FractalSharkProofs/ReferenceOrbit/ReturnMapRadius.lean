module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapGeometry
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Separate the disk used for copying finite points from a larger disk used
only to bound a polynomial remainder. A single scan suffices. No property
of a finite orbit at the edge of the larger disk is required. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ReturnMapRadius
noncomputable section
open InterpolatedReturnMap ReturnMapGeometry
open scoped Classical

/-- Increase the majorant by one additive share d per row. The condition
on the relative variation pays for the extra quadratic term. -/
theorem grow {H V V' a d L ν : ℝ} (factor : 1 ≤ a) (cap : a ≤ 2*L)
    (step : 0 ≤ d) (v : 0 ≤ V) (noise : 0 ≤ ν)
    (small : 2*L^2*V ≤ d*H) (ordinary : (2*H+V)*V + 2*ν ≤ V') :
    (2*H+a*V)*(a*V)+ν ≤ (a+d)*V' := by
  have aa : a*a ≤ (2*L)*(2*L) :=
    mul_le_mul cap cap (by linarith) (by linarith)
  have sq := mul_le_mul_of_nonneg_right aa (sq_nonneg V)
  have high := mul_le_mul_of_nonneg_right small v
  have nonneg : 0 ≤ a+d := by linarith
  refine le_trans ?_ (mul_le_mul_of_nonneg_left ordinary nonneg)
  linarith only [sq,high,mul_nonneg nonneg (sq_nonneg V),
    mul_le_mul_of_nonneg_right (show 1 ≤ a+d by linarith) noise,noise]

variable {P : Profile} {z : ℕ → ℂ} {c t : ℂ} {ν R L : ℝ} {p n : ℕ}

/-- Enough room for the larger analytic disk can be read from the largest
binary exponent of V/H. For p points the enlargement uses at most p equal
shares of L, including the first one at the initial row. -/
def Room (P : Profile) (p : ℕ) (L : ℝ) : Prop :=
  1 ≤ L ∧ ∀ j, 1 ≤ j → j < p → 2*L*p*P.variation j ≤ P.upper j

theorem wider (run : Trace c z ν n) (last : p ≤ n)
    (scan : Scanned P z R ν p) (pos : 0 < R) (room : Room P p L) :
    Weighted (L*R) (fun x => block c x p - z p) (2*L*P.variation p) := by
  obtain ⟨one, small⟩ := room
  have pp : (0:ℝ) < p := by exact_mod_cast scan.positive
  have lp : 0 < L := by linarith
  let d := L / p
  have nonneg : 0 ≤ d := by unfold d; positivity
  have shares : (p:ℝ)*d = L := by unfold d; field_simp
  let a (j : ℕ) : ℝ := L + j*d
  have above (j : ℕ) : 1 ≤ a j := by
    exact one.trans (le_add_of_nonneg_right (by positivity))
  have below {j : ℕ} (hj : j ≤ p) : a j ≤ 2*L := by
    have h := mul_le_mul_of_nonneg_right (show (j:ℝ) ≤ p by exact_mod_cast hj) nonneg
    unfold a
    linarith
  have first : 0 ≤ P.variation 1 := (by linarith [scan.first,run.nonneg])
  have rows : ∀ j, 1 ≤ j → j ≤ p → 0 ≤ P.variation j ∧
      Weighted (L*R) (fun x => block c x j - z j) (a j*P.variation j) := by
    intro j
    induction j with
    | zero => omega
    | succ j ih =>
      intro low high
      cases j with
      | zero =>
        have h := run.step 0 (by omega)
        simp only [run.start,zero_mul,zero_add] at h
        refine ⟨first,?_⟩
        rw [show (fun x => block c x (0+1) - z (0+1)) = (fun x => x+(c-z 1))
          by funext x; rw [block]; ring]
        refine .up (.add .input (.const _)) ?_
        have hL : L ≤ a 1 := le_add_of_nonneg_right (by positivity)
        linarith only [h,mul_le_mul_of_nonneg_left scan.first lp.le,
          mul_le_mul_of_nonneg_right hL first,run.nonneg,mul_le_mul_of_nonneg_right one run.nonneg]
      | succ j =>
        obtain ⟨v, prev⟩ := ih (by omega) (by omega)
        have bound := scan.upper (j+1) (by omega) high
        have ord := scan.variation (j+1) (by omega) high
        have hnn := (norm_nonneg _).trans bound
        have noise := run.nonneg
        refine ⟨le_trans (by positivity) ord, ?_⟩
        let h := z (j+1)
        let f := fun x => block c x (j+1)
        have eq : (fun x => block c x (j+1+1) - z (j+1+1)) =
            (fun x => (h+h+(f x-h))*(f x-h)+(h*h+c-z (j+1+1))) := by
          funext x; unfold h f; rw [block]; ring
        rw [eq]
        have twice : Weighted (L*R) (fun _ => h+h) (2*P.upper (j+1)) :=
          .up (.const _) ((norm_add_le _ _).trans (by unfold h; linarith))
        refine .up (.add (.mul (.add twice prev) prev) (.const _)) ?_
        have space := mul_le_mul_of_nonneg_left (small (j+1) (by omega) high) nonneg
        have localRoom : 2*L^2*P.variation (j+1) ≤ d*P.upper (j+1) := by
          convert space using 1
          rw [show d * (2 * L * p * P.variation (j+1)) =
            2*L*(p*d)*P.variation (j+1) by ring, shares]; ring
        rw [show a (j+1+1) = a (j+1) + d by unfold a; push_cast; ring]
        exact (add_le_add le_rfl (run.step (j+1) (by omega))).trans
          (grow (above _) (below (by omega)) nonneg v noise localRoom ord)
  obtain ⟨v, result⟩ := rows p scan.positive le_rfl
  exact .up result (mul_le_mul_of_nonneg_right (below le_rfl) v)

/-- The zero node and the k nonzero nodes give k+1 inverse radii.
The variation grew by at most 2L, so the old product can be scaled
by 2/L^k without evaluating a second polynomial. -/
theorem saving (D : ℝ) {xs : Finset ℂ} {k : ℕ} (card : xs.card = k+1)
    (t : ℂ) (positive : 0 < L) :
    2*L*D * ∏ i ∈ xs, (2*‖t-i‖/(L*R)) =
      2 * (D * ∏ i ∈ xs, (2*‖t-i‖/R)) / L^k := by
  simp only [Finset.prod_div_distrib, Finset.prod_const, card, mul_pow, pow_succ]
  rw [div_eq_mul_inv,div_eq_mul_inv,div_eq_mul_inv]
  simp only [mul_inv_rev]
  have cancel : L * L⁻¹ = 1 := mul_inv_cancel₀ positive.ne'
  linear_combination 2 * D * (∏ i ∈ xs, 2*‖t-i‖) * R⁻¹ * (R^k)⁻¹ * (L^k)⁻¹ * cancel

/-- The scan can check the worst exponent gap without ever forming a
ratio. Suppose 2^a ≤ H, V < 2^(b+1), p ≤ 2^w. Then a-b-w-2 spare
bits of radius suffice, independent of the number of table entries. -/
theorem exponent_room {a b w h : ℤ} {H V : ℝ} (upper : (2:ℝ)^a ≤ H)
    (variation : V < (2:ℝ)^(b+1)) (nonneg : 0 ≤ V) (rows : (p:ℝ) ≤ 2^w)
    (spare : h ≤ a - b - w - 2) :
    2*(2:ℝ)^h*p*V ≤ H := by
  refine le_trans ?_ upper
  calc
    _ ≤ 2*(2:ℝ)^h*2^w*2^(b+1) :=
      mul_le_mul (mul_le_mul_of_nonneg_left rows (by positivity)) variation.le nonneg
        (by positivity)
    _ = (2:ℝ)^((h+1)+w+(b+1)) := by
      simp only [zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), zpow_one]
      ring
    _ ≤ _ := zpow_le_zpow_right₀ (by norm_num) (by omega)

/-- The checked budget can use either the original radius or a
strictly larger one satisfying the low-cost ratio test. The inputs,
weights, trajectory transfer and component checks are unchanged. -/
inductive Allowance (P : Profile) (p : ℕ) (R : ℝ) (xs : Finset ℂ) (t : ℂ)
    (cost added : ℝ) : Prop where
  | ordinary (paid : cost + P.variation p * ∏ i ∈ xs, (2*‖t-i‖/R) ≤ added)
  | enlarged (L : ℝ) (k : ℕ) (card : xs.card = k+1) (room : Room P p L)
      (paid : cost + 2 * (P.variation p * ∏ i ∈ xs, (2*‖t-i‖/R)) / L^k ≤ added)

theorem Allowance.enclosed {xs : Finset ℂ} {cost added : ℝ} {q : ℂ}
    (bill : Allowance P p R xs t cost added)
    (run : Trace c z ν n) (last : p ≤ n)
    (scan : Scanned P z R ν p) (pos : 0 < R) (zero : (0:ℂ) ∈ xs)
    (target : ‖t‖ ≤ R) (nodes : ∀ i ∈ xs, ‖i‖ ≤ R/2)
    (original : Weighted R (fun u => block c u p - z p) (P.variation p))
    (data : Accumulate (fun u => block c u p) xs t (xs.erase 0) q cost) :
    ‖q-block c t p‖ ≤ added := by
  cases bill with
  | ordinary paid => exact (endpoint_error zero pos target nodes original data).trans paid
  | enlarged L k card room paid =>
    have lp : 0 < L := lt_of_lt_of_le zero_lt_one room.1
    have le : R ≤ L*R := le_mul_of_one_le_left pos.le room.1
    have inside (i) (hi : i ∈ xs) : ‖i‖ ≤ L*R/2 := (nodes i hi).trans (by linarith)
    have est := endpoint_error zero (mul_pos lp pos) (target.trans le) inside
      (wider run last scan pos room) data
    rw [saving _ card _ lp] at est
    exact est.trans paid


end
end FractalSharkProofs.ReferenceOrbit.ReturnMapRadius
