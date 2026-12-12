module

public import FractalSharkProofs.ReferenceOrbit.LAv3Certificate
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open LAv2Handoff
noncomputable section

/-- Construction scans the represented prefixes once. The final charge includes
evaluation and, for a rebase, reconstruction. It never enters an interior step. -/
structure RowData where
  step : ℕ → Update
  P : ℝ
  C : ℝ
  R : ℝ
  length : ℕ
  charge : ℝ

namespace RowData
variable (d : RowData)
def partialForm : ℕ → Form
  | 0 => ⟨0,1,0,0⟩
  | n+1 => advance (d.step n) d.P d.C d.R (partialForm n)

def peak : ℕ → Form
  | 0 => guard d.P d.C d.R
  | n+1 => (peak n).join (d.partialForm (n+1))

def endpoint : Form :=
  let w := d.partialForm d.length
  {w with f := w.f+d.charge}

def maximum := (d.peak d.length).join d.endpoint

theorem covers (hr : 0 ≤ d.R) {x p q : ℝ} (hx : 0 ≤ x) (n : ℕ) :
    (guard d.P d.C d.R).eval x p q ≤ (d.peak n).eval x p q ∧
    ∀ k ≤ n, (d.partialForm k).eval x p q ≤ (d.peak n).eval x p q := by
  induction n with
  | zero =>
    refine ⟨le_rfl, ?_⟩
    intro k hk
    have : k = 0 := by omega
    simp only [this,partialForm,peak,guard,Form.eval]
    simp only [zero_mul,add_zero]
    exact le_trans (le_add_of_nonneg_right (by positivity : 0 ≤ d.R/d.P^2*p^2))
      (le_add_of_nonneg_right (by positivity))
  | succ n ih =>
    have hj := join_bounds (d.peak n) (d.partialForm (n+1)) (p := p) (q := q) hx
    refine ⟨ih.1.trans hj.1, ?_⟩
    intro k hk
    by_cases h : k = n+1
    · subst k; exact hj.2
    exact (ih.2 k (by omega)).trans hj.1

/-- The local arithmetic contract is independent of legacy acceptance gates. -/
structure Contract (y : ℕ → ℂ) (target output : ℂ) (p q : ℝ) : Prop where
  posP : 0 < d.P
  posC : 0 < d.C
  posR : 0 < d.R
  mag : p ≤ d.P → q ≤ d.C → ∀ k < d.length,
    ‖y k‖ ≤ (d.step k).z + (d.step k).a*d.P + (d.step k).b*d.C
  defect : ∀ k < d.length, ‖y (k+1)-(y k^2+target)‖ ≤
    (d.step k).r + ((d.step k).a*p + (d.step k).b*q)^2
  commit : ‖output-y d.length‖ ≤ d.charge

theorem sound {y : ℕ → ℂ} {target output : ℂ} {p q x budget : ℝ} {i : ℕ}
    (h : d.Contract y target output p q) (hin : ‖y 0-orbit target i‖ ≤ x)
    (ok : d.maximum.eval x p q ≤ budget) (hr : budget ≤ d.R) :
    (∀ k ≤ d.length, ‖y k-orbit target (i+k)‖ ≤ budget) ∧
    ‖output-orbit target (i+d.length)‖ ≤ d.endpoint.eval x p q ∧
    d.endpoint.eval x p q ≤ budget := by
  have hx := (norm_nonneg _).trans hin
  have j := join_bounds (d.peak d.length) d.endpoint (p := p) (q := q) hx
  have c := d.covers h.posR.le (p := p) (q := q) hx d.length
  have top := j.1.trans ok
  obtain ⟨_,hp,hq⟩ := domain h.posP h.posC h.posR hx (c.1.trans (top.trans hr))
  have bound (k : ℕ) (hk : k ≤ d.length) :
      ‖y k-orbit target (i+k)‖ ≤ (d.partialForm k).eval x p q := by
    induction k with
    | zero => simpa [partialForm,Form.eval] using hin
    | succ k ih =>
      rw [← Nat.add_assoc,orbit]
      exact advance_sound _ _ _ _ _ _ (h.mag hp hq k hk) (h.defect k hk)
        (ih (by omega)) ((c.2 k (by omega)).trans (top.trans hr))
  refine ⟨fun k hk => (bound k hk).trans ((c.2 k hk).trans top), ?_, j.2.trans ok⟩
  apply (show ‖output-orbit target (i+d.length)‖ ≤ ‖output-y d.length‖ + ‖y d.length-orbit target (i+d.length)‖ by simpa using norm_add_le (output-y d.length) (y d.length-orbit target (i+d.length))).trans
  have he := add_le_add h.commit (bound d.length le_rfl)
  simp only [endpoint,Form.eval] at he ⊢
  linarith only [he]

end RowData

/-- A failed attempt changes neither time nor the carried bound. The
same commit contract covers a reset and a normal endpoint. -/
inductive Walk (target : ℂ) (budget : ℝ) : ℕ → ℂ → ℝ → ℕ → ℂ → ℝ → Prop
  | start (i y x) : Walk target budget i y x i y x
  | descend {i y x j t e} : Walk target budget i y x j t e → Walk target budget i y x j t e
  | jump {i y x j e out p q carry} (d : RowData) (z : ℕ → ℂ)
      (prev : Walk target budget i y x j (z 0) e)
      (h : d.Contract z target out p q) (ok : d.maximum.eval e p q ≤ budget)
      (hr : budget ≤ d.R) (margin : ∀ k ≤ d.length, ‖z k‖ + budget ≤ 16)
      (rounded : d.endpoint.eval e p q ≤ carry) (within : carry ≤ budget) :
      Walk target budget i y x (j+d.length) out carry

theorem walk_sound {target y t : ℂ} {budget x e : ℝ} {i j : ℕ}
    (w : Walk target budget i y x j t e) (hin : ‖y-orbit target i‖ ≤ x) :
    ‖t-orbit target j‖ ≤ e ∧ ∀ n, i < n → n ≤ j → ‖orbit target n‖ ≤ 16 := by
  induction w with
  | start => exact ⟨hin,fun _ _ _ => by omega⟩
  | descend _ ih => exact ih
  | @jump j _ _ _ _ _ d z _ h ok hr margin rounded _ ih =>
    obtain ⟨hm,he,_⟩ := d.sound h ih.1 ok hr
    refine ⟨he.trans rounded,?_⟩
    intro n lo hi
    by_cases hn : n ≤ j
    · exact ih.2 n lo hn
    have hk : n-j ≤ d.length := by omega
    have b := hm _ hk
    rw [Nat.add_sub_of_le (by omega : j ≤ n),norm_sub_rev] at b
    have hsum := norm_add_le (orbit target n - z (n-j)) (z (n-j))
    rw [sub_add_cancel] at hsum
    linarith [margin _ hk]

end
end FractalSharkProofs.ReferenceOrbit.LAv3
