module
public import FractalSharkProofs.ReferenceOrbit.AdaptiveBudget
public import FractalSharkProofs.ReferenceOrbit.PeriodExecution
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-! Discharge the adaptive contract from a committed runtime block.
No extra per-row data is needed to perform the two admission tests. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.AdaptiveBudget
open LAv2Handoff ScalarRebase FullIteration
noncomputable section

variable {p : Prefix} {s : ScalarRebase.State p} {row : Row} {anchor target dc : ℂ}
  {a : Arithmetic} {f : Precision} {x P C R entry charge fee budget : ℝ} {cap : ℕ}

def chosen (d : RowData) (x budget fee : ℝ) :=
  let m := shift d.maximum x d.P d.C budget
  limits d.P d.C fee m m

theorem accepted_block (ref : GPU.Residual p anchor) (b : Block s row anchor dc)
    (reset : Bool) (next : reset = false → s.cursor.val+row.length < p.last)
    (start : Covered f target s x) (he : ‖s.value‖ ≤ entry)
    (hP : 0 < P) (hC : 0 < C) (hR : 0 < R) (domain : budget ≤ R)
    (cost : b.preparationError ≤ fee)
    (deliveryCost : b.endpointError + (if reset then b.reconstructionError else 0) ≤ charge)
    (margin : ∀ k ≤ row.length, ‖idealValue (spanSample p s.cursor) s.delta dc k‖ + budget ≤ 16)
    (offset : chebyshev dc < row.offsetThreshold) :
    let d := data (s := s) (row := row) (dc := dc) ref target P C R entry charge
    let lim := chosen d x budget fee
    floorCost d.maximum x < budget →
    row.preparedThreshold ≤ lim.prepared → row.offsetThreshold ≤ lim.offset →
    Covered f target (b.commit reset next)
      (d.endpoint.eval x ‖prepare (spanSample p s.cursor 0) s.delta‖ ‖dc‖) := by
  intro d lim room hp hc
  apply adaptive_acceptance_correct b d _ start _ _
    (contract b ref reset next hP hC hR he deliveryCost) room domain margin cost
  · exact ⟨b.prepared_lt.trans_le hp,lt_min (offset.trans_le hc) (offset.trans_le hc)⟩
  · rw [idealValue,spanSample,dite_eq_left (by have := s.cursor.isLt; omega)]
    rfl
  · rw [Block.commit]; split <;> rfl

/-- At the scalar boundary the very same residual vector is used, with
a norm conversion from the adaptive modulus bound. -/
theorem complete (ref : GPU.Residual p anchor) (safe : Covered f target s x)
    (within : s.iteration ≤ cap)
    (tail : Guards (scalarBudget ref a dc) target (cap-s.iteration) s (2*x)) :
    FullIteration.observe (ScalarRebase.run a dc (cap-s.iteration) s) = outcome target cap :=
  safe.finish within tail

namespace Example
/-- Two updates from the period-two reference, with a fresh incoming
state and no numerical delivery fee. Select from a larger proved domain. -/
def box : RowData :=
  ⟨affineStep PeriodTwo.ref (fun _ => 0) 1,1/2^10,1/2^10,1/2^24,2,0⟩

theorem cost (p q : ℝ) : box.maximum.eval 0 p q = 2*p^2+2*q^2 := by
  norm_num [box,RowData.maximum,RowData.peak,RowData.partialForm,RowData.endpoint,
    Form.join,Form.eval,guard,advance,Update.factor,affineStep,PeriodTwo.ref,orbit,coefficients]

theorem choose (k : ℕ) :
    shift box.maximum 0 box.P box.C (1/2^(24+2*k)) = 3+k := by
  have fixed : floorCost box.maximum 0 = 0 := by
    simpa [Form.eval,floorCost] using cost 0 0
  have room : floorCost box.maximum 0 < 1/2^(24+2*k) := by rw [fixed]; positivity
  have pay (m : ℕ) : shift box.maximum 0 box.P box.C (1/2^(24+2*k)) ≤ m ↔
      (2:ℝ)^(24+2*k) ≤ 2^(18+2*m) := by
    rw [optimal _ room,cost]
    change 2*(scaled (1/2^10) m)^2 + 2*(scaled (1/2^10) m)^2 ≤ _ ↔ _
    rw [show 2*(scaled (1/2^10) m)^2 + 2*(scaled (1/2^10) m)^2 = 1/2^(18+2*m) by
      rw [scaled,pow_add,mul_comm 2 m,pow_mul,div_pow]; ring]
    exact one_div_le_one_div (by positivity) (by positivity)
  exact le_antisymm ((pay _).mpr (by rw [show 18+2*(3+k) = 24+2*k by omega]))
    (by
      have h := (pay _).mp le_rfl
      have j := (pow_le_pow_iff_right₀ (by norm_num : (1:ℝ) < 2)).mp h
      omega)

theorem thresholds :
    chosen box 0 (1/2^24) 0 = ⟨1/2^14,1/2^14⟩ ∧
    chosen box 0 (1/2^48) 0 = ⟨1/2^26,1/2^26⟩ ∧
    chosen box 0 (1/2^80) 0 = ⟨1/2^42,1/2^42⟩ := by
  have h (k : ℕ) : chosen box 0 (1/2^(24+2*k)) 0 = limits box.P box.C 0 (3+k) (3+k) := by
    rw [chosen,choose]
  have h₁ := h 0
  have h₂ := h 12
  have h₃ := h 28
  norm_num [limits,scaled,box] at h₁ h₂ h₃ ⊢
  exact ⟨h₁,h₂,h₃⟩

/-- A real benefit over the original entry rule. At the origin the
first update is exact and the error at time two is the offset squared.
This is a local guarantee only. Later visits have incoming error. -/
theorem widened {q : ℂ} (gate : chebyshev q < (chosen box 0 (1/2^24) 0).offset) :
    ‖PeriodTwo.jump 0 q - orbit (-1+q) 2‖ ≤ 1/2^24 ∧
    Complex.normSq (orbit (-1+q) 1) ≤ 256 ∧ Complex.normSq (orbit (-1+q) 2) ≤ 256 := by
  rw [thresholds.1] at gate
  have bound : ‖q‖ ≤ 1/2^13 :=
    (Complex.norm_le_abs_re_add_abs_im _).trans ((norm1_le_twice_chebyshev _).trans
      (by change chebyshev q < 1/2^14 at gate; linarith))
  have small : ‖-1+q‖ ≤ 2 := (norm_add_le _ _).trans (by rw [norm_neg,norm_one]; linarith)
  have h2 : orbit (-1+q) 2 = PeriodTwo.jump 0 q + q^2 := by
    simpa only [orbit,zero_pow (by decide : 2 ≠ 0),zero_add] using PeriodTwo.returned q 0
  have le : ‖q^2‖ ≤ 1/2^26 := by
    rw [norm_pow]
    exact (pow_le_pow_left₀ (norm_nonneg _) bound 2).trans (by norm_num)
  have small₂ : ‖orbit (-1+q) 2‖ ≤ 6 := by
    rw [orbit]
    apply (norm_add_le _ _).trans
    rw [norm_pow,orbit,orbit,zero_pow (by decide : 2 ≠ 0),zero_add]
    exact (add_le_add (pow_le_pow_left₀ (norm_nonneg _) small 2) small).trans (by norm_num)
  rw [Complex.normSq_eq_norm_sq,Complex.normSq_eq_norm_sq]
  refine ⟨?_,?_,(pow_le_pow_left₀ (norm_nonneg _) small₂ 2).trans (by norm_num)⟩
  · rw [h2,sub_add_cancel_left,norm_neg]; linarith
  · rw [orbit,orbit,zero_pow (by decide : 2 ≠ 0),zero_add]
    exact (pow_le_pow_left₀ (norm_nonneg _) small 2).trans (by norm_num)

theorem additional_offset :
    let q : ℂ := 1/2^15
    PeriodTwo.gates.offset ≤ chebyshev q ∧
      chebyshev q < (chosen box 0 (1/2^24) 0).offset := by
  intro q
  rw [thresholds.1,PeriodTwo.thresholds]
  norm_num [q,LAv2Acceptance.defaultScale,chebyshev]

end Example
end
end FractalSharkProofs.ReferenceOrbit.LAv3.AdaptiveBudget
