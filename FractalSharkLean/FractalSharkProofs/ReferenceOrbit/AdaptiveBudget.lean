module
public import FractalSharkProofs.ReferenceOrbit.FullIteration
public import FractalSharkProofs.ReferenceOrbit.LAv2Omission
public import FractalSharkProofs.ReferenceOrbit.LAv3Adaptive
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Choose the existing two Chebyshev thresholds off line. The working
rectangle may exceed the old gates only with a freshly proved contract. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.AdaptiveBudget
open LAv2Omission LAv2Handoff ScalarRebase
noncomputable section

def floorCost (w : Form) (x : ℝ) := w.f+w.g*x
def load (w : Form) (P C : ℝ) := w.u*P^2+w.v*C^2
def shift (w : Form) (x P C budget : ℝ) :=
  dyadicShift (load w P C) (budget-floorCost w x)

def scaled (t : ℝ) (m : ℕ) := t*(1/2:ℝ)^m

theorem optimal (w : Form) {x P C budget : ℝ} (room : floorCost w x < budget) (m : ℕ) :
    shift w x P C budget ≤ m ↔ w.eval x (scaled P m) (scaled C m) ≤ budget := by
  rw [shift,dyadicShift_le_iff (sub_pos.mpr room)]
  simp only [Form.eval,floorCost,load,scaled]
  constructor <;> intro h <;> linarith only [h]

theorem monotone (w : Form) {x P C small large : ℝ} (ok : w.Valid)
    (room : floorCost w x < small) (le : small ≤ large) :
    shift w x P C large ≤ shift w x P C small := by
  obtain ⟨_,_,hu,hv⟩ := ok
  exact dyadicShift_mono_budget (by unfold load; positivity)
    (sub_pos.mpr room) (by linarith)

theorem floor_reject (w : Form) (x p q budget : ℝ) (ok : w.Valid)
    (bad : budget < floorCost w x) : budget < w.eval x p q := by
  unfold Form.eval
  exact bad.trans_le ((le_add_of_nonneg_right (mul_nonneg ok.2.2.1 (sq_nonneg p))).trans
    (le_add_of_nonneg_right (mul_nonneg ok.2.2.2 (sq_nonneg q))))

/-- The two exponents can be chosen independently, retaining the entire
remaining budget for the offset after fixing the prepared exponent. -/
theorem independent (w : Form) {x P C budget : ℝ} (j k : ℕ)
    (room : floorCost w x + w.u*(scaled P j)^2 < budget) :
    dyadicShift (w.v*C^2) (budget-(floorCost w x+w.u*(scaled P j)^2)) ≤ k ↔
      w.eval x (scaled P j) (scaled C k) ≤ budget := by
  rw [dyadicShift_le_iff (sub_pos.mpr room)]
  simp only [Form.eval,floorCost,scaled]
  constructor <;> intro h <;> linarith only [h]

theorem corner (w : Form) (ok : w.Valid) {x y p q P C : ℝ}
    (hx : x ≤ y) (hp : 0 ≤ p) (hq : 0 ≤ q) (a : p ≤ P) (b : q ≤ C) :
    w.eval x p q ≤ w.eval y P C := by
  obtain ⟨_,hg,hu,hv⟩ := ok
  unfold Form.eval
  gcongr

/-- Convert a box into the two stored fields. A nonpositive prepared
threshold disables the row. The preparation allowance does not scale. -/
def limits (P C fee : ℝ) (j k : ℕ) : LAv2Acceptance.Thresholds :=
  ⟨(scaled P j-fee)/2,scaled C k/2⟩

theorem usable {P C fee : ℝ} {j k : ℕ} (hc : 0 < C) :
    0 < (limits P C fee j k).prepared ∧ 0 < (limits P C fee j k).offset ↔
      fee < scaled P j := by
  have h := mul_pos hc (dyadicMultiplier_positive k)
  simp only [limits,scaled] at *
  constructor
  · rintro ⟨hp,_⟩; linarith
  · intro hp; constructor <;> linarith

variable {p : Prefix} {s : ScalarRebase.State p} {row : Row} {anchor dc target : ℂ}
variable (b : Block s row anchor dc)

theorem gate {P C fee : ℝ} {j k : ℕ} (cost : b.preparationError ≤ fee)
    (ok : LAv2Acceptance.Accepts (limits P C fee j k) (limits P C fee j k).offset b.prepared dc) :
    ‖prepare (spanSample p s.cursor 0) s.delta‖ ≤ scaled P j ∧ ‖dc‖ ≤ scaled C k := by
  rw [LAv2Acceptance.Accepts,min_self] at ok
  have h := b.prepared_le_of_lt ok.1
  have t := ok.2
  simp only [limits] at h t
  exact ⟨(Complex.norm_le_abs_re_add_abs_im _).trans (h.trans (by linarith only [cost])),
    (Complex.norm_le_abs_re_add_abs_im _).trans
      ((norm1_le_twice_chebyshev _).trans (by linarith only [t]))⟩

theorem maximum_valid (d : RowData) (pos : 0 < d.R) : d.maximum.Valid := by
  have enlarge (w t : Form) (h : w.Valid) : (w.join t).Valid :=
    ⟨h.1.trans (le_max_left _ _),h.2.1.trans (le_max_left _ _),
      h.2.2.1.trans (le_max_left _ _),h.2.2.2.trans (le_max_left _ _)⟩
  have peak (n : ℕ) : (d.peak n).Valid := by
    induction n with
    | zero =>
      simp only [RowData.peak,guard,Form.Valid]
      exact ⟨le_rfl,zero_le_one,by positivity,by positivity⟩
    | succ n ih => exact enlarge _ _ ih
  exact enlarge _ _ (peak _)

/-- Charge storage of the endpoint only when it is actually consumed.
Coefficient and arithmetic defects come from the emitted block. -/
theorem delivery (reset : Bool) (next : reset = false → s.cursor.val+row.length < p.last) :
    ‖(b.commit reset next).value - idealValue (spanSample p s.cursor) s.delta dc row.length‖ ≤
      b.endpointError + if reset then b.reconstructionError else 0 := by
  let z := spanSample p s.cursor
  have orig : z 0 = p.sample s.cursor.castSucc := by
    unfold z spanSample
    rw [dite_eq_left (by have := s.cursor.isLt; omega)]; rfl
  have h : norm1 (b.output - linearDelta z s.delta dc row.tail) ≤ b.endpointError := by
    rw [linearDelta,orig]
    exact evaluatedDelta_le _ _ _ _ _ _ b.preparation_le b.zCoeff_le b.cCoeff_le b.evaluation_le
  apply (Complex.norm_le_abs_re_add_abs_im _).trans
  change norm1 _ ≤ _
  have carried : norm1 (z row.length + b.output - idealValue z s.delta dc row.length) ≤
      b.endpointError := by
    rw [Row.length,idealValue,add_sub_add_left_eq_sub]
    exact h
  cases reset with
  | false =>
    have read : p.sample (Fin.castSucc ⟨_,next rfl⟩) = z row.length := by
      unfold z spanSample
      rw [dite_eq_left (next rfl).le]; rfl
    simp only [Block.commit,dite_true,ScalarRebase.State.value,read,Bool.false_eq_true,
      ite_false,add_zero]
    exact carried
  | true =>
    simp only [Block.commit,Bool.true_eq_false,dite_false,ScalarRebase.State.value,ite_true]
    change norm1 (p.sample 0 + _ - _) ≤ _
    rw [p.origin,zero_add,add_comm b.endpointError]
    exact (norm1_sub_triangle _ _ _).trans (add_le_add b.reconstruction_le carried)

def data {p : Prefix} {s : ScalarRebase.State p} {dc : ℂ} {row : Row} (ref : GPU.Residual p anchor) (target : ℂ) (P C R entry charge : ℝ) : RowData :=
  ⟨affineStep (spanSample p s.cursor)
      (fun k => spanBudget s.cursor ref.bound k + norm1 (anchor+dc-target)) entry,
    P,C,R,row.length,charge⟩

theorem contract (ref : GPU.Residual p anchor) {P C R entry charge : ℝ}
    (reset : Bool) (next : reset = false → s.cursor.val+row.length < p.last)
    (hP : 0 < P) (hC : 0 < C) (hR : 0 < R) (he : ‖s.value‖ ≤ entry)
    (fee : b.endpointError + (if reset then b.reconstructionError else 0) ≤ charge) :
    (data (s := s) (dc := dc) (row := row) ref target P C R entry charge).Contract
      (idealValue (spanSample p s.cursor) s.delta dc) target (b.commit reset next).value
      ‖prepare (spanSample p s.cursor 0) s.delta‖ ‖dc‖ := by
  refine affine_contract _ _ _ _ _ _ _ hP hC hR le_rfl le_rfl ?_ ?_
    ((delivery b reset next).trans fee)
  · rw [spanSample,dite_eq_left (by have := s.cursor.isLt; omega)]
    exact he
  · intro k hk
    have fits := b.fits
    have h : s.cursor.val+k < p.last := by omega
    have eq : referenceResidual (spanSample p s.cursor) (target-dc) k =
        p.residual anchor ⟨_,h⟩ + (anchor+dc-target) := by
      rw [referenceResidual,spanSample,spanSample,dite_eq_left (by omega),dite_eq_left h.le,
        Prefix.residual]
      change p.sample (Fin.succ ⟨_,h⟩) - ((p.sample (Fin.castSucc ⟨_,h⟩))^2 + _) = _
      ring
    rw [eq,spanBudget,dite_eq_left h]
    exact (Complex.norm_le_abs_re_add_abs_im _).trans
      ((norm1_add_le _ _).trans (add_le_add (ref.valid _) le_rfl))

/-- A row with an accepted rectangle advances the existing full-iteration
invariant. Every skipped phase is checked, including the last one. -/
theorem adaptive_acceptance_correct (d : RowData) (y : ℕ → ℂ)
    {t : ScalarRebase.State p} {x budget fee : ℝ} {f : Precision}
    (start : Covered f target s x) (entry : y 0 = s.value)
    (time : t.iteration = s.iteration+d.length)
    (h : d.Contract y target t.value ‖prepare (spanSample p s.cursor 0) s.delta‖ ‖dc‖)
    (room : floorCost d.maximum x < budget) (domain : budget ≤ d.R)
    (margin : ∀ k ≤ d.length, ‖y k‖ + budget ≤ 16)
    (cost : b.preparationError ≤ fee)
    (accept : let m := shift d.maximum x d.P d.C budget
              let lim := limits d.P d.C fee m m
              LAv2Acceptance.Accepts lim lim.offset b.prepared dc) :
    Covered f target t (d.endpoint.eval x ‖prepare (spanSample p s.cursor 0) s.delta‖ ‖dc‖) := by
  let m := shift d.maximum x d.P d.C budget
  obtain ⟨hp,hq⟩ := gate b cost accept
  have safe := (corner _ (maximum_valid d h.posR) le_rfl (norm_nonneg _) (norm_nonneg _) hp hq).trans
    ((optimal d.maximum room m).mp le_rfl)
  have incoming : ‖y 0-orbit target s.iteration‖ ≤ x := by rw [entry]; exact start.bound
  have upper := (d.sound h incoming safe domain).2.2
  apply start.advance (budget := budget)
  rw [time]
  exact .jump d y (by rw [entry]; exact .start _ _ _) h safe domain margin le_rfl upper

end
end FractalSharkProofs.ReferenceOrbit.LAv3.AdaptiveBudget
