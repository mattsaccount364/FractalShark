module
public import FractalSharkProofs.ReferenceOrbit.QuadraticBound
public import FractalSharkProofs.ReferenceOrbit.LAv3ReturnMap
public import FractalSharkProofs.ReferenceOrbit.LAv3Grouping
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.QA
open LAv2Handoff
noncomputable section

/-- The pure displacement defect is quartic at the superattracting origin.
The reduced AT transformation omits that same quartic for a two-step row. -/
theorem origin (d : ℂ) :
    (seed.step 0).eval (prepare 0 d) 0 = d^4 ∧
    (seed.step 0).lin (prepare 0 d) 0 = 0 := by
  rw [two_exact,(recurrence seed 0 _ _).1]
  unfold prepare
  constructor <;> ring

theorem minibrot (c : ℂ) (h : c^3+2*c^2+c+1=0) :
    orbit c 3=0 ∧ orbit c 1 ≠ 0 ∧ orbit c 2 ≠ 0 := by
  have nz : c ≠ 0 := by intro e; simp [e] at h
  have endp : orbit c 3=0 := by
    calc
      _ = c*(c^3+2*c^2+c+1) := by simp only [orbit]; ring
      _ = 0 := by rw [h,mul_zero]
  refine ⟨endp,by simpa [orbit],?_⟩
  intro e
  rw [orbit,e,zero_pow (by decide),zero_add] at endp
  exact nz endp

theorem misiurewicz :
    orbit Complex.I 2 = -1+Complex.I ∧ orbit Complex.I 3 = -Complex.I ∧
    orbit Complex.I 4 = orbit Complex.I 2 ∧
    Complex.normSq (4*orbit Complex.I 2*orbit Complex.I 3)=32 := by
  have h2 : orbit Complex.I 2 = -1+Complex.I := by simp [orbit,Complex.I_sq]
  have h3 : orbit Complex.I 3 = -Complex.I := by
    rw [orbit,h2,add_sq,Complex.I_sq]
    ring
  refine ⟨h2,h3,?_,?_⟩
  · rw [orbit,h3,neg_sq,Complex.I_sq,h2]
  · rw [h2,h3]
    norm_num [Complex.normSq_apply]

theorem repelling (n : ℕ) :
    orbit (-2) (n+2)=2 ∧ (build (fun _ => 2) n).a=4^n := by
  induction n with
  | zero => norm_num [orbit,build,seed]
  | succ n ih =>
    rw [show n+1+2=n+2+1 by omega,orbit,ih.1,build,pow_succ]
    norm_num [Row.step,Row.merge,Row.subst,seed,junction,ih.2]
    ring

/-- Neutral fixed point in the dynamical plane. It is not the starting
point of the critical orbit at this parameter. -/
theorem parabolic (d : ℂ) :
    (1/2+d)^2+(1/4 : ℂ)-1/2=d+d^2 ∧
    ((-1/2+d)^2-3/4)^2-3/4+1/2=d-2*d^3+d^4 := by
  constructor <;> ring

theorem critical_gain (q : ℂ) :
    orbit (-1+q) 2-(seed.step (-1)).lin 0 q=q^2 ∧
    orbit (-1+q) 2=(seed.step (-1)).eval 0 q := by
  rw [two_exact,(recurrence seed (-1) 0 q).1]
  simp only [orbit,Row.lin,seed]
  constructor <;> ring

/-- Three updates from zero. The offset-only LA and QA errors need not
be ordered, even when q is tiny. -/
theorem three_error (c q : ℂ) :
    let r := build (orbit c) 2
    let tail := q^3*(2*(2*c+1)+q)
    orbit (c+q) 3-orbit c 3-r.eval 0 q=tail ∧
    orbit (c+q) 3-orbit c 3-r.lin 0 q=(6*c^2+6*c+1)*q^2+tail := by
  intro r tail
  simp only [r,tail,build,Row.step,Row.merge,Row.subst,Row.lin,Row.eval,Row.quad,seed,junction,orbit]
  constructor <;> ring

theorem reversal (c q : ℂ) (cancel : 6*c^2+6*c+1+q*(2*(2*c+1)+q)=0)
    (nz : q^3*(2*(2*c+1)+q) ≠ 0) :
    orbit (c+q) 3-orbit c 3=(build (orbit c) 2).lin 0 q ∧
    orbit (c+q) 3-orbit c 3 ≠ (build (orbit c) 2).eval 0 q := by
  obtain ⟨a,b⟩ := three_error c q
  constructor
  · apply sub_eq_zero.mp
    rw [b,show (6*c^2+6*c+1)*q^2+q^3*(2*(2*c+1)+q) =
        q^2*(6*c^2+6*c+1+q*(2*(2*c+1)+q)) by ring,cancel,mul_zero]
  · exact fun e => nz (a.symm.trans (sub_eq_zero.mpr e))

/-- A common error disk is preserved at every return, even for varying
stored coefficients and evaluation errors. -/
theorem trapping (err : ℕ → ℝ) (A B C X : ℝ) (ha : 0 ≤ A) (hb : 0 ≤ B)
    (start : err 0 ≤ X) (pos : ∀ n, 0 ≤ err n)
    (localBound : ∀ n, err n ≤ X → err (n+1) ≤ C+A*err n+B*(err n)^2)
    (close : C+A*X+B*X^2 ≤ X) (n : ℕ) : err n ≤ X := by
  induction n with
  | zero => exact start
  | succ n ih =>
    exact (localBound n ih).trans ((add_le_add (add_le_add le_rfl
      (mul_le_mul_of_nonneg_left ih ha))
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (pos _) ih 2) hb)).trans close)

theorem unavoidable_floor {budget floor omission : ℝ} (h : budget < floor)
    (o : 0 ≤ omission) (s : ℝ) (hs : 0 ≤ s) : budget < floor+s^3*omission :=
  h.trans_le (le_add_of_nonneg_right (by positivity))

/-- Charge the three coefficient errors independently. Applies equally to
a missing term (stored zero) and to a rounded payload. -/
theorem quadratic_charge (a b : Row) (p q : ℂ) :
    ‖a.quad p q-b.quad p q‖ ≤
      ‖a.u-b.u‖*‖p‖^2+‖a.v-b.v‖*‖p‖*‖q‖+‖a.w-b.w‖*‖q‖^2 := by
  rw [show a.quad p q-b.quad p q =
    (a.u-b.u)*p^2+(a.v-b.v)*p*q+(a.w-b.w)*q^2 by unfold Row.quad; ring]
  exact (norm_add_le _ _).trans ((add_le_add (norm_add_le _ _) le_rfl).trans
    (le_of_eq (by simp only [norm_mul,norm_pow])))

end

/-- Cost is in 1/10000 instruction equivalents, following SIMT.exposed. -/
def charge (pt la atCost extra sectors deps miss stall test setup : ℕ) :=
  LAv3.SIMT.exposed (246*pt+la+atCost+extra) sectors deps miss stall test+setup

theorem break_even (pt saved la atCost extra sectors deps miss stall test setup : ℕ) :
    charge pt la atCost extra sectors deps miss stall test setup <
      charge (pt+saved) la atCost 0 0 0 miss stall test 0 ↔
    10000*(extra+test*deps)+miss*stall*sectors+setup < 2460000*saved := by
  unfold charge LAv3.SIMT.exposed
  constructor <;> intro h <;> linarith

theorem safe_selection {actual baseline lower upper fee : ℕ}
    (old : lower ≤ baseline) (new : actual ≤ upper)
    (select : upper < lower ∧ fee < lower-upper) : actual+fee < baseline := by omega

theorem cache_reversal :
    charge 0 0 0 240 16 0 0 1 1 0 < charge 1 0 0 0 0 0 0 1 1 0 ∧
    charge 0 0 0 240 32 0 2880 1 1 0 > charge 1 0 0 0 0 0 2880 1 1 0 := by
  decide

theorem illustrative_shifts :
    shift (1/2^32 : ℚ) (1/2^24)=0 ∧ shift (1/2^32 : ℚ) (1/2^48)=6 ∧
    shift (1/2^32 : ℚ) (1/2^80)=16 := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.QA
