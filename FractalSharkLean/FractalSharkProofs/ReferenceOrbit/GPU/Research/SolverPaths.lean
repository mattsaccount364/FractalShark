module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.OperandPlan
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Search
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.GCongr

/-! Reusing work in a checked solve. The center, radius, grid and period
of a continuation stay fixed. A changed disk must supply its own proof. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.SolverPaths
open PrecisionEstimate hiding Box
open Disk

theorem resume (g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid) (c : Parameter) (r : ℚ) (p m n i : ℕ) (b : Box) :
    scan g c r p (m+n) i b =
    (scan g c r p m i b).bind (scan g c r p n (i+m)) := by
  induction m generalizing i b with
  | zero => simp [scan]
  | succ m ih =>
    rw [Nat.succ_add,scan,scan]
    split
    · rfl
    · rw [ih,show i+1+m = i+(m+1) by omega]

-- An early scan and a later successful continuation give exactly the
-- same shared disk certificate, including all proper-divisor exclusions.
theorem shared {g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid} {c x y : Parameter} {r ε : ℚ} {m n p : ℕ} {a b : Box}
    (hp : 0 < p) (split : m+n = p)
    (first : scan g c r p m 0 initial = some a) (rest : scan g c r p n m a = some b)
    (ok : acceptPair g c b r ε x y) :
    ∃ z ∈ ball c r, Period.LeastPeriod z p ∧
      (∀ t ∈ ball c r, orbit t p = 0 → t = z) ∧
      ∀ t ∈ [x,y], t.value ∈ ball c r ∧ ‖b.d.value⁻¹ * orbit t.value p‖ ≤ (ε:ℝ) ∧
        dist t.value z ≤ (ε:ℝ) := by
  have run : scan g c r p p 0 initial = some b := by
    have h := resume g c r p m n 0 initial
    rw [split,first,Nat.zero_add] at h
    exact h.trans rest
  obtain ⟨z,h,period,uniq,bounds,_⟩ := pair_sound hp run ok
  exact ⟨z,h,period,uniq,bounds⟩

-- A verified chord defect and a finite-precision step residual subsume
-- both stale derivatives and division rounding. No convergence order is
-- assumed. An unusable slope fails before a division is attempted.
theorem inexact (x root f a d step : ℂ) (e u v δ : ℝ)
    (pos : 0 < δ) (slope : δ ≤ ‖d‖) (radius : ‖x-root‖ ≤ e)
    (chord : f = a*(x-root)) (stale : ‖d-a‖ ≤ u) (defect : ‖f-d*step‖ ≤ v) :
    ‖x-step-root‖ ≤ (u*e+v)/δ := by
  apply (le_div_iff₀ pos).mpr
  calc
    _ ≤ ‖d‖*‖x-step-root‖ := by rw [mul_comm]; gcongr
    _ = ‖(d-a)*(x-root)+(f-d*step)‖ := by rw [← norm_mul,chord]; ring_nf
    _ ≤ _ := by
      apply (norm_add_le _ _).trans
      rw [norm_mul]
      exact add_le_add (mul_le_mul stale radius (norm_nonneg _) ((norm_nonneg _).trans stale)) defect

theorem secant (x root f a d step : ℂ) (e previous L v δ : ℝ)
    (pos : 0 < δ) (slope : δ ≤ ‖d‖) (radius : ‖x-root‖ ≤ e)
    (chord : f = a*(x-root)) (lip : ‖d-a‖ ≤ L*previous) (defect : ‖f-d*step‖ ≤ v) :
    ‖x-step-root‖ ≤ (L*previous*e+v)/δ :=
  inexact x root f a d step e _ v δ pos slope radius chord lip defect

-- Cubic inverse series through degree three, with residual s.
-- a,b,c are inverse-normalized Taylor coefficients of F(x-t). The
-- fourth-order residual follows by cancellation, independent of period.
def inverse3 (a b c : ℂ) := a + b*a^2 + (2*b^2-c)*a^3

theorem series3 (a b c : ℂ) :
    let t := inverse3 a b c
    a-t+b*t^2-c*t^3 =
      b*(t-a-b*a^2)*(t+a)+b^2*a^2*(t-a)-c*(t-a)*(t^2+t*a+a^2) := by
  dsimp only [inverse3]
  ring

-- Householder's order-four update solves this denominator-cleared
-- equation. A lower bound is required even if the computed ratio fits.
theorem fourth (f d h t : ℂ) (safe : 3*d^3-3*f*d*h+f^2*t/2 ≠ 0) :
    (3*d^3-3*f*d*h+f^2*t/2) * (3*f*(d^2-f*h/2)/(3*d^3-3*f*d*h+f^2*t/2)) =
      3*f*(d^2-f*h/2) := by rw [mul_div_cancel₀ _ safe]

-- For a=f/d, b=h/(2*d), c=t/(6*d), the Householder displacement
-- is p/q. After clearing q^3 the entire cubic Taylor residual has
-- a factor a^4. This cancellation is uniform in period. Bounds on q
-- and the fourth-order Taylor remainder are still necessary.
theorem cancellation (a b c : ℂ) :
    let p := a-b*a^2
    let q := 1-2*b*a+c*a^2
    a*q^3-p*q^2+b*p^2*q-c*p^3 =
      a^4*(b^3-2*b*c+a*(2*c^2+3*b^2*c-2*b^4)+
        a^2*(2*b^3*c-5*b*c^2)+a^3*c^3) := by
  dsimp only
  ring

-- Include the loss budget and an independent width for the third
-- derivative. Condition numbers and the fourth-order remainder must
-- justify the bit model before using these edges on an actual solve.
def bits4 (b f d h j loss : ℕ) :=
  min (4*b) (min f (min (b+d) (min (2*b+h) (3*b+j)))) - loss

theorem allocation {b f d h j loss goal : ℕ} (pos : 0 < goal) :
    goal ≤ bits4 b f d h j loss ↔
    goal+loss ≤ 4*b ∧ Solver.demand goal loss b 0 ≤ f ∧
    Solver.demand goal loss b 1 ≤ d ∧ Solver.demand goal loss b 2 ≤ h ∧
    Solver.demand goal loss b 3 ≤ j := by
  simp only [bits4,Solver.minimal,zero_mul,one_mul]
  omega

-- Every proposal pays for an attempted check. The mandatory correction
-- is included in both totals, even on a winning early trajectory.
theorem earlyBudget (n hit pass attempt finalCheck restart : ℕ) (h : hit ≤ n) :
    n*(attempt+finalCheck)+(n-hit)*(pass+restart) < n*(pass+finalCheck) ↔
    n*attempt+(n-hit)*restart < hit*pass := by
  have eq : (n-hit)*pass+hit*pass = n*pass := by rw [← add_mul,Nat.sub_add_cancel h]
  rw [mul_add,mul_add,mul_add]
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.SolverPaths
