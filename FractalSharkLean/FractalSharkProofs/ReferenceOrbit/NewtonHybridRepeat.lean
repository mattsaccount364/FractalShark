module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridTrace
public import FractalSharkProofs.ReferenceOrbit.GPU.Period
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Constructive skip schedules. First a finite, checkable near-return
test, then a zero-error witness starting with an empty archive. Repeated
returns at a center are instructive for the mechanism, but a multiple of
the period is never evidence for a *new* primitive period. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridRepeat
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridInterpolation NewtonHybridTube
open NewtonHybridTable NewtonHybridTrace

variable {r R D e v : ℝ} {h : ℕ → Jet} {M : ℕ → ℝ} {a c : ℂ}
  {book : List Mark} {start k s d l : ℕ} {x y t : Jet}

/-- A single previous endpoint suffices if its analytic variation,
its transported measurement uncertainty, and the live entrance error
fit. The test also applies away from an exact critical return. -/
theorem single (w : Tube r R c D h M k) (near : ‖a-c‖ ≤ D)
    (src : Visit) (old : src.available k book) (hs : ‖src.a-c‖ ≤ D)
    (node : size r y < R) (covered : size r y + src.entrance r y ≤ R)
    (target : size r t + inlet r x t e ≤ R)
    (ok : src.exitError + transport r h M ‖src.a-a‖ (src.entrance r y) k +
      M k * (size r (t-y)/(R-size r y)) + transport r h M 0 (inlet r x t e) k ≤ v) :
    Nonempty (Jump r book a x e k src.output v) := by
  let price := src.exitError + transport r h M ‖src.a-a‖ (src.entrance r y) k
  refine ⟨{
    center := c, D := D, R := R, h := h, M := M, tube := w, near := near,
    t := t, target := target, xs := [y], present := by simp, nodes := ?_,
    src := fun _ => src, available := fun _ _ => old, covered := fun _ _ => hs,
    enterOk := ?_, uncertainty := fun _ => price, priced := ?_, rounding := price,
    table := ?_, fits := ?_ }⟩
  · simpa using node
  · simpa using covered
  · intro i hi
    obtain rfl := List.mem_singleton.mp hi
    exact le_rfl
  · refine Table.row (q := fun _ => 0) (b := fun _ => 1) (u := fun _ => 0)
      (by simp) (by simp) (.empty _ _) ?_
    simp
  · simpa [cost,price,factor] using ok

/-- The renewed error must fit the same budget to use an unlimited
number of times. A finite chain can instead raise the bound per use. -/
theorem renew (path : Walk r a start book s x e d l)
    (next : Jump r book a x e k x e) (m : ℕ) :
    Walk r a start book (s+m*(k+1)) x e d (l+m*(k+1)) := by
  induction m with
  | zero => simpa using path
  | succ m ih =>
    rw [Nat.succ_mul,← Nat.add_assoc s,← Nat.add_assoc l]
    exact ih.jump next

/-- Exact ideal evaluation is admissible for the ordinary residual
gate. This supplies initial records without assuming an oracle. -/
theorem advance (p : Walk r a 0 book s (exactJet a s) 0 s 0) (n : ℕ) :
    Walk r a 0 book (s+n) (exactJet a (s+n)) 0 (s+n) 0 := by
  induction n with
  | zero => exact p
  | succ n ih =>
    rw [Nat.add_succ]
    apply ih.step
    simp [ordinary,exactJet_succ a (s+n)]

theorem zero_transport (r : ℝ) (h : ℕ → Jet) (M : ℕ → ℝ) (k : ℕ) :
    transport r h M 0 0 k = 0 := by
  induction k with
  | zero => simp [transport]
  | succ k ih => simp [transport,ih]

/-- A perfect match requires equality of the squared jets.
The same value and slope suffice if the value is zero. -/
theorem hit (hr : 0 ≤ r)
    (first : (⟨a,s,exactJet a s,0⟩ : Mark) ∈ book)
    (last : (⟨a,s+(k+1),x,0⟩ : Mark) ∈ book)
    (sameInput : x^2 = (exactJet a s)^2) :
    Nonempty (Jump r book a x 0 k x 0) := by
  let R := size r (x^2) + 1
  have hR : 0 ≤ R := add_nonneg (nonneg hr _) zero_le_one
  let src : Visit := ⟨a,s,exactJet a s,0,x,0⟩
  have hs : src.entrance r (x^2) = 0 := by
    simp [Visit.entrance,src,inlet,sameInput]
  have live : inlet r x (x^2) 0 = 0 := by simp [inlet]
  have inside : size r (x^2) < R := lt_add_one _
  refine single (x := x) (e := 0) (t := x^2) (y := x^2) (a := a) (v := 0)
    (exact_tube hr hR a k) (by simp) src ⟨first,last⟩ (by simp [src]) inside ?_ ?_ ?_
  · rw [hs,add_zero]; exact inside.le
  · rw [live,add_zero]; exact inside.le
  · rw [live,hs]
    simp [src,zero_transport]

theorem slope_shift (root : orbit a s = 0) (n : ℕ) :
    exactDerivative a (s+(n+1)) = exactDerivative a (n+1) := by
  induction n with
  | zero => simp [exactDerivative,root,orbit]
  | succ n ih =>
    rw [Nat.add_succ,exactDerivative,exactDerivative,ih,GPU.Period.return_shift root]

theorem squared_shift (root : orbit a (k+1) = 0) :
    (exactJet a (k+1+(k+1)))^2 = (exactJet a (k+1))^2 := by
  have twice := (GPU.Period.return_shift root (k+1)).trans root
  rw [square_data,square_data]
  simp [exactJet,twice,root,slope_shift root k]

/-- Exactly two retained checkpoints. They are produced after the first
and second passages, then read as one archived pair. -/
def archive (a : ℂ) (p : ℕ) : List Mark :=
  [⟨a,p+p,exactJet a (p+p),0⟩,⟨a,p,exactJet a p,0⟩]

theorem calibrated (a : ℂ) (p : ℕ) (r : ℝ) :
    Walk r a 0 (archive a p) (p+p) (exactJet a (p+p)) 0 (p+p) 0 := by
  have start : Walk r a 0 [] 0 (exactJet a 0) 0 0 0 :=
    .beginAt (by intro m hm; cases hm) (.inl ⟨rfl,rfl,rfl⟩)
  have first := advance start p
  rw [Nat.zero_add] at first
  exact (advance first.save p).save

/-- Constructive witness to a strict reduction in high-precision
jet steps for any number of repeats. The resulting counter proves a
saving in steps only. Timing and minimality are separate questions. -/
theorem at_center (hr : 0 ≤ r) (root : orbit a (k+1) = 0) (m : ℕ) :
    let p := k+1
    Walk r a 0 (archive a p) (p+p+m*p) (exactJet a (p+p)) 0 (p+p) (m*p) := by
  have sameInput := squared_shift root
  have first : (⟨a,k+1,exactJet a (k+1),0⟩ : Mark) ∈ archive a (k+1) :=
    List.mem_cons_of_mem _ List.mem_cons_self
  obtain ⟨step⟩ := hit (k := k) hr first List.mem_cons_self sameInput
  have path := renew (calibrated a (k+1) r) step m
  rwa [Nat.zero_add] at path

/-- A solver must still reject an incorrect primitive-period claim.
If the target really has least period p > 1, an earlier exact return
of that same orbit is impossible. Approximate returns remain useful. -/
theorem primitive_guard {p : ℕ} (minimal : GPU.Period.LeastPeriod a p)
    (pos : 0 < s) (earlier : s < p) : (exactJet a s).z ≠ 0 :=
  minimal.2.2 s pos earlier

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridRepeat
