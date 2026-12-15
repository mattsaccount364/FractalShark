module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Disk
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Contracts at the boundaries of the independent GPU solvers. Algebraic
identities concern exact arithmetic. The enclosure is independent of the
proposal path. Timings are inputs in a common unit. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Independent
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap

structure Endpoint where
  z : ℂ
  d : ℂ
  h : ℂ

def step (c : ℂ) (s : Endpoint) : Endpoint :=
  ⟨s.z*s.z+c, 2*s.z*s.d+1, 2*(s.d*s.d+s.z*s.h)⟩

/-- Coefficients through degree two of a perturbed orbit. Curvature must
read both the old orbit and the old slope before either is overwritten. -/
theorem curvature (c u : ℂ) (s : Endpoint) :
    (s.z + u*s.d + u^2*s.h/2)^2 + (c+u) =
    (step c s).z + u*(step c s).d + u^2*(step c s).h/2 +
    u^3*(s.d*s.h + u*s.h^2/4) := by
  unfold step
  ring

/-- Chunk boundaries have no algebraic significance. The stored endpoint
must be exact for the same update rule, including its active width. -/
theorem resume {α : Type} (f : α → α) (s : α) (n m : ℕ) :
    f^[m] (f^[n] s) = f^[n+m] s := by
  rw [Nat.add_comm, Function.iterate_add_apply]

/-- The absolute search radius R encloses the proposed center and the
incumbent root about the same seed. Twice R thus covers the incumbent.
Uniqueness comes from the actual checked disk, independently of Halley. -/
theorem anchored {c : Parameter} {g : Grid} {p : ℕ} {b : Disk.Box}
    {seed incumbent : ℂ} {R : ℝ} {ρ ε : ℚ}
    (hp : 0 < p) (run : Disk.scan g c ρ p p 0 Disk.initial = some b)
    (self : Disk.selfTest g b ρ = true)
    (accept : Disk.accepts g c b ρ ε c = true)
    (proposal : dist c.value seed ≤ R) (target : dist incumbent seed ≤ R)
    (cover : 2*R ≤ (ρ : ℝ)) (fixed : orbit incumbent p = 0) :
    Period.LeastPeriod incumbent p ∧ dist c.value incumbent ≤ (ε : ℝ) ∧
    ‖b.d.value⁻¹ * orbit c.value p‖ ≤ (ε : ℝ) := by
  obtain ⟨root,_,period,unique,bound⟩ := Disk.common_root hp run self
  have inside : incumbent ∈ Disk.ball c ρ := by
    apply Metric.mem_closedBall.mpr
    have h := dist_triangle incumbent seed c.value
    rw [dist_comm seed c.value] at h
    linarith
  have eq := unique incumbent inside fixed
  rw [eq]
  exact ⟨period,(bound c ε accept).2.2,(bound c ε accept).2.1⟩

/-- Integer implementation of the center test. The extra unit in the
norm upper bound applies even to a zero displacement. -/
theorem center {g : Grid} {b : Disk.Box} {c : Parameter} {ρ ε : ℚ}
    (tiny : g.normUp (sub c c) ≤ ρ) (he : 0 ≤ ε) (hρ : ε ≤ ρ)
    (slope : b.t < Disk.lower b.d)
    (loss : 0 ≤ g.normUp (sub c c) * b.t)
    (check : g.normUp b.z + b.e + g.normUp (sub c c)*b.t ≤ (Disk.lower b.d-b.t)*ε) :
    Disk.selfTest g b ρ = true ∧ Disk.accepts g c b ρ ε c = true := by
  have shift : add b.z (mul (sub c c) b.d) = b.z := by
    simp [add, mul, sub]
  have grow := mul_le_mul_of_nonneg_left hρ (sub_nonneg.mpr slope.le)
  constructor
  · exact decide_eq_true ⟨he.trans hρ,slope,by linarith⟩
  · unfold Disk.accepts
    rw [shift]
    exact decide_eq_true ⟨tiny,he,check⟩

/-- Row construction preserves the overlap filter's chosen order. A single
list of paired rows represents data and temporary construction metadata. -/
def scatter {α : Type} (chunks : List (List α)) (i : ℕ) : Option α :=
  match chunks with
  | [] => none
  | first :: rest => if i < first.length then first[i]? else scatter rest (i-first.length)

theorem rows {α : Type} (chunks : List (List α)) (i : ℕ) :
    scatter chunks i = chunks.flatten[i]? := by
  induction chunks generalizing i with
  | nil => rfl
  | cons row tail ih =>
    rw [scatter, List.flatten_cons]
    split
    · exact (List.getElem?_append_left (by assumption)).symm
    · rw [List.getElem?_append_right (by omega), ih]

theorem disjoint (base a gap i j : ℕ) (inside : i < a) :
    base+i < base+a+gap+j := by omega

theorem terminal {α : Type} (chunks : List (List α)) (last sentinel : α) :
    (chunks.flatten ++ [last,sentinel])[chunks.flatten.length]? = some last ∧
    (chunks.flatten ++ [last,sentinel])[chunks.flatten.length+1]? = some sentinel := by
  simp

/-- Verification and a full recovery both count against the unverified
incumbent. The exact strict inequality handles ties and zero savings. -/
theorem profitable (base passes setup finalCheck retries replay : ℕ) :
    passes + setup + finalCheck + retries*replay < base ↔
    setup + finalCheck + retries*replay < base-passes := by omega

theorem assembly (serial longest launch prefixCost verify : ℕ) :
    longest + launch + prefixCost + verify < serial ↔
    launch + prefixCost + verify < serial-longest := by omega

/-- Exact thresholds for the archived View 5 pass-price models. -/
theorem viewFive :
    3*672 - 2*672 = (672 : ℕ) ∧
    8*948 - (5*672+675+1041) = (2508 : ℕ) := by decide

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Independent
