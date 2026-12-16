module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ScaledDisk
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.DivisionGrid
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ExactCorrection
import Mathlib.Tactic.Linarith

/-! Tie certification to the stored coordinate, including any truncation
during publication. The original search radius is supplied squared to
FeatureFinder. A dyadic outer radius is sufficient for uniqueness but
would be unsound as a substitute for the last containment test. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.StoredCorrection
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap
open IntegerScan (G Pair pair box)
open FinalAcceptance (Request)

-- No rounding hypothesis on y. In a native implementation read back the
-- actual destination into a temporary before committing to the caller.
def check (q : Request) (sq : ℚ) (g : G) (a : Pair) (r : ℤ)
    (s : DualRadius.Joint) (y : Parameter) : Bool :=
  decide (0 ≤ q.radius ∧ sq ≤ q.radius^2 ∧ (g.normUp (sub y q.seed)+q.ε)^2 ≤ sq) &&
  (DualRadius.gate q g a r s).isSome &&
  (CorrectingScan.finish {q with incumbent := y} g a r (box g s.small)).isSome

-- A correction at a grid center and a second check of the stored copy
-- share the very same period-long evaluation.
def run (q : Request) (sq : ℚ) (g : G) (norm keep : ℕ) (a : Pair) (r : ℤ)
    (stop : ℕ → Bool) (copy : Pair → Parameter) : Option Parameter := do
  let s ← ScaledDisk.calculate q g norm keep a r stop
  let x ← DivisionGrid.correct g a s.small.z s.small.d
  let y := copy x
  if check q sq g a r s y then some y else none

def Valid (q : Request) (sq : ℚ) (y : Parameter) : Prop :=
  ∃ (root : ℂ) (slope : ℂ),
    Period.LeastPeriod root q.period ∧ dist root q.seed.value ^ 2 ≤ (sq : ℝ) ∧
    (∀ z, dist z q.seed.value ^ 2 ≤ (sq : ℝ) → orbit z q.period = 0 → z = root) ∧
    ‖slope⁻¹ * orbit y.value q.period‖ ≤ (q.ε : ℝ) ∧ dist y.value root ≤ (q.ε : ℝ) ∧
    slope ≠ 0 ∧ ExactCorrection.Verified q.period q.ε y

theorem checked {q : Request} {sq : ℚ} {g : G} {norm keep : ℕ} {a : Pair}
    {r : ℤ} {stop : ℕ → Bool} {s : DualRadius.Joint} {y : Parameter}
    (h : ScaledDisk.calculate q g norm keep a r stop = some s)
    (ok : check q sq g a r s y = true) : Valid q sq y := by
  simp only [check,Bool.and_eq_true,decide_eq_true_eq,Option.isSome_iff_exists] at ok
  obtain ⟨⟨⟨positive,cover,guard⟩,x,large⟩,u,small⟩ := ok
  have accepted : ScaledDisk.run q g norm keep a r stop = some x := by
    simpa only [ScaledDisk.run,h,Option.bind_eq_bind,Option.bind_some] using large
  obtain ⟨_,z,_,_,_,unique,_⟩ := ScaledDisk.sound accepted
  obtain ⟨b,scan,enclosure,_⟩ := ScaledDisk.witness h
  obtain ⟨tight,_⟩ := DualRadius.projections scan
  change CorrectingScan.scan g norm a r q.period stop q.period 0 default = some b.small at tight
  have exactRun : CorrectingScan.run {q with incumbent := y} g norm a r stop = some u := by
    simp only [CorrectingScan.run,tight,Option.bind_eq_bind,Option.bind_some]
    exact ScaledDisk.finish (ScaledDisk.projection g enclosure) small
  obtain ⟨w,prop,root,_,least,inside,_,bounds,_⟩ := CorrectingScan.sound exactRun
  have id : root = z := unique root inside least.2.1
  have both := (bounds y (by simp)).2
  have near : dist y.value root ≤ (q.ε : ℝ) := both.2
  have mem : dist root q.seed.value ≤ (↑(g.normUp (sub y q.seed)+q.ε) : ℝ) := by
    have bound := g.normUp_bound (sub y q.seed)
    rw [value_sub,← dist_eq_norm] at bound
    rw [Rat.cast_add, add_comm]
    exact (dist_triangle root y.value q.seed.value).trans
      (add_le_add (by rwa [dist_comm]) bound)
  have contained : dist root q.seed.value ^ 2 ≤ (sq : ℝ) :=
    (pow_le_pow_left₀ dist_nonneg mem 2).trans (by exact_mod_cast guard)
  refine ⟨root,w.d.value,least,contained,?_,both.1,near,?_,(ExactCorrection.pair exactRun).2⟩
  · intro t ht ht'
    have up : (sq:ℝ) ≤ (q.radius:ℝ)^2 := by exact_mod_cast cover
    have pos : (0:ℝ) ≤ q.radius := by exact_mod_cast positive
    exact (unique t (by nlinarith [ht.trans up]) ht').trans id.symm
  · intro zero
    have dn := (CorrectingScan.proposed prop).1
    have realPart := congrArg Complex.re zero
    have imagPart := congrArg Complex.im zero
    have xr : w.d.x = 0 := by exact_mod_cast (show (w.d.x:ℝ) = 0 from realPart)
    have yi : w.d.y = 0 := by exact_mod_cast (show (w.d.y:ℝ) = 0 from imagPart)
    exact dn (by simp [normSq,xr,yi])

theorem sound {q : Request} {sq : ℚ} {g : G} {norm keep : ℕ} {a : Pair}
    {r : ℤ} {stop : ℕ → Bool} {copy : Pair → Parameter} {y : Parameter}
    (ok : run q sq g norm keep a r stop copy = some y) :
    Valid q sq y ∧ ∃ (s : DualRadius.Joint) (x : Pair),
      ScaledDisk.calculate q g norm keep a r stop = some s ∧
      CorrectingScan.proposal g (pair g a) (pair g s.small.z) (pair g s.small.d) =
        some (pair g x) ∧ y = copy x := by
  simp only [run,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
  obtain ⟨s,h,x,hx,ok⟩ := ok
  split at ok
  · rename_i test
    cases ok
    refine ⟨checked h test,s,x,h,?_,rfl⟩
    rw [← DivisionGrid.signed,hx,Option.map_some]
  · contradiction

-- Search identity is independent of predictor, outer radius rounding,
-- grid, and requested accuracy. This also covers a full-width restart.
theorem agreement {q q' : Request} {sq : ℚ} {x y : Parameter} (hp : q.period = q'.period)
    (hs : q.seed = q'.seed) (left : Valid q sq x) (right : Valid q' sq y) :
    ∃ z, Period.LeastPeriod z q.period ∧ dist x.value z ≤ (q.ε : ℝ) ∧
      dist y.value z ≤ (q'.ε : ℝ) ∧ dist x.value y.value ≤ (q.ε : ℝ)+q'.ε := by
  obtain ⟨z,_,least,_,uniq,_,dx,_⟩ := left
  obtain ⟨w,_,least',inside,_,_,dy,_⟩ := right
  have id := uniq w (by rw [hs]; exact inside) (by rw [hp]; exact least'.2.1)
  subst w
  exact ⟨z,least,dx,dy,(dist_triangle x.value z y.value).trans
    (add_le_add dx (by rwa [dist_comm]))⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.StoredCorrection
