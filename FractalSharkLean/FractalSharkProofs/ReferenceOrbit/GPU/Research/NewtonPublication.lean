module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.StoredCorrection
import Mathlib.Tactic.Linarith

/-! The publication gate is independent of the candidate's trajectory.
The request's incumbent denotes a fresh full-width single-threaded solve
from the seed. It is needed only for a local recovery, and is checked
like the other proposal. Its disk center is fixed across all backends. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.NewtonPublication
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap
open FinalAcceptance (Request Attempt)
open IntegerScan (G Pair)

-- Retaining only a short norm in the integer scan still certifies the
-- true derivative and correction at BOTH points, including the stored one.
theorem corrections {q : Request} {g : G} {a : Attempt g} {b : Disk.Box}
    (ok : FinalAcceptance.check q g a = some b) :
    ExactCorrection.Verified q.period q.ε a.proposal ∧
    ExactCorrection.Verified q.period q.ε q.incumbent := by
  unfold FinalAcceptance.check at ok
  split at ok
  · split at ok
    · contradiction
    · rename_i out scan
      split at ok
      · rename_i pass
        obtain ⟨c,run,_,passed⟩ := FinalAcceptance.reduce scan pass
        have valid := (Disk.scan_sound (Disk.start _ _) (by omega) run).1
        simp only [Disk.acceptPair,Bool.and_eq_true] at passed
        exact ⟨ExactCorrection.actual valid passed.1.1 passed.1.2,
          ExactCorrection.actual valid passed.1.1 passed.2⟩
      · contradiction
  · contradiction

def inSearch (q : Request) (sq : ℚ) (z : ℂ) := dist z q.seed.value ^ 2 ≤ (sq:ℝ)
def isolates (q : Request) (region : ℂ → Prop) (z : ℂ) :=
  ∀ t, region t → orbit t q.period = 0 → t = z
noncomputable def localDisk (q : Request) := Disk.ball q.incumbent (2*q.ε)

def Valid (q : Request) (sq : ℚ) (x : Parameter) :=
  ExactCorrection.Verified q.period q.ε x ∧
  ∃ root, Period.LeastPeriod root q.period ∧ inSearch q sq root ∧
    dist x.value root ≤ (q.ε:ℝ) ∧
    (isolates q (inSearch q sq) root ∨
      (root ∈ localDisk q ∧ isolates q (· ∈ localDisk q) root ∧
       dist q.incumbent.value root ≤ (q.ε:ℝ) ∧
       ExactCorrection.Verified q.period q.ε q.incumbent))

-- The seed margin is enforced against the original squared radius,
-- even when the uniqueness test uses a rounded outer cover.
theorem contained {q : Request} {sq : ℚ} {g : G} {x : Parameter} {z : ℂ}
    (near : dist x.value z ≤ (q.ε:ℝ))
    (margin : (g.normUp (sub x q.seed)+q.ε)^2 ≤ sq) : inSearch q sq z := by
  have h := g.normUp_bound (sub x q.seed)
  rw [value_sub,← dist_eq_norm] at h
  have radius : dist z q.seed.value ≤ (↑(g.normUp (sub x q.seed)+q.ε):ℝ) := by
    rw [Rat.cast_add,add_comm]
    exact (dist_triangle z x.value q.seed.value).trans (add_le_add (by rwa [dist_comm]) h)
  exact (pow_le_pow_left₀ dist_nonneg radius 2).trans (by exact_mod_cast margin)

-- The successful early finish reads back the actual MPIR destination
-- and checks it using the same squared-radius guard.
theorem early {q : Request} {sq : ℚ} {g : G} {norm keep : ℕ} {a : Pair}
    {r : ℤ} {stop : ℕ → Bool} {copy : Pair → Parameter} {y : Parameter}
    (pass : StoredCorrection.run q sq g norm keep a r stop copy = some y) : Valid q sq y := by
  obtain ⟨z,_,least,mem,unique,_,near,_,correction⟩ := (StoredCorrection.sound pass).1
  exact ⟨correction,z,least,mem,near,.inl unique⟩

def same (x y : Parameter) := decide (x.x = y.x ∧ x.y = y.y)

theorem same_iff (x y : Parameter) : same x y = true ↔ x = y := by
  cases x; cases y
  simp [same]

-- One gate for fresh, partial and complete checkpoints, including CPU
-- candidates. Only a paid full-width comparison permits local recovery.
def admit (q : Request) (sq : ℚ) (g : G) (a : Attempt g) (x : Parameter)
    (comparisonReady cancelled : Bool) : Bool :=
  !cancelled &&
  decide ((g.normUp (sub a.proposal q.seed)+q.ε)^2 ≤ sq) &&
  ((same a.proposal x && decide (0 ≤ q.radius ∧ sq ≤ q.radius^2 ∧ 2*q.radius ≤ a.radius)) ||
    (comparisonReady && (same a.proposal q.incumbent && decide (a.radius = 2*q.ε)))) &&
  (FinalAcceptance.check {q with incumbent := x} g a).isSome

theorem sound {q : Request} {sq : ℚ} {g : G} {a : Attempt g} {x : Parameter}
    {ready cancelled : Bool} (h : admit q sq g a x ready cancelled = true) :
    cancelled = false ∧ a.completed = true ∧ Valid q sq x := by
  simp only [admit,same_iff,Bool.and_eq_true,Bool.not_eq_true',Bool.or_eq_true,
    decide_eq_true_eq,Option.isSome_iff_exists] at h
  obtain ⟨⟨⟨stop,guard⟩,path⟩,b,scan⟩ := h
  have done : a.completed = true := by
    by_contra bad
    rw [FinalAcceptance.incomplete _ _ _ (Bool.eq_false_iff.mpr bad)] at scan
    contradiction
  obtain ⟨ca,cx⟩ := corrections scan
  obtain ⟨root,mem,least,_,unique,both,_⟩ := FinalAcceptance.sound scan
  have left : dist a.proposal.value root ≤ (q.ε:ℝ) := (both a.proposal (by simp)).2.2
  have right : dist x.value root ≤ (q.ε:ℝ) := (both x (by simp)).2.2
  refine ⟨stop,done,cx,root,least,contained left guard,right,?_⟩
  rcases path with ⟨_,pos,cover,wide⟩ | ⟨_,center,radius⟩
  · left
    have center := g.normUp_bound (sub a.proposal q.seed)
    rw [value_sub,← dist_eq_norm] at center
    have envelope : (sq:ℝ) ≤ (q.radius:ℝ)^2 := by exact_mod_cast cover
    have positive : (0:ℝ) ≤ q.radius := by exact_mod_cast pos
    have outer : 2*(q.radius:ℝ) ≤ a.radius := by exact_mod_cast wide
    have inside : dist a.proposal.value q.seed.value ≤ q.radius := by
      have gap : (↑(g.normUp (sub a.proposal q.seed)+q.ε):ℝ)^2 ≤ (sq:ℝ) := by exact_mod_cast guard
      rw [Rat.cast_add] at gap
      have dist : dist a.proposal.value q.seed.value + (q.ε:ℝ) ≤ q.radius := by
        have le : (↑(g.normUp (sub a.proposal q.seed)):ℝ)+(q.ε:ℝ) ≤ q.radius := by
          nlinarith [gap.trans envelope]
        exact (add_le_add center le_rfl).trans le
      linarith [dist_nonneg (x := a.proposal.value) (y := root)]
    intro t ht fixed
    have bound : dist t q.seed.value ≤ q.radius := by
      unfold inSearch at ht
      nlinarith [ht.trans envelope]
    apply unique t _ fixed
    rw [Disk.ball,Metric.mem_closedBall]
    rw [dist_comm] at inside
    exact (dist_triangle t q.seed.value a.proposal.value).trans (by linarith)
  · right
    rw [center,radius] at mem unique
    rw [center] at left ca
    exact ⟨mem,unique,left,ca⟩

-- Mixed wide/local results agree because both roots are in the seed
-- region. Two local results use exactly the same comparison disk.
theorem agree {q : Request} {sq : ℚ} {x y : Parameter} (a : Valid q sq x) (b : Valid q sq y) :
    ∃ root, Period.LeastPeriod root q.period ∧ inSearch q sq root ∧
      dist x.value root ≤ (q.ε:ℝ) ∧ dist y.value root ≤ (q.ε:ℝ) ∧
      dist x.value y.value ≤ 2*(q.ε:ℝ) := by
  obtain ⟨_,z,least,inside,hx,choice⟩ := a
  obtain ⟨_,w,other,within,hy,mode⟩ := b
  have id : w = z := by
    rcases choice with wide | ⟨_,localUnique,_⟩
    · exact wide w within other.2.1
    rcases mode with wide | ⟨mem,_⟩
    · exact (wide z inside least.2.1).symm
    exact localUnique w mem other.2.1
  subst w
  exact ⟨z,least,inside,hx,hy,(dist_triangle _ z _).trans (by rw [dist_comm z]; linarith)⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.NewtonPublication
