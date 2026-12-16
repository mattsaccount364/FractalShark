module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.CompletionCosts
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Model
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Parallelism in iteration time within one resident cooperative launch.
Fine segments all consume the old boundary vector. A serial cheap sweep
may correct their outputs. Publication compares every internal junction
with the uncorrected fine output, never with the cheap approximation. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.SegmentPilot

variable {S : Type}

-- State includes anything carried across a boundary, such as the
-- derivative, iteration cap, terminal reason, cursor and accumulated error.
def serial (f : ℕ → S → S) (x : S) : ℕ → S
  | 0 => x
  | j+1 => f j (serial f x j)

structure Repair (S : Type) where
  apply : ℕ → S → S → S → S
  fixed : ∀ i a y, apply i a a y = y

def plain : Repair S := ⟨fun _ _ _ y => y,by intros; rfl⟩

-- An unreliable cheap propagator can change later guesses arbitrarily.
-- The diagonal identity is all that the progress proof needs.
def corrected [AddCommGroup S] (cheap : ℕ → S → S) : Repair S :=
  ⟨fun j old new y => y + (cheap j new - cheap j old), by intros; simp⟩

def wave (r : Repair S) (f : ℕ → S → S) (x : S) (old : ℕ → S) : ℕ → S
  | 0 => x
  | j+1 => r.apply j (old j) (wave r f x old j) (f j (old j))

def starts (f : ℕ → S → S) (x : S) (guess : ℕ → S) (k : ℕ) :=
  ∀ j < k, guess j = serial f x j

-- k>0 segments have k inputs and only k-1 internal boundaries.
-- The last fine output is a result. It requires no accurate prediction.
def passes (f : ℕ → S → S) (x : S) (guess : ℕ → S) (k : ℕ) :=
  guess 0 = x ∧ ∀ j, j+1 < k → guess (j+1) = f j (guess j)

theorem acceptance {k : ℕ} (pos : 0 < k) (f : ℕ → S → S) (x : S) (guess : ℕ → S) :
    passes f x guess k ↔ starts f x guess k := by
  constructor
  · rintro ⟨a,h⟩ j hj
    induction j with
    | zero => exact a
    | succ j ih => rw [h j hj,ih (by omega),serial]
  · intro h
    refine ⟨h 0 pos,fun j hj => ?_⟩
    rw [h _ hj,h _ (by omega),serial]

theorem progress (r : Repair S) (f : ℕ → S → S) (x : S) (s : ℕ → S) (k : ℕ)
    (ok : starts f x s k) : starts f x (wave r f x s) (k+1) := by
  intro j hj
  induction j with
  | zero => rfl
  | succ j ih => rw [wave,ih (by omega),ok j (by omega),r.fixed,serial]

theorem finish (r : Repair S) (f : ℕ → S → S) (x : S) (s : ℕ → S)
    (anchor : s 0 = x) (n : ℕ) : passes f x ((wave r f x)^[n] s) (n+1) := by
  rw [acceptance (by omega)]
  induction n with
  | zero =>
    intro j hj
    have : j = 0 := by omega
    subst j
    exact anchor
  | succ n ih =>
    rw [Function.iterate_succ_apply']
    exact progress r f x _ _ ih

-- Count the partition independently from the recurrence. Segments
-- may be unequal, for example when splitting a prime number of steps.
def offset (span : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | j+1 => offset span j + span j

def segments (step : S → S) (span : ℕ → ℕ) (j : ℕ) := step^[span j]

theorem endpoint (step : S → S) (span : ℕ → ℕ) (x : S) (j : ℕ) :
    serial (segments step span) x j = step^[offset span j] x := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [serial,ih,offset,Nat.add_comm,Function.iterate_add_apply]
    rfl

-- This covers intermediate emitted points, including terminal flags.
-- A deterministic compression or checkpoint pass over them is unchanged.
theorem emitted {step : S → S} {span : ℕ → ℕ} {x : S} {s : ℕ → S} {k j : ℕ}
    (ok : passes (segments step span) x s k) (active : j < k) (t : ℕ) :
    step^[t] (s j) = step^[offset span j+t] x := by
  rw [(acceptance (by omega) _ _ _).mp ok j active,endpoint,Nat.add_comm,
    Function.iterate_add_apply]

def cut (n k j : ℕ) := n*j/k
def lengths (n k j : ℕ) := cut n k (j+1) - cut n k j

theorem cover (n k j : ℕ) : offset (lengths n k) j = cut n k j := by
  induction j with
  | zero => simp [offset,cut]
  | succ j ih =>
    rw [offset,ih,lengths,Nat.add_sub_of_le]
    exact Nat.div_le_div_right (Nat.mul_le_mul_left n (Nat.le_succ j))

theorem entire (n : ℕ) {k : ℕ} (pos : 0 < k) : offset (lengths n k) k = n := by
  rw [cover,cut,Nat.mul_div_cancel _ pos]

-- The pilot and subsequent serial cheap sweeps, launch overhead and
-- certificate are outside the parallel fine portion. A no-go result
-- assumes a partition cannot compute a step faster than the full grid.
def cost (n k waves fine sync serialWork : ℕ) :=
  serialWork + waves*sync + waves*rounds n k*fine

theorem no_gain {n k waves fine base : ℕ} (pos : 0 < k) (many : k ≤ waves)
    (slower : base ≤ fine) (sync serialWork : ℕ) :
    n*base + serialWork + waves*sync ≤ cost n k waves fine sync serialWork := by
  have le : n ≤ waves*rounds n k := by
    rw [Nat.mul_comm]
    exact ((rounds_le pos).mp le_rfl).trans (Nat.mul_le_mul_left _ many)
  have := Nat.mul_le_mul le slower
  unfold cost
  omega

theorem budget {n k waves sync serialWork deadline top : ℕ}
    (quote : CompletionCosts.ceiling deadline (serialWork+waves*sync)
      (waves*rounds n k) = some top) (fine : ℕ) :
    cost n k waves fine sync serialWork ≤ deadline ↔ fine ≤ top :=
  CompletionCosts.quoted quote fine

theorem max_length (n j : ℕ) {k : ℕ} (pos : 0 < k) :
    lengths n k j ≤ rounds n k := by
  have le : n*(j+1) ≤ n*j+rounds n k*k := by
    rw [Nat.mul_succ]
    exact Nat.add_le_add_left ((rounds_le pos).mp le_rfl) _
  have h : n*(j+1)/k ≤ (n*j+rounds n k*k)/k := Nat.div_le_div_right le
  rw [Nat.add_mul_div_right _ _ pos] at h
  unfold lengths cut
  omega

-- Guard the correction if a speculative segment overflows. Equality
-- uses the complete state, including any terminal flag. A failed cheap
-- evaluation can simply return the old fine result.
def guarded [DecidableEq S] (update : ℕ → S → S → S → S) : Repair S :=
  ⟨fun i a b y => if a = b then y else update i a b y,by intros; simp⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.SegmentPilot
