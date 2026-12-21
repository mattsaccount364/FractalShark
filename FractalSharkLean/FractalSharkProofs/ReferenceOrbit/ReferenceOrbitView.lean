module
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

/-! The reference orbit display operates on stored samples. A missing sample
or a rejected projection contributes nothing to any cell. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ReferenceOrbitView

theorem address {x y : ℝ} {w h : ℕ} (hx : 0 ≤ x) (hy : 0 ≤ y)
    (right : x < w) (bottom : y < h) :
    ⌊y⌋₊ * w + ⌊x⌋₊ < h*w := by
  calc
    _ < ⌊y⌋₊ * w + w := Nat.add_lt_add_left ((Nat.floor_lt hx).mpr right) _
    _ = (⌊y⌋₊ + 1)*w := (Nat.succ_mul _ _).symm
    _ ≤ h*w := Nat.mul_le_mul_right _ ((Nat.floor_lt hy).mpr bottom)

variable {n : ℕ}
def hits (samples : List (Option (Fin n))) (i : Fin n) := samples.count (some i)

theorem conservation (samples : List (Option (Fin n))) :
    ∑ i, hits samples i = (samples.filter Option.isSome).length := by
  induction samples with
  | nil => simp [hits]
  | cons head tail ih =>
    cases head with
    | none => simpa [hits,List.count_cons] using ih
    | some j =>
      have step (i : Fin n) :
          hits (some j :: tail) i = hits tail i + if j=i then 1 else 0 := by
        simp [hits,List.count_cons]
      simp only [step,Finset.sum_add_distrib,ih]
      simp

theorem reorder {a b : List (Option (Fin n))} (h : a.Perm b) : hits a = hits b := by
  funext i
  exact h.count_eq _

/-- OrbitDensity indexes a 16 by 16 tile by its upper left pixel. The
second address is the row-major index inside that tile, including when
the drawable has partial tiles along the bottom or right edge. -/
def tile (width x y : ℕ) : ℕ × ℕ :=
  ((y - y%16)*width + (x - x%16), y%16*16 + x%16)

def projectTile (width : ℕ) (cell : ℕ × ℕ) : ℕ × ℕ :=
  (cell.1%width + cell.2%16, cell.1/width + cell.2/16)

theorem tile_roundtrip {w h x y : ℕ} (hx : x < w) (hy : y < h) :
    (tile w x y).1 < h*w ∧ (tile w x y).2 < 256 ∧
    projectTile w (tile w x y) = (x,y) := by
  have left : x - x%16 < w := by omega
  have pos : 0 < w := by omega
  unfold projectTile tile
  simp only
  refine ⟨?_, by omega, ?_⟩
  · calc
      _ < (y - y%16)*w + w := Nat.add_lt_add_left left _
      _ = (y - y%16+1)*w := (Nat.succ_mul _ _).symm
      _ ≤ h*w := Nat.mul_le_mul_right _ (by omega)
  · rw [Nat.add_comm ((y - y%16)*w), Nat.mul_comm (y - y%16),
      Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt left, Nat.add_mul_div_left _ _ pos,
      Nat.div_eq_of_lt left]
    exact Prod.ext (by simp only; omega) (by simp only; omega)

/-- Six doubling steps from a singleton to half exposure. Changing the
base of both logarithms leaves the ratio unchanged. Empty cells use the
background and do not evaluate this expression in the renderer. -/
noncomputable def intensity (k : ℕ) : ℝ :=
  Real.log k / (Real.log k + 6 * Real.log 2)

theorem color {k j : ℕ} (pos : 0 < k) (le : k ≤ j) :
    0 ≤ intensity k ∧ intensity k ≤ intensity j ∧ intensity j < 1 := by
  have hk : (1 : ℝ) ≤ k := by exact_mod_cast pos
  have hj : (k : ℝ) ≤ j := by exact_mod_cast le
  have nonneg := Real.log_nonneg hk
  have mono := Real.log_le_log (lt_of_lt_of_le zero_lt_one hk) hj
  have c : 0 < 6 * Real.log 2 := mul_pos (by norm_num) (Real.log_pos (by norm_num))
  have dk := add_pos_of_nonneg_of_pos nonneg c
  have dj := add_pos_of_nonneg_of_pos (nonneg.trans mono) c
  unfold intensity
  refine ⟨div_nonneg nonneg dk.le, (div_le_div_iff₀ dk dj).mpr ?_,
    (div_lt_one dj).mpr (lt_add_of_pos_right _ c)⟩
  rw [mul_add, mul_add, mul_comm (Real.log (k : ℝ)) (Real.log (j : ℝ))]
  exact add_le_add_right (mul_le_mul_of_nonneg_right mono c.le) _

/-- A suffix hitting only other pixels, even a much brighter neighbor,
cannot change this cell's count or the color computed from that count. -/
theorem pixel_local {α : Type} (a b : List (Option (Fin n))) (i : Fin n)
    (untouched : some i ∉ b) (palette : ℕ → α) :
    palette (hits (a ++ b) i) = palette (hits a i) := by
  simp [hits, List.count_append, List.count_eq_zero_of_not_mem untouched]

/-- Ring slots are assigned at publication, before presentation coalesces
frames. A clipped endpoint is stored as none and also uses one slot. -/
def record (next : ℕ) (slots : ℕ → Option (Fin n)) :
    List (Option (Fin n)) → (ℕ → Option (Fin n))
  | [] => slots
  | p :: rest => record (next + 1) (fun i => if i = next % 8 then p else slots i) rest

theorem unmodified_slot (next i : ℕ) (slots : ℕ → Option (Fin n))
    (xs : List (Option (Fin n))) (outside : ∀ j < xs.length, i ≠ (next + j) % 8) :
    record next slots xs i = slots i := by
  induction xs generalizing next slots with
  | nil => rfl
  | cons p xs ih =>
    simp only [List.length_cons] at outside
    have first : i ≠ next % 8 := by simpa using outside 0 (by omega)
    rw [record, ih]
    · simp [first]
    · intro j hj
      simpa [Nat.add_assoc, Nat.add_comm 1 j] using outside (j+1) (by omega)

/-- All eight sectors recover the exact published endpoint and its age,
including when the slot number wraps around. -/
theorem activity_window (next : ℕ) (slots : ℕ → Option (Fin n))
    (p : Option (Fin n)) (later : List (Option (Fin n))) (recent : later.length < 8) :
    record next slots (p :: later) (next % 8) = p ∧
    ((next + later.length) % 8 + 8 - next % 8) % 8 = later.length := by
  refine ⟨?_, by omega⟩
  rw [record, unmodified_slot]
  · simp
  · intro j hj
    omega

/-- Successful final frames of matching extent. A display barrier drains
this reduction before reading the paired generation and iteration buffer. -/
structure Frame (α : Type) where
  sequence : ℕ
  source : Option ℕ
  iterations : α

variable {α β : Type}
def publish (old fresh : Frame α) :=
  if old.sequence < fresh.sequence then fresh else old

theorem late (old fresh : Frame α) (h : old.sequence < fresh.sequence) :
    publish (publish old fresh) old = fresh := by
  simp [publish,h,not_lt.mpr h.le]

/-- Navigation acts on the independent viewport. Coalescing projections
must preserve the ordered fold of the gestures, even across resizes. -/
def navigate (s : Frame α × β) (g : β → β) := (s.1,g s.2)

theorem restore (f : Frame α) (v : β) (gestures : List (β → β)) :
    gestures.foldl navigate (f,v) = (f,gestures.foldl (fun x g => g x) v) := by
  induction gestures generalizing v with
  | nil => rfl
  | cons g tail ih => exact ih (g v)

/-- At a tick the cursor is the length of the last consumed prefix.
The host vector may have been relocated, and many callbacks may have
been skipped. Only the suffix following the cursor is processed. -/
def accumulate (h : Fin n → ℕ) (pending : List (Option (Fin n))) :=
  fun i => h i + hits pending i

theorem append_hits (head tail : List (Option (Fin n))) :
    accumulate (hits head) ((head ++ tail).drop head.length) = hits (head ++ tail) := by
  funext i
  simp [accumulate,hits,List.count_append]

/-- Batches may have arbitrary lengths, including the first delayed
backfill, and include invalid projections. Each accepted hit occurs once. -/
theorem batch_fold (prior : List (Option (Fin n))) (batches : List (List (Option (Fin n)))) :
    batches.foldl accumulate (hits prior) = hits (prior ++ batches.flatten) := by
  induction batches generalizing prior with
  | nil => simp
  | cons chunk rest ih =>
    have step : accumulate (hits prior) chunk = hits (prior ++ chunk) := by
      simpa using append_hits prior chunk
    simp only [List.foldl_cons,step,ih,List.flatten_cons,List.append_assoc]

theorem batch_count (prior : List (Option (Fin n))) (batches : List (List (Option (Fin n)))) :
    ∑ i, batches.foldl accumulate (hits prior) i =
      ((prior ++ batches.flatten).filter Option.isSome).length := by
  rw [batch_fold,conservation]

/-- CPU progress counts logical iterations. A compressed prefix with no
additional stored waypoint does not duplicate the last physical sample. -/
theorem sparse_tick (prior : List (Option (Fin n))) :
    accumulate (hits prior) (prior.drop prior.length) = hits prior := by
  simpa using append_hits prior []

/-- A prefix can be sparse and its vector can move between observations.
Counting each new stored waypoint exactly once bounds every bin by the
logical number of orbit samples, including the initial zero. -/
theorem stable_tick (prior current : List (Option (Fin n)))
    (stable : prior <+: current) (done : ℕ) (sparse : current.length ≤ done+1) (i : Fin n) :
    let h := accumulate (hits prior) (current.drop prior.length)
    h = hits current ∧ h i ≤ done+1 := by
  obtain ⟨tail, rfl⟩ := stable
  dsimp only
  rw [append_hits]
  exact ⟨rfl, le_trans List.count_le_length sparse⟩

/-- With the physical prefix length representable, no individual 64-bit
histogram increment can overflow. The bound includes the initial zero. -/
theorem counter_bound (samples : List (Option (Fin n))) (i : Fin n)
    (fits : samples.length < 2^64) : hits samples i < 2^64 :=
  lt_of_le_of_lt List.count_le_length fits

/-- Pending work for one ordered sequence. Terminal includes a normal
frame and the cancellation tombstone. Progress cannot replace either. -/
inductive Pending (β : Type) where
  | empty
  | preview (p : β)
  | terminal

def enqueue (q : Pending β) (live : Bool) (p : β) :=
  match q with
  | .terminal => Pending.terminal
  | _ => if live then .preview p else q

theorem coalesce (q : Pending β) (a b : β) :
    enqueue (enqueue q true a) true b = enqueue q true b := by
  cases q <;> rfl

theorem stale (q : Pending β) (p : β) : enqueue q false p = q := by
  cases q <;> rfl

theorem retired (p : β) (live : Bool) :
    enqueue .terminal live p = .terminal := by rfl

/-- The remembered frame includes the generation, settings and pixels.
Progress is an overlay with no write access to the retained value. -/
def showProgress (state : Frame α × Option β) (p : β) := (state.1,some p)

theorem cancel (f : Frame α) (ticks : List β) :
    (ticks.foldl showProgress (f,none)).1 = f := by
  suffices ∀ visible : Option β, (ticks.foldl showProgress (f,visible)).1 = f from this none
  induction ticks with
  | nil => intro; rfl
  | cons p more ih => intro; exact ih (some p)

/-- Millisecond scheduling, relative to the start of the GPU build.
The first and all subsequent snapshots require a 500 ms gap. There
is no catch-up burst after a delayed batch. -/
def due (last : Option ℕ) (now : ℕ) : Prop :=
  match last with
  | none => 500 ≤ now
  | some previous => previous + 500 ≤ now

theorem cadence {first last count : ℕ} (start : due none first)
    (steps : first + count * 500 ≤ last) :
    count + 1 ≤ last / 500 := by
  change 500 ≤ first at start
  omega

/-- Accepted batch timestamps, in milliseconds, including missed
opportunities and a final horizon at which rendering is done. -/
def schedule (previous : Option ℕ) (horizon : ℕ) : List ℕ → Prop
  | [] => True
  | now :: rest => due previous now ∧ now ≤ horizon ∧ schedule (some now) horizon rest

theorem schedule_gap {horizon : ℕ} (ticks : List ℕ) {previous : ℕ}
    (start : previous ≤ horizon) (valid : schedule (some previous) horizon ticks) :
    previous + ticks.length * 500 ≤ horizon := by
  induction ticks generalizing previous with
  | nil => simpa
  | cons now rest ih =>
    obtain ⟨gap, within, tail⟩ := valid
    change previous + 500 ≤ now at gap
    have := ih within tail
    simp only [List.length_cons]
    omega

/-- The producer is silent on a short orbit. An arbitrarily late first
or subsequent tick cannot create additional publication opportunities. -/
theorem schedule_bound {horizon : ℕ} (ticks : List ℕ) (valid : schedule none horizon ticks) :
    ticks.length ≤ horizon / 500 := by
  cases ticks with
  | nil => exact Nat.zero_le _
  | cons first rest =>
    obtain ⟨start, within, tail⟩ := valid
    have h := cadence start (schedule_gap rest within tail)
    simpa [List.length_cons] using h

/-- A color pass reads its original generation and captured render facts
together. The current selection may have changed or the cache may have
been purged. A new allocation invalidates counts even if the size matches. -/
structure Buffer (α : Type) where
  watermark : ℕ
  retained : Option (Frame α)

def replace (b : Buffer α) : Buffer α := {b with retained := none}

def finish (b : Buffer α) (matchesLayout : Bool) (f : Frame α) : Buffer α :=
  if matchesLayout ∧ b.watermark < f.sequence then ⟨f.sequence, some f⟩ else b

theorem replace_late (b : Buffer α) (f : Frame α) (layout : Bool)
    (lateFrame : f.sequence ≤ b.watermark) :
    (finish (replace b) layout f).retained = none := by
  simp [finish,replace,not_lt.mpr lateFrame]

theorem layout_rejected (b : Buffer α) (f : Frame α) :
    finish b false f = b := by simp [finish]

/-- Model a run of editing, eviction, replacement and completion events.
Between physical presentations the previous image stays authoritative. -/
inductive Edit (α β : Type) where
  | settings (value : β)
  | clearCache
  | allocate
  | complete (layout : Bool) (f : Frame α)

structure Display (α β : Type) where
  current : β
  buffer : Buffer α
  shown : Option (Frame α)
  cached : Option ℕ

def edit (s : Display α β) : Edit α β → Display α β
  | .settings value => { s with current := value }
  | .clearCache => { s with cached := none }
  | .allocate => { s with buffer := replace s.buffer }
  | .complete layout f => { s with buffer := finish s.buffer layout f }

theorem shown_history (s : Display α β) (work : List (Edit α β)) :
    (work.foldl edit s).shown = s.shown := by
  induction work generalizing s with
  | nil => rfl
  | cons e rest ih =>
    rw [List.foldl_cons, ih]
    cases e <;> rfl

/-- A palette transfer can modify colors but has no access to the
producer attached to retained counts. No retained counts means no image. -/
def recolor (b : Buffer α) (color : α → β) : Option (Frame β) :=
  b.retained.map fun f => ⟨f.sequence, f.source, color f.iterations⟩

theorem recolor_source (b : Buffer α) (color : α → β) :
    (recolor b color).map Frame.source = b.retained.map Frame.source := by
  simp [recolor, Function.comp_def]

theorem empty_recolor (b : Buffer α) (color : α → β) :
    recolor (replace b) color = none := by rfl

end FractalSharkProofs.ReferenceOrbit.ReferenceOrbitView
