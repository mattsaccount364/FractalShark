module

public import FractalSharkProofs.ReferenceOrbit.SampleConversion
public import Mathlib.Analysis.Complex.Norm
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Simple reference compression. Replay uses the same deterministic
reduced-arithmetic step on both sides of the encoder/decoder boundary. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.SimpleReplay

/-- The Lossy RC cursor's binary search expressed with an exclusive upper
bound. The returned boundary is the first index after the predecessor. -/
def upperBound (atIndex : ℕ → ℕ) (target lo hi : ℕ) : ℕ :=
  if lo < hi then
    let mid := (lo + hi) / 2
    if atIndex mid ≤ target then upperBound atIndex target (mid + 1) hi
    else upperBound atIndex target lo mid
  else lo
termination_by hi - lo
decreasing_by all_goals omega

theorem upperBound_spec (atIndex : ℕ → ℕ) (target count lo hi : ℕ)
    (horder : StrictMono atIndex) (hle : lo ≤ hi) (hcount : hi ≤ count)
    (left : ∀ j, j < lo → atIndex j ≤ target)
    (right : ∀ j, hi ≤ j → j < count → target < atIndex j) :
    let out := upperBound atIndex target lo hi
    lo ≤ out ∧ out ≤ hi ∧ (∀ j, j < out → atIndex j ≤ target) ∧
      (∀ j, out ≤ j → j < count → target < atIndex j) := by
  by_cases h : lo < hi
  · let mid := (lo + hi) / 2
    have hmidLo : lo ≤ mid := by dsimp [mid]; omega
    have hmidHi : mid < hi := by dsimp [mid]; omega
    by_cases hread : atIndex mid ≤ target
    · have hleft : ∀ j, j < mid + 1 → atIndex j ≤ target := by
        intro j hj
        exact (horder.monotone (by omega)).trans hread
      have ih := upperBound_spec atIndex target count (mid + 1) hi horder (by omega)
        hcount hleft right
      rw [upperBound, ite_eq_left h]
      change (let out := if atIndex mid ≤ target then upperBound atIndex target (mid + 1) hi
          else upperBound atIndex target lo mid; _)
      rw [ite_eq_left hread]
      dsimp only at ih ⊢
      exact ⟨by omega, ih.2⟩
    · have hright : ∀ j, mid ≤ j → j < count → target < atIndex j := by
        intro j hj _
        exact (lt_of_not_ge hread).trans_le (horder.monotone hj)
      have ih := upperBound_spec atIndex target count lo mid horder hmidLo
        (hmidHi.le.trans hcount) left hright
      rw [upperBound, ite_eq_left h]
      change (let out := if atIndex mid ≤ target then upperBound atIndex target (mid + 1) hi
          else upperBound atIndex target lo mid; _)
      rw [ite_eq_right hread]
      dsimp only at ih ⊢
      exact ⟨ih.1, ih.2.1.trans hmidHi.le, ih.2.2⟩
  · have he : lo = hi := by omega
    rw [upperBound, ite_eq_right h]
    exact ⟨le_rfl, hle, left, he ▸ right⟩
termination_by hi - lo
decreasing_by all_goals omega

/-- The directory and recurrence do not inspect coordinates. A word-level
instance can therefore keep the actual origin, including signed zeros and
its HDR exponents. The numerical error bounds below use complex values. -/
structure Table (α : Type) (seed : α) where
  last : ℕ
  count : ℕ
  positive : 0 < count
  index : ℕ → ℕ
  value : ℕ → α
  first : index 0 = 0
  origin : value 0 = seed
  ordered : StrictMono index
  inRange : ∀ j, j < count → index j ≤ last

variable {α : Type} {seed : α}

def Table.Covers (t : Table α seed) (waypoint sample : ℕ) : Prop :=
  waypoint < t.count ∧ t.index waypoint ≤ sample ∧
    (waypoint + 1 < t.count → sample < t.index (waypoint + 1))

theorem Table.cover_unique (t : Table α seed) {i j n : ℕ}
    (hi : t.Covers i n) (hj : t.Covers j n) : i = j := by
  rcases hi with ⟨hic, hil, hih⟩
  rcases hj with ⟨hjc, hjl, hjh⟩
  by_cases hlt : i < j
  · have h := (hih (by omega)).trans_le ((t.ordered.monotone (by omega)).trans hjl)
    omega
  by_cases hgt : j < i
  · have h := (hjh (by omega)).trans_le ((t.ordered.monotone (by omega)).trans hil)
    omega
  omega

def Table.predecessor (t : Table α seed) (n : ℕ) : ℕ := upperBound t.index n 1 t.count - 1

theorem Table.predecessor_covers (t : Table α seed) (n : ℕ) : t.Covers (t.predecessor n) n := by
  let out := upperBound t.index n 1 t.count
  have left : ∀ j, j < 1 → t.index j ≤ n := by
    intro j hj
    rw [show j = 0 by omega, t.first]
    omega
  have spec : 1 ≤ out ∧ out ≤ t.count ∧ (∀ j, j < out → t.index j ≤ n) ∧
      (∀ j, out ≤ j → j < t.count → n < t.index j) :=
    upperBound_spec t.index n t.count 1 t.count t.ordered t.positive le_rfl left
      (fun _ hj hk => False.elim ((not_lt_of_ge hj) hk))
  change out - 1 < t.count ∧ t.index (out - 1) ≤ n ∧
    (out - 1 + 1 < t.count → n < t.index (out - 1 + 1))
  exact ⟨by omega, spec.2.2.1 _ (by omega), fun hj => spec.2.2.2 _ (by omega) hj⟩

def advance (step : α → α) (z : α) : ℕ → α
  | 0 => z
  | n + 1 => step (advance step z n)

def Table.replay (t : Table α seed) (step : α → α) (waypoint sample : ℕ) : α :=
  advance step (t.value waypoint) (sample - t.index waypoint)

def Table.read (t : Table α seed) (step : α → α) (sample : ℕ) : α :=
  t.replay step (t.predecessor sample) sample

structure Cache (α : Type) where
  waypoint : ℕ
  sample : ℕ
  value : α

def Cache.Valid (cache : Cache α) (t : Table α seed) (step : α → α) : Prop :=
  t.Covers cache.waypoint cache.sample ∧ cache.value = t.replay step cache.waypoint cache.sample

theorem Cache.hit {t : Table α seed} {step : α → α} {cache : Cache α} (h : cache.Valid t step) :
    cache.value = t.read step cache.sample := by
  rw [h.2, Table.read, t.cover_unique h.1 (t.predecessor_covers _)]

/-- The sequential path either advances the cached value or loads the next
waypoint. The caller can try either cache slot first. -/
def Cache.next (t : Table α seed) (step : α → α) (cache : Cache α) : Cache α :=
  if cache.waypoint + 1 < t.count ∧ t.index (cache.waypoint + 1) ≤ cache.sample + 1 then
    ⟨cache.waypoint + 1, cache.sample + 1, t.value (cache.waypoint + 1)⟩
  else ⟨cache.waypoint, cache.sample + 1, step cache.value⟩

theorem Cache.next_valid {t : Table α seed} {step : α → α} {cache : Cache α} (h : cache.Valid t step) :
    (cache.next t step).Valid t step := by
  obtain ⟨⟨hc, hlo, hhi⟩, hvalue⟩ := h
  unfold Cache.next
  split
  · rename_i hcross
    have heq : t.index (cache.waypoint + 1) = cache.sample + 1 := by
      have hh := hhi hcross.1
      have hl := hcross.2
      omega
    constructor
    · change t.Covers (cache.waypoint + 1) (cache.sample + 1)
      refine ⟨hcross.1, heq.le, ?_⟩
      intro _
      rw [← heq]
      exact t.ordered (Nat.lt_succ_self _)
    · simp [Table.replay, heq, advance]
  · rename_i hcross
    constructor
    · change t.Covers cache.waypoint (cache.sample + 1)
      exact ⟨hc, by omega, fun hnext => lt_of_not_ge (fun hh => hcross ⟨hnext, hh⟩)⟩
    · change step cache.value = t.replay step cache.waypoint (cache.sample + 1)
      rw [hvalue, Table.replay, Table.replay,
        show cache.sample + 1 - t.index cache.waypoint =
          cache.sample - t.index cache.waypoint + 1 by omega, advance]

theorem Cache.sequential_read {t : Table α seed} {step : α → α} {cache : Cache α}
    (h : cache.Valid t step) : (cache.next t step).value = t.read step (cache.sample + 1) := by
  have hindex : (cache.next t step).sample = cache.sample + 1 := by
    unfold Cache.next
    split <;> rfl
  simpa only [hindex] using Cache.hit (Cache.next_valid h)

/-- Between two corrections the compressor's post-check replay state
matches the decoder, by induction from the stored payload. -/
theorem encoder_segment_matches (t : Table α seed) (step : α → α) (simulated : ℕ → α)
    (j n : ℕ) (h : t.Covers j n) (seed : simulated (t.index j) = t.value j)
    (between : ∀ i, t.index j ≤ i → i < n → simulated (i + 1) = step (simulated i)) :
    simulated n = t.read step n := by
  have hr (k : ℕ) (hk : t.index j + k ≤ n) :
      simulated (t.index j + k) = advance step (t.value j) k := by
    induction k with
    | zero => exact seed
    | succ k ih =>
      rw [show t.index j + (k + 1) = (t.index j + k) + 1 by omega,
        between _ (by omega) (by omega), advance, ih (by omega)]
  rw [Table.read, ← t.cover_unique h (t.predecessor_covers n), Table.replay]
  have hn := hr (n - t.index j) (by have := h.2.1; omega)
  rwa [show t.index j + (n - t.index j) = n by have := h.2.1; omega] at hn

/-- A retained waypoint has zero additional error. A skipped waypoint
uses the actual positive stored scale, and adds the numerical allowances
of both sides of the strict simulated comparison. -/
theorem skipped_error_le (payload simulated : ℂ) {scale lhs rhs lerr rerr : ℝ}
    (positive : 0 < scale)
    (hleft : |lhs - scale * ‖simulated - payload‖ ^ 2| ≤ lerr)
    (hright : |rhs - ‖payload‖ ^ 2| ≤ rerr) (skipped : lhs < rhs) :
    ‖simulated - payload‖ ≤ Real.sqrt ((‖payload‖ ^ 2 + lerr + rerr) / scale) := by
  have hs : scale * ‖simulated - payload‖ ^ 2 ≤ ‖payload‖ ^ 2 + lerr + rerr := by
    linarith only [(abs_le.mp hleft).1, (abs_le.mp hright).2, skipped]
  have hq : ‖simulated - payload‖ ^ 2 ≤ (‖payload‖ ^ 2 + lerr + rerr) / scale := by
    exact (le_div_iff₀ positive).2 (by simpa only [mul_comm] using hs)
  rw [← Real.sqrt_sq (norm_nonneg (simulated - payload))]
  exact Real.sqrt_le_sqrt hq

/-- Add waypoint replay error to the allowance for conversion from MPIR. -/
theorem decoded_error_le {format : SampleConversion.Format} {mpir reduced decoded : ℂ}
    {replayError : ℝ} (hr : SampleConversion.convert format mpir.re = some reduced.re)
    (hi : SampleConversion.convert format mpir.im = some reduced.im)
    (h : norm1 (decoded - reduced) ≤ replayError) :
    norm1 (decoded - mpir) ≤ replayError + SampleConversion.complexAllowance format mpir := by
  rw [show decoded - mpir = (decoded - reduced) + (reduced - mpir) by ring]
  exact (norm1_add_le _ _).trans (add_le_add h (SampleConversion.pair_error hr hi))

theorem skipped_decoded_error_le {format : SampleConversion.Format}
    {mpir reduced decoded : ℂ} {scale lhs rhs lerr rerr : ℝ}
    (hr : SampleConversion.convert format mpir.re = some reduced.re)
    (hi : SampleConversion.convert format mpir.im = some reduced.im)
    (positive : 0 < scale)
    (hleft : |lhs - scale * ‖decoded - reduced‖ ^ 2| ≤ lerr)
    (hright : |rhs - ‖reduced‖ ^ 2| ≤ rerr) (skipped : lhs < rhs) :
    norm1 (decoded - mpir) ≤
      2 * Real.sqrt ((‖reduced‖ ^ 2 + lerr + rerr) / scale) +
        SampleConversion.complexAllowance format mpir := by
  apply decoded_error_le hr hi
  have h := skipped_error_le reduced decoded positive hleft hright skipped
  unfold norm1
  linarith only [(Complex.abs_re_le_norm (decoded - reduced)).trans h,
    (Complex.abs_im_le_norm (decoded - reduced)).trans h]

end FractalSharkProofs.ReferenceOrbit.SimpleReplay
