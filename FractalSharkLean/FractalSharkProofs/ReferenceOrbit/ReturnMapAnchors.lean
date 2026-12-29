module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapCertificates
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! # Selecting a usable wide anchor

Each product can return one wide state in addition to the ordinary
windows. The choice uses exponents only. The following guarantees are
about that choice and the legally consumed prefix, not about a promise
to find all near returns. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapAnchors
noncomputable section

/-- Index is relative to the launch. The shared storage exponent offset
does not affect ordering within one launch. -/
structure Row where
  index : ℕ
  score : ℤ
  value : ℂ

def magnitude (x : ℂ) : ℝ := max |x.re| |x.im|

def Row.normal (r : Row) (offset : ℤ) : Prop :=
  (2:ℝ)^(r.score + offset - 1) ≤ magnitude r.value ∧
    magnitude r.value < 2^(r.score + offset)

/-- A score from the larger of the two component exponents has exactly
the binade needed for the maximum norm, even near an axis. -/
theorem max_exponent {x : ℂ} {i j offset : ℤ} {index : ℕ}
    (re : (2:ℝ)^(i+offset-1) ≤ |x.re| ∧ |x.re| < 2^(i+offset))
    (im : (2:ℝ)^(j+offset-1) ≤ |x.im| ∧ |x.im| < 2^(j+offset)) :
    (Row.mk index (max i j) x).normal offset := by
  unfold Row.normal magnitude
  dsimp only
  rcases le_total i j with h|h
  · rw [max_eq_right h]
    exact ⟨im.1.trans (le_max_right _ _),max_lt
      (re.2.trans_le (zpow_le_zpow_right₀ (by norm_num) (by omega))) im.2⟩
  rw [max_eq_left h]
  exact ⟨re.1.trans (le_max_left _ _),max_lt re.2
    (im.2.trans_le (zpow_le_zpow_right₀ (by norm_num) (by omega)))⟩

/-- CaptureLeadingPair retains the first row in a tie. -/
def choose (old row : Row) : Row :=
  if row.score < old.score then row else old

theorem keeps_first {a b : Row} (tie : a.score = b.score) : choose a b = a := by
  simp [choose,tie]

theorem selected (first : Row) (rest : List Row) :
    let best := rest.foldl choose first
    best ∈ first :: rest ∧ ∀ r ∈ first :: rest, best.score ≤ r.score := by
  induction rest generalizing first with
  | nil => simp
  | cons row rest ih =>
    obtain ⟨here,bound⟩ := ih (choose first row)
    have lo := bound _ List.mem_cons_self
    dsimp only [List.foldl]
    have firstOrRow : choose first row = first ∨ choose first row = row := by
      unfold choose
      split <;> simp
    have better : (choose first row).score ≤ first.score ∧
        (choose first row).score ≤ row.score := by
      unfold choose
      split <;> omega
    constructor
    · rcases List.mem_cons.mp here with h|h
      · rw [h]
        simpa using firstOrRow.imp_right (fun s => Or.inl s)
      exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ h)
    intro r hr
    rcases List.mem_cons.mp hr with rfl|hr
    · exact lo.trans better.1
    rcases List.mem_cons.mp hr with rfl|hr
    · exact lo.trans better.2
    exact bound _ (List.mem_cons_of_mem _ hr)

/-- An exponent-only minimum loses strictly less than a factor of two
in max norm. The squared maximum consequently loses less than four. -/
theorem factor_two {first candidate : Row} {rest : List Row} {offset : ℤ}
    (normal : ∀ r ∈ first :: rest, r.normal offset) (mem : candidate ∈ first :: rest) :
    let best := rest.foldl choose first
    magnitude best.value < 2 * magnitude candidate.value ∧
    (magnitude best.value)^2 < 4 * (magnitude candidate.value)^2 := by
  obtain ⟨seen,order⟩ := selected first rest
  have top := (normal _ seen).2
  have lower := (normal _ mem).1
  have step := order candidate mem
  have gap : magnitude (rest.foldl choose first).value < 2 * magnitude candidate.value := by
    refine top.trans_le ((zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2)
      (add_le_add_left step offset)).trans ?_)
    rw [show candidate.score+offset = (candidate.score+offset-1)+1 by omega,
      zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), zpow_one,mul_comm]
    exact mul_le_mul_of_nonneg_left lower (by norm_num)
  have nn : 0 ≤ magnitude (rest.foldl choose first).value :=
    (abs_nonneg _).trans (le_max_left _ _)
  exact ⟨gap,by simpa [mul_pow,show (2:ℝ)^2 = 4 by norm_num] using
    pow_lt_pow_left₀ gap nn (by decide : 2 ≠ 0)⟩

/-- If a return is uniquely smallest at binade resolution then it is
the selected wide sample. A projection match alone does not establish it. -/
theorem unique_anchor {first wanted : Row} {rest : List Row}
    (seen : wanted ∈ first :: rest) (isolated : ∀ r ∈ first :: rest,
      r ≠ wanted → wanted.score < r.score) : rest.foldl choose first = wanted := by
  obtain ⟨here,best⟩ := selected first rest
  exact Classical.byContradiction fun h => (not_lt_of_ge (best _ seen)) (isolated _ here h)

/-- Host acceptance also requires that this launch actually consumed
the winning index. A speculative suffix can win the score, but is then
not a source of wide training data. -/
def read (base used i : ℕ) (r : Row) : Option ℂ :=
  if base ≤ i ∧ i < base+used ∧ i-base = r.index then some r.value else none

theorem read_iff {base used i : ℕ} {r : Row} {v : ℂ} :
    read base used i r = some v ↔ i = base + r.index ∧ r.index < used ∧ v = r.value := by
  unfold read
  split
  · simp only [Option.some.injEq]
    constructor
    · exact fun h => ⟨by omega,by omega,h.symm⟩
    exact fun h => h.2.2.symm
  simp only [reduceCtorEq]
  constructor
  · simp
  exact fun h => by omega

/-- Why exact recurrence of an offset matters. A previous small input
and another nearby state need not form an observation for this length.
Sorting indices and finding the *exact* difference is enough. -/
theorem pair_iff {base₁ base₂ used₁ used₂ i j p : ℕ} {x y : Row} {u v : ℂ}
    (a : read base₁ used₁ i x = some u) (b : read base₂ used₂ j y = some v) :
    j = i+p ↔ base₂ + y.index = base₁ + x.index + p := by
  rw [(read_iff.mp a).1,(read_iff.mp b).1]

/-- The complete 64-bit MPIR limbs in a wide capture lose at most
one 32-bit GPU word. This is a storage statement, not a claim that
the discarded word was zero. -/
theorem wide_width (limbs : ℕ) :
    64*(limbs/2) ≤ 32*limbs ∧ 32*limbs ≤ 64*(limbs/2)+32 := by omega

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapAnchors
