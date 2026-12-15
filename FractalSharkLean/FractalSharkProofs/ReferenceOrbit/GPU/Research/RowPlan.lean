module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Traversal
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! LA construction, stage omission and repeated use. Summaries act on the
whole detector state, including the unfinished row and all emitted rows.
Equality of endpoints alone does not establish equality of row tables. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.RowPlan
variable {A S B : Type}

def summary (step : S → A → S) (xs : List A) : S → S := fun s => xs.foldl step s

theorem concatenate (step : S → A → S) (a b : List A) :
    summary step (a++b) = summary step b ∘ summary step a := by
  funext s
  exact List.foldl_append

-- Ordered parallel scan of chunk summaries. Each suffix receives the
-- exact incoming detector state. Append the terminal row only once.
theorem chunks (step : S → A → S) (finish : S → B) (s : S) (xs : List (List A)) :
    finish ((xs.map (summary step)).foldl (fun q f => f q) s) =
    finish (summary step xs.flatten s) := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih =>
    rw [List.map_cons,List.foldl_cons,ih,List.flatten_cons,concatenate]
    rfl

theorem reuse (step : S → A → S) (finish : S → B) (s saved : S) (a b : List A)
    (valid : saved = summary step a s) :
    finish (summary step b saved) = finish (summary step (a++b) s) := by
  rw [concatenate,valid]
  rfl

-- Copying immutable pages is safe only up to the first dirty input,
-- with exclusive upper endpoints. The key includes format and routing.
def stable (key : Bool) (dirty start len : ℕ) := key && decide (start+len ≤ dirty)
theorem cover (key : Bool) (dirty start len i : ℕ)
    (ok : stable key dirty start len = true) (mem : i < len) :
    key = true ∧ start+i < dirty := by
  simp only [stable,Bool.and_eq_true,decide_eq_true_eq] at ok
  exact ⟨ok.1,by omega⟩

theorem crossing : stable true 256 252 5 = false ∧ stable false 256 252 4 = false := by decide

-- Metadata compaction must round-trip both fields, even for the
-- sentinel. A failed width check selects the uncompressed representation.
theorem roundtrip (row tag base limit : ℕ) (a : tag < base) (b : row < limit) :
    (tag+base*row)%base = tag ∧ (tag+base*row)/base = row ∧
    tag+base*row < base*limit := by
  have pos : 0 < base := by omega
  refine ⟨by simp [Nat.mod_eq_of_lt a],?_,?_⟩
  · rw [Nat.add_mul_div_left _ _ pos,Nat.div_eq_of_lt a,zero_add]
  · have h := Nat.mul_le_mul_left base b
    rw [Nat.mul_succ] at h
    omega

-- Eliding a stage is allowed only if it produces exactly the fallback
-- state, including the destination, consumed iterations and rebase state.
theorem skipStage (consume : S → B) (next fallback : S → S) (s : S)
    (same : next s = fallback s) : consume (next s) = consume (fallback s) := by rw [same]

theorem reject (x t a b e f : ℚ) (lo : a-e ≤ x) (hi : t ≤ b+f)
    (guard : b+f ≤ a-e) : ¬ x < t := by linarith

theorem accept (x t a b e f : ℚ) (hi : x ≤ a+e) (lo : b-f ≤ t)
    (guard : a+e < b-f) : x < t := by linarith

-- At equality a non-strict fast acceptance changes row selection.
theorem boundary : (1:ℚ)+1 ≤ 2-0 ∧ ¬ (2:ℚ) < 2 := by norm_num

def price (build upload frame frames : ℕ) := build+upload+frames*frame

theorem repay (b b' u u' f f' n : ℕ) :
    price b' u' f' n < price b u f n ↔
      (b':ℤ)+u'-b-u < (n:ℤ)*(f-f' : ℤ) := by
  unfold price
  rw [mul_sub]
  omega

-- Detecting boundaries and replaying each chunk may require two passes.
-- The break-even budget includes all copying and summary storage.
theorem span (serial detect replay copy workers : ℕ) (w : 0 < workers) :
    detect+(replay+workers-1)/workers+copy < serial ↔
      detect+copy < serial ∧ replay ≤ (serial-detect-copy-1)*workers := by
  by_cases h : detect+copy < serial
  · have h₁ : (replay+workers-1)/workers < serial-detect-copy ↔
        replay+workers-1 < (serial-detect-copy)*workers := Nat.div_lt_iff_lt_mul w
    have h₂ : (serial-detect-copy)*workers = (serial-detect-copy-1)*workers+workers := by
      rw [← Nat.succ_mul, show (serial-detect-copy-1).succ = serial-detect-copy by omega]
    rw [h₂] at h₁
    constructor
    · intro lt
      have := h₁.mp (by omega)
      exact ⟨h,by omega⟩
    · intro ok
      have := h₁.mpr (by omega)
      omega
  · have nonneg := Nat.zero_le ((replay+workers-1)/workers)
    exact iff_of_false (by omega) (fun a => h a.1)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.RowPlan
