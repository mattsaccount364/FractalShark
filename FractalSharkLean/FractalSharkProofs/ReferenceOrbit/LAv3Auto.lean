module

public import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-! Selection and persistence contracts for the promoted GPU LA v3 path.
The zoom is the value delivered to the comparison after MPIR arithmetic.
The deep boundary is the value of the binary64 *source literal*. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Auto

inductive Scalar | single | double | pair
  deriving DecidableEq, Repr

inductive Algorithm
  | cpu | cpuBLA | cpuHDRv2 | direct | perturbOnly
  | v2 (scalar : Scalar) (hdr : Bool)
  | v3 (scalar : Scalar) (hdr : Bool)
  deriving DecidableEq, Repr

def deep : ℚ := 8673617379884035 * 2^60

-- The decimal lies below the midpoint with the next binary64 value.
-- Treating the literal as exact 10^34 would give the wrong lower edge.
theorem literal :
    (2:ℕ)^52 ≤ 8673617379884035 ∧ 8673617379884035 < (2:ℕ)^53 ∧
    deep < 10^34 ∧ (10:ℚ)^34 < deep + 2^59 := by norm_num [deep]

def cpuChoice (zoom : ℚ) :=
  if zoom < 10^9 then Algorithm.cpu
  else if zoom < deep then Algorithm.cpuBLA else Algorithm.cpuHDRv2

def resolve (zoom : ℚ) (gpu : Bool) : Algorithm :=
  if !gpu then cpuChoice zoom
  else if zoom < 10^4 then .direct
  else if zoom < 10^9 then .perturbOnly
  else if zoom < deep then .v3 .single false else .v3 .single true

def usesTable : Algorithm → Bool
  | .v2 .. | .v3 .. | .cpuBLA | .cpuHDRv2 => true
  | _ => false

theorem cpu (z : ℚ) : resolve z false = cpuChoice z := rfl

theorem gpu (z : ℚ) :
    (resolve z true = .direct ↔ z < 10^4) ∧
    (resolve z true = .perturbOnly ↔ 10^4 ≤ z ∧ z < 10^9) ∧
    (resolve z true = .v3 .single false ↔ 10^9 ≤ z ∧ z < deep) ∧
    (resolve z true = .v3 .single true ↔ deep ≤ z) ∧
    (usesTable (resolve z true) = true ↔ 10^9 ≤ z) := by
  have cut : (10:ℚ)^9 < deep := by norm_num [deep]
  simp only [resolve,Bool.not_true,Bool.false_eq_true,ite_false]
  split_ifs <;> simp [usesTable] <;> grind

theorem noGpuV2 (z : ℚ) (s : Scalar) (h : Bool) : resolve z true ≠ .v2 s h := by
  simp only [resolve,Bool.not_true,Bool.false_eq_true,ite_false]
  split_ifs <;> simp

-- The explicit selection is left alone. Feature zoom requests HDR32,
-- and a rejected request fails setup instead of running the GPU path.
def choose (z : ℚ) (gpu : Bool) (explicit : Option Algorithm) :=
  explicit.getD (resolve z gpu)
def feature (accepted : Bool) : Option Algorithm :=
  if accepted then some (.v3 .single true) else none

theorem explicit (z : ℚ) (gpu : Bool) (a : Algorithm) : choose z gpu (some a) = a := rfl

-- For the same immutable inputs to a deterministic renderer this covers
-- all outputs, including all iteration counts. It makes no claim that a
-- saved viewport with a rounded radius supplies identical inputs.
theorem same {α : Type} (render : Algorithm → α) {z : ℚ} (eligible : 10^9 ≤ z) :
    render (choose z true none) = render (.v3 .single (decide (deep ≤ z))) := by
  change render (resolve z true) = _
  by_cases h : deep ≤ z
  · rw [(gpu z).2.2.2.1.mpr h,decide_eq_true h]
  · rw [(gpu z).2.2.1.mpr ⟨eligible,lt_of_not_ge h⟩,decide_eq_false h]

-- The format signature identifies the scalar. For a location without
-- an orbit only the exponent-range flag comes from the zoom comparison.
def saved (isDouble : Bool) (embedded : Option Bool) (zoom : ℚ) :=
  Algorithm.v3 (if isDouble then .double else .single) (embedded.getD (decide (deep ≤ zoom)))

theorem embedded_format (double hdr : Bool) (x y : ℚ) :
    saved double (some hdr) x = saved double (some hdr) y := rfl

theorem location {z : ℚ} (h : 10^9 ≤ z) : saved false none z = resolve z true := by
  exact (same id h).symm

def limit32 : ℕ := 2^31-2
def limit64 : ℕ := 2^63-2
def counter (n : ℕ) := if n ≤ limit32 then 32 else 64

-- The LOCATION count is the pixel limit. The in-memory capacity also
-- contains z₀. The reference header's RefIt is a different field.
def load (n : ℕ) := if n < 2^(counter n)-1 then some (n+1) else none
def save (capacity : ℕ) := capacity - 1

-- LoadOrbitBin checks the unsigned capacity including z₀. Separately
-- SetNumIterations clips to INT_MAX-1 for the chosen counter width.
def renderCount (n : ℕ) := min n (if counter n = 32 then limit32 else limit64)

theorem unsigned_capacity (n : ℕ) :
    load n = some (n+1) ↔ n ≤ 2^64-2 := by
  unfold load counter
  split_ifs <;> unfold limit32 at * <;> norm_num at * <;> omega

theorem usable_count (n : ℕ) : renderCount n = n ↔ n ≤ limit64 := by
  unfold renderCount counter
  split_ifs <;> unfold limit32 limit64 at * <;> norm_num at *
  omega

theorem roundtrip {n : ℕ} (valid : n ≤ limit64) :
    load n = some (n+1) ∧ save (n+1) = n ∧
    n+1 < 2^(counter n-1) ∧ counter (save (n+1)) = counter n := by
  have h : save (n+1) = n := by simp [save]
  rw [h]
  unfold load counter
  unfold limit64 at valid
  split_ifs <;> unfold limit32 at * <;> norm_num at * <;> omega

theorem many (n times : ℕ) :
    (fun x => save (x+1))^[times] n = n := by
  have f : (fun x => save (x+1)) = id := by funext x; simp [save]
  rw [f]
  induction times with
  | zero => rfl
  | succ t ih => exact ih

theorem boundary :
    counter limit32 = 32 ∧ counter (limit32+1) = 64 ∧
    load (2^64-1) = none ∧ counter (save ((limit32+1-1)+1)) = 32 := by decide

-- Range conversion may underflow even if the file contained a positive
-- finite mantissa. Both checks precede their respective reciprocal.
def reciprocal (finite validExponent : Bool) (radius : ℚ) : Option ℚ :=
  if finite && validExponent && 0 < radius then some (2/radius) else none

theorem guarded {f e : Bool} {r z : ℚ} (ok : reciprocal f e r = some z) :
    f = true ∧ e = true ∧ 0 < r ∧ z*r = 2 := by
  unfold reciprocal at ok
  split at ok
  · rename_i checks
    simp only [Bool.and_eq_true,decide_eq_true_eq] at checks
    cases ok
    exact ⟨checks.1.1,checks.1.2,checks.2,div_mul_cancel₀ _ checks.2.ne'⟩
  · contradiction

end FractalSharkProofs.ReferenceOrbit.LAv3.Auto
