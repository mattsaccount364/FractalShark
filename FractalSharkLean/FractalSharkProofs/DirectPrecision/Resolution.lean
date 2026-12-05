module

public import FractalSharkProofs.DirectPrecision.Sweep
public import Mathlib.Data.Finset.Prod
import Std.Data.HashSet.Lemmas

/-! Pixel addressability for the direct renderer. Only the two one-dimensional
coordinate lists are materialized. The Cartesian products below are specifications. -/

@[expose] public section

namespace FractalSharkProofs.DirectPrecision.Resolution

open ReferenceOrbit.PrecisionEstimate

def coordinates (center pitch : ℚ) (n : ℕ) : List ℚ :=
  (List.range n).map fun (i : ℕ) => center + ((i : ℚ) + 1/2 - (n : ℚ)/2) * pitch

def columns (s : Screen) := coordinates s.center.x s.pitch s.width
def rows (s : Screen) := coordinates s.center.y s.pitch s.height

theorem coordinates_pixel (s : Screen) {i j : ℕ} (hi : i < s.width) (hj : j < s.height) :
    (columns s)[i]? = some (s.pixel i j).x ∧ (rows s)[j]? = some (s.pixel i j).y := by
  have aux (n i : ℕ) (h : i < n) : (List.range n)[i]? = some i := by simp [h]
  simp only [columns, rows, coordinates, List.getElem?_map, aux _ _ hi, aux _ _ hj,
    Option.map_some, Screen.pixel, and_self]

/-- A captured range limit avoids constructing the same large power of two
for each scalar. The comparison and rounding order are those of Format.checked. -/
def converter (f : Format) : ℚ → Option ℚ :=
  let largest := f.largest
  fun x => let q := f.round x; if |q| ≤ largest then some q else none

theorem converter_eq (f : Format) : converter f = f.checked := rfl

abbrev Entry := ℚ × Option ℚ

def entries (f : Format) (coords : List ℚ) : List Entry :=
  let convert := converter f
  coords.map fun c => (c, convert c)

theorem entries_pixel (s : Screen) (f : Format) {i j : ℕ} (hi : i < s.width) (hj : j < s.height) :
    (entries f (columns s))[i]? = some ((s.pixel i j).x, f.checked (s.pixel i j).x) ∧
    (entries f (rows s))[j]? = some ((s.pixel i j).y, f.checked (s.pixel i j).y) := by
  obtain ⟨hx,hy⟩ := coordinates_pixel s hi hj
  simp [entries, List.getElem?_map, hx, hy, converter_eq]

def within (allowance : ℚ) (a : Entry) : Bool :=
  a.2.any fun q => decide (|q - a.1| ≤ allowance)

def values (a : List Entry) : List ℚ := a.filterMap Prod.snd

def distinct (a : List Entry) : ℕ := (Std.HashSet.ofList (values a)).size

theorem distinct_eq (a : List Entry) : distinct a = (values a).toFinset.card := by
  let h := Std.HashSet.ofList (values a)
  have hn : h.toList.Nodup := by simpa [List.Nodup] using h.distinct_toList
  have he : h.toList.toFinset = (values a).toFinset := by ext; simp [h]
  rw [← he, List.toFinset_card_of_nodup hn, Std.HashSet.length_toList]
  rfl

/-- Finite rounded complex inputs of the full rectangle, with duplicates removed. -/
def pixelKey (ab : Entry × Entry) : Option (ℚ × ℚ) := do
  return (← ab.1.2, ← ab.2.2)

theorem pixelKey_parameter (f : Format) (c : Parameter) :
    pixelKey ((c.x, converter f c.x), (c.y, converter f c.y)) =
      (f.parameter c).map (fun q => (q.x, q.y)) := by
  simp only [pixelKey, Format.parameter, converter_eq]
  cases f.checked c.x <;> cases f.checked c.y <;> rfl

theorem distinct_product (a b : List Entry) :
    distinct a * distinct b = (((a ×ˢ b).filterMap pixelKey).toFinset).card := by
  rw [distinct_eq, distinct_eq, ← Finset.card_product]
  congr 1
  ext ⟨x,y⟩
  simp only [Finset.mem_product, List.mem_toFinset, values, List.mem_filterMap]
  constructor
  · rintro ⟨⟨u, hu, hux⟩, ⟨v, hv, hvy⟩⟩
    exact ⟨(u,v), List.mem_product.mpr ⟨hu,hv⟩, by simp [pixelKey, hux, hvy]⟩
  · rintro ⟨⟨u,v⟩, huv, he⟩
    obtain ⟨hu,hv⟩ := List.mem_product.mp huv
    cases hx : u.2 <;> cases hy : v.2 <;> simp [pixelKey, hx, hy] at he
    obtain ⟨rfl,rfl⟩ := he
    exact ⟨⟨u, hu, hx⟩, ⟨v, hv, hy⟩⟩

/-- Applies both to finite inputs and to componentwise inclusive tolerances.
Counting the indices retains the multiplicity of coincident rounded values. -/
theorem count_product (a b : List Entry) (p : Entry → Bool) :
    a.countP p * b.countP p = (a ×ˢ b).countP (fun xy => p xy.1 && p xy.2) := by
  induction a with
  | nil => simp
  | cons x xs ih =>
    cases h : p x <;> simp [h, ih, List.countP_map, Function.comp_def,
      Nat.add_mul, Nat.add_comm]

theorem within_iff (d : ℚ) (a : Entry) :
    within d a ↔ ∃ q, a.2 = some q ∧ |q - a.1| ≤ d := by
  cases h : a.2 <;> simp [within, h]

structure Measurement where
  finite : ℕ
  distinctInputs : ℕ
  withinTolerance : ℕ
deriving DecidableEq, Repr

def measure (a b : List Entry) (allowance : ℚ) : Measurement :=
  ⟨a.countP (·.2.isSome) * b.countP (·.2.isSome), distinct a * distinct b,
   a.countP (within allowance) * b.countP (within allowance)⟩

/-- Relate all three reported numbers to an explicit visit to every pixel.
The executable computes only the left hand side. -/
theorem measure_sound (a b : List Entry) (d : ℚ) :
    measure a b d = ⟨(a ×ˢ b).countP (fun ab => (pixelKey ab).isSome),
      ((a ×ˢ b).filterMap pixelKey).toFinset.card,
      (a ×ˢ b).countP (fun ab => within d ab.1 && within d ab.2)⟩ := by
  have key (ab : Entry × Entry) : (pixelKey ab).isSome = (ab.1.2.isSome && ab.2.2.isSome) := by
    cases h : ab.1.2 <;> cases k : ab.2.2 <;> simp [pixelKey,h,k]
  simp only [measure, key, ← count_product, distinct_product]
  rw [count_product a b (fun x => x.2.isSome)]

/-- Equal rounded parameters determine every subsequent rounded state. -/
theorem collision_states (f : Format) {a b : Parameter} (h : f.parameter a = f.parameter b)
    (n : ℕ) : roundedStates f a n = roundedStates f b n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    cases n with
    | zero => exact h
    | succ n => change (f.parameter a).bind _ = (f.parameter b).bind _; rw [h, ih]

theorem collision_outcome (f : Format) {a b : Parameter} (h : f.parameter a = f.parameter b)
    (cap : ℕ) : outcome (rounded f a) cap = outcome (rounded f b) cap := by
  have eq : rounded f a = rounded f b := funext fun n =>
    congrArg (Option.map Parameter.value) (collision_states f h n)
  rw [eq]

/-- Stop on the first overflow or repeated coordinate. Coarse widths at a deep
zoom usually fail after only two conversions. A hash collision never implies
equality of the two rationals. -/
def fresh (convert : ℚ → Option ℚ) (seen : Std.HashSet ℚ) : List ℚ → Bool
  | [] => true
  | x :: xs => match convert x with
    | none => false
    | some q => if q ∈ seen then false else fresh convert (seen.insert q) xs

theorem fresh_iff (convert : ℚ → Option ℚ) (seen : Std.HashSet ℚ) (xs : List ℚ) :
    fresh convert seen xs ↔
      (∀ x ∈ xs, ∃ q, convert x = some q ∧ q ∉ seen) ∧ (xs.map convert).Nodup := by
  induction xs generalizing seen with
  | nil => simp [fresh]
  | cons x xs ih =>
    cases hx : convert x with
    | none => simp [fresh, hx]
    | some q =>
      by_cases hq : q ∈ seen
      · simp [fresh, hx, hq]
      · simp [fresh, hx, hq, ih, List.mem_map, Std.HashSet.mem_insert]
        grind

def axisResolved (f : Format) (xs : List ℚ) : Prop :=
  (∀ x ∈ xs, (f.checked x).isSome) ∧ (xs.map f.checked).Nodup

/-- Distinctness concerns pixel indices, even if a caller were to supply
two identical exact coordinates. -/
theorem axisResolved_indices (f : Format) (n : ℕ) (coord : ℕ → ℚ) :
    axisResolved f ((List.range n).map coord) ↔
      (∀ i < n, (f.checked (coord i)).isSome) ∧
      ∀ i < n, ∀ j < n, f.checked (coord i) = f.checked (coord j) → i = j := by
  simp [axisResolved, List.map_map, List.nodup_map_iff_inj_on List.nodup_range,
    Function.comp_def]

def fits (f : Format) (xs ys : List ℚ) : Bool :=
  let convert := converter f
  fresh convert ∅ xs && fresh convert ∅ ys

theorem fits_iff (f : Format) (xs ys : List ℚ) :
    fits f xs ys ↔ axisResolved f xs ∧ axisResolved f ys := by
  simp [fits, converter_eq, fresh_iff, axisResolved, Option.isSome_iff_exists]

/-- Check the supported widths in ascending order. Round-to-nearest partitions
need not be nested, so a binary search can skip a valid smaller width. -/
def minimum (e : ℕ) (xs ys : List ℚ) : Option ℕ :=
  (List.range' 3 (16384 - 3 + 1)).find? fun p => fits ⟨e,p⟩ xs ys

theorem minimum_some (e p : ℕ) (xs ys : List ℚ) :
    minimum e xs ys = some p ↔
      (axisResolved ⟨e,p⟩ xs ∧ axisResolved ⟨e,p⟩ ys) ∧ (3 ≤ p ∧ p < 16385) ∧
      ∀ j, 3 ≤ j → j < p → ¬ (axisResolved ⟨e,j⟩ xs ∧ axisResolved ⟨e,j⟩ ys) := by
  simp [minimum, List.find?_range'_eq_some, List.mem_range'_1, Bool.eq_false_iff, fits_iff]

theorem minimum_none (e : ℕ) (xs ys : List ℚ) :
    minimum e xs ys = none ↔ ∀ j, 3 ≤ j → j < 16385 →
      ¬ (axisResolved ⟨e,j⟩ xs ∧ axisResolved ⟨e,j⟩ ys) := by
  simp [minimum, fits_iff]

end FractalSharkProofs.DirectPrecision.Resolution
