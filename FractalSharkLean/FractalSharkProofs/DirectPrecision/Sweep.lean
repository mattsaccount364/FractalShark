module

public import FractalSharkProofs.DirectPrecision.Certificates
import Mathlib.Data.List.Nodup
import Mathlib.Data.List.Sort
import Mathlib.Tactic.Positivity

/-! Exact pixel accounting and order statistics on weighted analytic bounds. -/

@[expose] public section

namespace FractalSharkProofs.DirectPrecision

open ReferenceOrbit PrecisionEstimate

structure Screen where
  center : Parameter
  zoom : ℚ
  width : ℕ
  height : ℕ

def Screen.spanY (screen : Screen) : ℚ := 4 / screen.zoom
def Screen.pitch (screen : Screen) : ℚ := screen.spanY / screen.height
def Screen.spanX (screen : Screen) : ℚ := screen.width * screen.pitch

/-- Pixel centers in lower-left coordinates. `zoom` is the displayed
    FractalShark factor after aspect adjustment. -/
def Screen.pixel (screen : Screen) (x y : ℕ) : Parameter :=
  ⟨screen.center.x + (x + 1 / 2 - (screen.width : ℚ) / 2) * screen.pitch,
   screen.center.y + (y + 1 / 2 - (screen.height : ℚ) / 2) * screen.pitch⟩

structure Tile where
  x : ℕ
  y : ℕ
  width : ℕ
  height : ℕ
  deriving DecidableEq, Repr

def Tile.weight (tile : Tile) : ℕ := tile.width * tile.height
def Tile.Contains (tile : Tile) (x y : ℕ) : Prop :=
  tile.x ≤ x ∧ x < tile.x + tile.width ∧ tile.y ≤ y ∧ y < tile.y + tile.height

instance Tile.decidableContains (t : Tile) (x y : ℕ) : Decidable (t.Contains x y) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _))

def Tile.region (tile : Tile) (screen : Screen) : Region :=
  let lo := screen.pixel tile.x tile.y
  let hi := screen.pixel (tile.x + tile.width - 1) (tile.y + tile.height - 1)
  ⟨⟨lo.x, hi.x⟩, ⟨lo.y, hi.y⟩⟩

theorem Tile.region_contains (tile : Tile) (screen : Screen) {x y : ℕ}
    (h : tile.Contains x y) (hpitch : 0 ≤ screen.pitch) :
    (tile.region screen).Contains (screen.pixel x y) := by
  have hhighX : x ≤ tile.x + tile.width - 1 := by unfold Tile.Contains at h; omega
  have hhighY : y ≤ tile.y + tile.height - 1 := by unfold Tile.Contains at h; omega
  have hx₀ : (tile.x : ℚ) ≤ x := by exact_mod_cast h.1
  have hy₀ : (tile.y : ℚ) ≤ y := by exact_mod_cast h.2.2.1
  have hx₁ : (x : ℚ) ≤ (tile.x + tile.width - 1 : ℕ) := by exact_mod_cast hhighX
  have hy₁ : (y : ℚ) ≤ (tile.y + tile.height - 1 : ℕ) := by exact_mod_cast hhighY
  have mono (center size : ℚ) {a b : ℚ} (hab : a ≤ b) :
      center + (a + 1 / 2 - size / 2) * screen.pitch ≤
        center + (b + 1 / 2 - size / 2) * screen.pitch := by
    have h : a + 1 / 2 - size / 2 ≤ b + 1 / 2 - size / 2 := by linarith only [hab]
    exact add_le_add (le_refl center) (mul_le_mul_of_nonneg_right h hpitch)
  simp only [Tile.region, Region.Contains, Interval.Contains, Screen.pixel, Parameter.value]
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · exact_mod_cast (mono screen.center.x screen.width hx₀)
  · exact_mod_cast (mono screen.center.x screen.width hx₁)
  · exact_mod_cast (mono screen.center.y screen.height hy₀)
  · exact_mod_cast (mono screen.center.y screen.height hy₁)

/-- Split the longer pixel axis. Splitting region geometry depends only on
    dimensions and the tile budget, so all formats and caps use the same grid. -/
def Tile.bisect (tile : Tile) : Option (Tile × Tile) :=
  if 2 ≤ tile.width ∧ tile.height ≤ tile.width then
    let half := tile.width / 2
    some ({tile with width := half}, {tile with x := tile.x + half, width := tile.width - half})
  else if 2 ≤ tile.height then
    let half := tile.height / 2
    some ({tile with height := half}, {tile with y := tile.y + half, height := tile.height - half})
  else none

theorem Tile.bisect_sound {tile a b : Tile} (h : tile.bisect = some (a, b)) :
    a.weight + b.weight = tile.weight ∧ ∀ x y,
      (tile.Contains x y ↔ a.Contains x y ∨ b.Contains x y) ∧ ¬ (a.Contains x y ∧ b.Contains x y) := by
  unfold Tile.bisect at h
  split at h
  · obtain ⟨rfl, rfl⟩ : _ := Prod.mk.inj (Option.some.inj h)
    refine ⟨?_, fun x y => ⟨?_, ?_⟩⟩
    · unfold Tile.weight
      dsimp
      rw [← Nat.add_mul, Nat.add_sub_of_le (Nat.div_le_self _ _)]
    · simp only [Tile.Contains]; omega
    · simp only [Tile.Contains]; omega
  · split at h
    · obtain ⟨rfl, rfl⟩ : _ := Prod.mk.inj (Option.some.inj h)
      refine ⟨?_, fun x y => ⟨?_, ?_⟩⟩
      · unfold Tile.weight
        dsimp
        rw [← Nat.mul_add, Nat.add_sub_of_le (Nat.div_le_self _ _)]
      · simp only [Tile.Contains]; omega
      · simp only [Tile.Contains]; omega
    · contradiction

def leftBudget (priority : Ordering) (budget : ℕ) : ℕ :=
  match priority with
  | .eq => budget / 2
  | .lt => budget - max 1 (budget / 8)
  | .gt => max 1 (budget / 8)

private theorem leftBudget_bounds (priority : Ordering) {budget : ℕ} (h : 2 ≤ budget) :
    0 < leftBudget priority budget ∧ leftBudget priority budget < budget := by
  cases priority <;> simp only [leftBudget] <;> omega

/-- Geometric bisection with more leaves available on the preferred side.
    The priority affects work allocation, while both children cover the parent. -/
def partitionWith (priority : Tile → Tile → Ordering) (tile : Tile) (budget : ℕ) : List Tile :=
  if _h : 2 ≤ budget then
    match tile.bisect with
    | none => [tile]
    | some (left, right) =>
      let keep := leftBudget (priority left right) budget
      partitionWith priority left keep ++ partitionWith priority right (budget - keep)
  else [tile]
termination_by budget
decreasing_by all_goals have hb := leftBudget_bounds (priority left right) _h; omega

theorem partitionWith_sound (priority : Tile → Tile → Ordering) (tile : Tile) (budget : ℕ) :
    ((partitionWith priority tile budget).map Tile.weight).sum = tile.weight ∧
    ∀ x y, (partitionWith priority tile budget).countP (fun t => decide (t.Contains x y)) =
      if tile.Contains x y then 1 else 0 := by
  fun_induction partitionWith with
  | case1 => simp
  | case2 tile budget h left right hcut _keep ihL ihR =>
    obtain ⟨hs, hc⟩ := Tile.bisect_sound hcut
    refine ⟨by simpa only [List.map_append, List.sum_append, ihL.1, ihR.1] using hs, ?_⟩
    intro x y
    rw [List.countP_append, ihL.2, ihR.2]
    obtain ⟨hc, hd⟩ := hc x y
    by_cases ha : left.Contains x y <;> by_cases hb : right.Contains x y <;> simp_all
  | case3 => simp

theorem partitionWith_length_le (priority : Tile → Tile → Ordering) (tile : Tile) (budget : ℕ) :
    (partitionWith priority tile budget).length ≤ max 1 budget := by
  fun_induction partitionWith with
  | case1 => simp
  | case2 _ budget h left right _ keep ihL ihR =>
    simp only [List.length_append]
    have hb := leftBudget_bounds (priority left right) h
    have hL : 1 ≤ keep := by dsimp [keep]; omega
    have hR : 1 ≤ budget - keep := by dsimp [keep]; omega
    rw [max_eq_right hL] at ihL
    rw [max_eq_right hR] at ihR
    omega
  | case3 => simp

def partition (tile : Tile) (budget : ℕ) : List Tile := partitionWith (fun _ _ => .eq) tile budget

theorem partition_sound (tile : Tile) (budget : ℕ) :
    ((partition tile budget).map Tile.weight).sum = tile.weight ∧
    ∀ x y, (partition tile budget).countP (fun t => decide (t.Contains x y)) =
      if tile.Contains x y then 1 else 0 := partitionWith_sound _ tile budget

theorem partition_length_le (tile : Tile) (budget : ℕ) :
    (partition tile budget).length ≤ max 1 budget := partitionWith_length_le _ tile budget

theorem partitionWith_contains {priority : Tile → Tile → Ordering} {root tile : Tile} {budget x y : ℕ}
    (ht : tile ∈ partitionWith priority root budget) (h : tile.Contains x y) : root.Contains x y := by
  have hc := (partitionWith_sound priority root budget).2 x y
  have hp : 0 < (partitionWith priority root budget).countP (fun t => decide (t.Contains x y)) :=
    List.countP_pos_iff.mpr ⟨tile, ht, by simpa using h⟩
  by_contra hn
  exact (Nat.ne_of_gt hp) (by simpa [hn] using hc)

structure LossBounds where
  lo : ℕ
  hi : ℕ
  deriving DecidableEq, Repr

def loss (cap exact : ℕ) (rounded : Option ℕ) : ℕ :=
  match rounded with
  | none => cap
  | some n => max (exact - n) (n - exact)

def lossBounds (cap : ℕ) (exact rounded : CountRange) : LossBounds :=
  if cap < rounded.lo then ⟨cap, cap⟩
  else ⟨max (exact.lo - rounded.hi) (rounded.lo - exact.hi),
    if cap < rounded.hi then cap else max (exact.hi - rounded.lo) (rounded.hi - exact.lo)⟩

theorem lossBounds_sound {cap exact : ℕ} {rounded : Option ℕ} {a b : CountRange}
    (hex : exact ≤ cap) (ha : a.Covers cap (some exact)) (hb : b.Covers cap rounded)
    (hr : ∀ v, rounded = some v → v ≤ cap) :
    (lossBounds cap a b).lo ≤ loss cap exact rounded ∧
      loss cap exact rounded ≤ (lossBounds cap a b).hi := by
  cases rounded with
  | none =>
    simp only [CountRange.Covers, Option.getD_none, Option.getD_some] at ha hb
    unfold lossBounds loss
    split
    · simp
    · rename_i h
      simp only [ite_eq_left (by omega : cap < b.hi), le_refl, and_true, max_le_iff]
      omega
  | some v =>
    simp only [CountRange.Covers, Option.getD_some] at ha hb
    have hv := hr v rfl
    unfold lossBounds loss
    rw [ite_eq_right (by omega : ¬cap < b.lo)]
    split <;> dsimp only <;> omega

structure WeightedLoss where
  weight : ℕ
  bounds : LossBounds

structure WeightedValue where
  value : ℕ
  weight : ℕ

def selectRank : List WeightedValue → ℕ → ℕ
  | [], _ => 0
  | v :: rest, rank => if rank < v.weight then v.value else selectRank rest (rank - v.weight)

def rank (values : List WeightedValue) (index : ℕ) : ℕ :=
  selectRank (values.mergeSort (fun a b => a.value ≤ b.value)) index

def weightSum (values : List WeightedValue) : ℕ := (values.map WeightedValue.weight).sum

def countLE (values : List WeightedValue) (cut : ℕ) : ℕ :=
  (values.map fun v => if v.value ≤ cut then v.weight else 0).sum

theorem selectRank_le_iff (values : List WeightedValue) (index cut : ℕ)
    (hs : values.Pairwise fun a b => a.value ≤ b.value) (hi : index < weightSum values) :
    selectRank values index ≤ cut ↔ index < countLE values cut := by
  induction values generalizing index with
  | nil => simp [weightSum] at hi
  | cons v rest ih =>
    obtain ⟨hhead, htail⟩ := List.pairwise_cons.mp hs
    by_cases hc : v.value ≤ cut
    · simp only [countLE, List.map_cons, List.sum_cons, ite_eq_left hc, selectRank]
      change (if index < v.weight then v.value else selectRank rest (index - v.weight)) ≤ cut ↔
        index < v.weight + countLE rest cut
      split
      · simp [hc]; omega
      · rename_i hskip
        have hr : index - v.weight < weightSum rest := by
          simp [weightSum] at hi ⊢
          omega
        rw [ih _ htail hr]
        omega
    · have hz : countLE rest cut = 0 := by
        unfold countLE
        rw [List.map_congr_left (g := fun _ => 0) (by
          intro a ha
          simp [show ¬a.value ≤ cut from fun h => hc ((hhead a ha).trans h)])]
        simp
      simp only [countLE, List.map_cons, List.sum_cons, ite_eq_right hc, zero_add, selectRank]
      change (if index < v.weight then v.value else selectRank rest (index - v.weight)) ≤ cut ↔
        index < countLE rest cut
      split
      · simp [hc, hz]
      · rename_i hskip
        have hr : index - v.weight < weightSum rest := by
          simp [weightSum] at hi ⊢
          omega
        simp [ih _ htail hr, hz]

theorem rank_le_iff (values : List WeightedValue) {index : ℕ} (cut : ℕ) (hi : index < weightSum values) :
    rank values index ≤ cut ↔ index < countLE values cut := by
  let leV := fun a b : WeightedValue => decide (a.value ≤ b.value)
  have hp := List.mergeSort_perm values leV
  have hw : weightSum (values.mergeSort leV) = weightSum values := (hp.map _).sum_eq
  have hc : countLE (values.mergeSort leV) cut = countLE values cut := (hp.map _).sum_eq
  have hs : (values.mergeSort leV).Pairwise (fun a b => a.value ≤ b.value) := by
    simpa [leV] using List.pairwise_mergeSort (le := leV)
      (fun a b c hab hbc => by simpa [leV] using le_trans (of_decide_eq_true hab) (of_decide_eq_true hbc))
      (fun a b => by simp [leV, le_total]) values
  change selectRank (values.mergeSort leV) index ≤ cut ↔ _
  rw [selectRank_le_iff _ _ _ hs (by rwa [hw]), hc]

def lowerValues (bounds : List WeightedLoss) : List WeightedValue :=
  bounds.map fun x => ⟨x.bounds.lo, x.weight⟩

def upperValues (bounds : List WeightedLoss) : List WeightedValue :=
  bounds.map fun x => ⟨x.bounds.hi, x.weight⟩

def unitValues (actual : List ℕ) : List WeightedValue := actual.map fun d => ⟨d, 1⟩

def sumValues (values : List WeightedValue) : ℕ := (values.map fun x => x.value * x.weight).sum

@[simp] theorem unitValues_weight (actual : List ℕ) : weightSum (unitValues actual) = actual.length := by
  induction actual <;> simp_all [unitValues, weightSum, Nat.add_comm]

@[simp] theorem unitValues_sum (actual : List ℕ) : sumValues (unitValues actual) = actual.sum := by
  simp [unitValues, sumValues, Function.comp_def]

theorem unitValues_count (actual : List ℕ) (cut : ℕ) :
    countLE (unitValues actual) cut = actual.countP (fun d => decide (d ≤ cut)) := by
  induction actual with
  | nil => rfl
  | cons d rest ih =>
    by_cases h : d ≤ cut <;> simpa [unitValues, countLE, h, Nat.add_comm] using ih

/-- Conceptual pixel losses per tile. The executable never constructs these lists. -/
def Covered (bounds : List WeightedLoss) (actual : List (List ℕ)) : Prop :=
  List.Forall₂ (fun tile losses => losses.length = tile.weight ∧
    ∀ d ∈ losses, tile.bounds.lo ≤ d ∧ d ≤ tile.bounds.hi) bounds actual

private theorem sum_bounds (lo hi : ℕ) (losses : List ℕ)
    (h : ∀ d ∈ losses, lo ≤ d ∧ d ≤ hi) :
    lo * losses.length ≤ losses.sum ∧ losses.sum ≤ hi * losses.length := by
  induction losses with
  | nil => simp
  | cons d rest ih =>
    obtain ⟨hl, hu⟩ := ih fun v hv => h v (List.mem_cons_of_mem _ hv)
    obtain ⟨hdl, hdu⟩ := h d (List.mem_cons_self ..)
    simp only [List.length_cons, Nat.mul_succ, List.sum_cons]
    omega

theorem covered_totals {bounds : List WeightedLoss} {actual : List (List ℕ)} (h : Covered bounds actual) :
    weightSum (lowerValues bounds) = actual.flatten.length ∧
    weightSum (upperValues bounds) = actual.flatten.length ∧
    sumValues (lowerValues bounds) ≤ actual.flatten.sum ∧ actual.flatten.sum ≤ sumValues (upperValues bounds) := by
  induction h with
  | nil => simp [weightSum, lowerValues, upperValues, sumValues]
  | @cons tile losses _ _ ht _ ih =>
    obtain ⟨hl, hu⟩ := sum_bounds _ _ _ ht.2
    simp only [weightSum, lowerValues, upperValues, sumValues, List.map_cons, List.sum_cons,
      List.flatten_cons, List.length_append, List.sum_append] at ih ⊢
    rw [ht.1] at hl hu ⊢
    omega

theorem covered_cdf {bounds : List WeightedLoss} {actual : List (List ℕ)} (h : Covered bounds actual)
    (cut : ℕ) : countLE (upperValues bounds) cut ≤ countLE (unitValues actual.flatten) cut ∧
      countLE (unitValues actual.flatten) cut ≤ countLE (lowerValues bounds) cut := by
  induction h with
  | nil => simp [upperValues, lowerValues, unitValues, countLE]
  | @cons tile losses _ _ ht _ ih =>
    have upper : (if tile.bounds.hi ≤ cut then tile.weight else 0) ≤ countLE (unitValues losses) cut := by
      split
      · rename_i hcut
        unfold countLE unitValues
        rw [List.map_map, List.map_congr_left (g := fun _ => 1) (by
          intro d hd
          simp [(ht.2 d hd).2.trans hcut])]
        simp [ht.1]
      · exact Nat.zero_le _
    have lower : countLE (unitValues losses) cut ≤ (if tile.bounds.lo ≤ cut then tile.weight else 0) := by
      split
      · rw [unitValues_count, ← ht.1]
        exact List.countP_le_length
      · rename_i hcut
        unfold countLE unitValues
        rw [List.map_map]
        rw [List.map_congr_left (g := fun _ => 0) (by
          intro d hd
          simp [show ¬d ≤ cut from fun h => hcut ((ht.2 d hd).1.trans h)])]
        simp
    simp only [upperValues, lowerValues, unitValues, countLE, List.map_cons, List.sum_cons,
      List.flatten_cons, List.map_append, List.sum_append] at upper lower ih ⊢
    omega

theorem covered_rank {bounds : List WeightedLoss} {actual : List (List ℕ)} (h : Covered bounds actual)
    {index : ℕ} (hi : index < actual.flatten.length) :
    rank (lowerValues bounds) index ≤ rank (unitValues actual.flatten) index ∧
      rank (unitValues actual.flatten) index ≤ rank (upperValues bounds) index := by
  have sz := covered_totals h
  have hiLo : index < weightSum (lowerValues bounds) := by rwa [sz.1]
  have hiHi : index < weightSum (upperValues bounds) := by rwa [sz.2.1]
  have hiV : index < weightSum (unitValues actual.flatten) := by simpa using hi
  constructor
  · rw [rank_le_iff _ _ hiLo]
    exact lt_of_lt_of_le ((rank_le_iff _ _ hiV).mp le_rfl) (covered_cdf h _).2
  · rw [rank_le_iff _ _ hiV]
    exact lt_of_lt_of_le ((rank_le_iff _ _ hiHi).mp le_rfl) (covered_cdf h _).1

structure Summary where
  pixels : ℕ
  meanLo : ℚ
  meanHi : ℚ
  medianLo : ℚ
  medianHi : ℚ
  unresolved : ℕ
  deriving DecidableEq, Repr

def mean (values : List WeightedValue) : ℚ := (sumValues values : ℚ) / weightSum values

def median (values : List WeightedValue) : ℚ :=
  let size := weightSum values
  ((rank values ((size - 1) / 2) : ℚ) + rank values (size / 2)) / 2

def summarize (bounds : List WeightedLoss) : Summary :=
  let lo := lowerValues bounds
  let hi := upperValues bounds
  ⟨weightSum lo, mean lo, mean hi, median lo, median hi,
   (bounds.map fun b => if b.bounds.lo < b.bounds.hi then b.weight else 0).sum⟩

theorem summarize_sound {bounds : List WeightedLoss} {actual : List (List ℕ)}
    (h : Covered bounds actual) (hn : 0 < actual.flatten.length) :
    let s := summarize bounds
    s.pixels = actual.flatten.length ∧
    s.meanLo ≤ mean (unitValues actual.flatten) ∧ mean (unitValues actual.flatten) ≤ s.meanHi ∧
    s.medianLo ≤ median (unitValues actual.flatten) ∧ median (unitValues actual.flatten) ≤ s.medianHi := by
  obtain ⟨hl, hu, hsumL, hsumH⟩ := covered_totals h
  have hs := unitValues_weight actual.flatten
  have ha := unitValues_sum actual.flatten
  have hr := covered_rank h (index := (actual.flatten.length - 1) / 2) (by omega)
  have ht := covered_rank h (index := actual.flatten.length / 2) (by omega)
  dsimp [summarize]
  refine ⟨hl, ?_, ?_, ?_, ?_⟩
  · unfold mean
    rw [hl, hs, ha]
    exact div_le_div_of_nonneg_right (by exact_mod_cast hsumL) (by positivity)
  · unfold mean
    rw [hu, hs, ha]
    exact div_le_div_of_nonneg_right (by exact_mod_cast hsumH) (by positivity)
  · unfold median
    rw [hl, hs]
    apply div_le_div_of_nonneg_right _ (by norm_num)
    exact add_le_add (by exact_mod_cast hr.1) (by exact_mod_cast ht.1)
  · unfold median
    rw [hu, hs]
    apply div_le_div_of_nonneg_right _ (by norm_num)
    exact add_le_add (by exact_mod_cast hr.2) (by exact_mod_cast ht.2)

/-- Mathematical pixel enumeration for stating the screen theorem. Only the
    rectangles and their weights are needed to compute the bounds. -/
def Tile.pixels (tile : Tile) : List (ℕ × ℕ) :=
  (List.range' tile.y tile.height).flatMap fun y =>
    (List.range' tile.x tile.width).map fun x => (x, y)

@[simp] theorem Tile.pixels_length (tile : Tile) : tile.pixels.length = tile.weight := by
  simp [Tile.pixels, Tile.weight, List.length_flatMap, Nat.mul_comm]

theorem Tile.mem_pixels {tile : Tile} {xy : ℕ × ℕ} :
    xy ∈ tile.pixels ↔ tile.Contains xy.1 xy.2 := by
  simp only [Tile.pixels, List.mem_flatMap, List.mem_map, List.mem_range'_1, Tile.Contains]
  constructor
  · rintro ⟨y, hy, x, hx, rfl⟩
    exact ⟨hx.1, hx.2, hy.1, hy.2⟩
  · rintro ⟨hx, hX, hy, hY⟩
    exact ⟨xy.2, ⟨hy, hY⟩, xy.1, ⟨hx, hX⟩, Prod.eta _⟩

theorem Tile.pixels_nodup (tile : Tile) : tile.pixels.Nodup := by
  rw [Tile.pixels, List.nodup_flatMap]
  refine ⟨?_, ?_⟩
  · intro y _
    exact List.Nodup.map (fun _ _ h => congrArg Prod.fst h) (List.nodup_range' 1)
  · refine List.Pairwise.imp (fun {y v} hy => ?_) (List.nodup_range' 1)
    intro xy hxy hxv
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hxy
    obtain ⟨_, _, he⟩ := List.mem_map.mp hxv
    exact hy (congrArg Prod.snd he.symm)

theorem partitionWith_pixels_perm (priority : Tile → Tile → Ordering) (root : Tile) (budget : ℕ) :
    ((partitionWith priority root budget).flatMap Tile.pixels).Perm root.pixels := by
  have hcount (t : Tile) (xy : ℕ × ℕ) : t.pixels.count xy = if t.Contains xy.1 xy.2 then 1 else 0 := by
    by_cases h : t.Contains xy.1 xy.2
    · simpa only [ite_eq_left h] using List.count_eq_one_of_mem t.pixels_nodup (Tile.mem_pixels.mpr h)
    · simpa only [ite_eq_right h] using List.count_eq_zero_of_not_mem (mt Tile.mem_pixels.mp h)
  apply List.perm_iff_count.mpr
  intro xy
  rw [List.count_flatMap, hcount]
  change ((partitionWith priority root budget).map (fun t => t.pixels.count xy)).sum = _
  simp_rw [hcount]
  have heq (ts : List Tile) :
      (ts.map fun t => if t.Contains xy.1 xy.2 then 1 else 0).sum =
        ts.countP (fun t => decide (t.Contains xy.1 xy.2)) := by
    induction ts with
    | nil => rfl
    | cons t ts ih => by_cases h : t.Contains xy.1 xy.2 <;> simp [h, ih, Nat.add_comm]
  rw [heq]
  exact (partitionWith_sound priority root budget).2 xy.1 xy.2

noncomputable def pixelLoss (f : Format) (cap : ℕ) (c : Parameter) : ℕ :=
  loss cap ((outcome (fun n => some (orbit c.value n)) cap).getD cap)
    (outcome (rounded f c) cap)

theorem countRanges_loss_sound (f : Format) (cap : ℕ) {c : Parameter} {a b : CountRange}
    (he : a.Covers cap (outcome (fun n => some (orbit c.value n)) cap))
    (hr : b.Covers cap (outcome (rounded f c) cap)) :
    let interval := lossBounds cap a b
    interval.lo ≤ pixelLoss f cap c ∧ pixelLoss f cap c ≤ interval.hi := by
  obtain ⟨count, hcount⟩ := Option.isSome_iff_exists.mp
    (no_overflow (fun j => some (orbit c.value j)) cap
      ⟨0, rfl, by norm_num [radius]⟩ (by simp))
  rw [hcount] at he
  simp only [pixelLoss, hcount, Option.getD_some]
  exact lossBounds_sound (count_le_cap hcount) he hr (fun _ => count_le_cap)

theorem region_loss_sound (f : Format) (cap : ℕ) {b : Region} {c : Parameter} (hc : b.Contains c) :
    let interval := lossBounds cap (exactBounds b cap) (roundedBounds f b cap)
    interval.lo ≤ pixelLoss f cap c ∧ pixelLoss f cap c ≤ interval.hi :=
  countRanges_loss_sound f cap (exactBounds_sound b hc cap) (roundedBounds_sound f b hc cap)

/-- Screen-level theorem for sound tile estimators, including adaptive
    partitions. The mathematical losses include one copy of every pixel. -/
theorem screen_summary_with (f : Format) (cap budget : ℕ) (screen : Screen)
    (priority : Tile → Tile → Ordering) (estimateLoss : Tile → LossBounds)
    (hbound : ∀ tile ∈ partitionWith priority ⟨0, 0, screen.width, screen.height⟩ budget,
      ∀ x y, tile.Contains x y →
        (estimateLoss tile).lo ≤ pixelLoss f cap (screen.pixel x y) ∧
        pixelLoss f cap (screen.pixel x y) ≤ (estimateLoss tile).hi)
    (hw : 0 < screen.width) (hh : 0 < screen.height) :
    let root : Tile := ⟨0, 0, screen.width, screen.height⟩
    let tiles := partitionWith priority root budget
    let bounds : List WeightedLoss := tiles.map fun tile =>
      ⟨tile.weight, estimateLoss tile⟩
    let actual := tiles.map fun tile => tile.pixels.map fun xy =>
      pixelLoss f cap (screen.pixel xy.1 xy.2)
    let s := summarize bounds
    (tiles.flatMap Tile.pixels).Perm root.pixels ∧
    s.pixels = screen.width * screen.height ∧
    s.meanLo ≤ mean (unitValues actual.flatten) ∧ mean (unitValues actual.flatten) ≤ s.meanHi ∧
    s.medianLo ≤ median (unitValues actual.flatten) ∧ median (unitValues actual.flatten) ≤ s.medianHi := by
  dsimp only
  let root : Tile := ⟨0, 0, screen.width, screen.height⟩
  let tiles := partitionWith priority root budget
  let estimate (tile : Tile) : WeightedLoss := ⟨tile.weight, estimateLoss tile⟩
  let render (xy : ℕ × ℕ) := pixelLoss f cap (screen.pixel xy.1 xy.2)
  let actual := tiles.map fun tile => tile.pixels.map render
  have hperm : (tiles.flatMap Tile.pixels).Perm root.pixels := partitionWith_pixels_perm priority root budget
  have hc (ts : List Tile) (hts : ∀ t ∈ ts, t ∈ tiles) :
      Covered (ts.map estimate) (ts.map fun tile => tile.pixels.map render) := by
    induction ts with
    | nil => exact List.Forall₂.nil
    | cons tile ts ih =>
      refine List.Forall₂.cons ⟨by simp [estimate], ?_⟩ (ih fun t ht => hts t (List.mem_cons_of_mem _ ht))
      intro d hd
      obtain ⟨xy, hxy, rfl⟩ := List.mem_map.mp hd
      exact hbound tile (hts tile (by simp)) xy.1 xy.2 (Tile.mem_pixels.mp hxy)
  have hsize : actual.flatten.length = screen.width * screen.height := by
    have heq : actual.flatten = (tiles.flatMap Tile.pixels).map render := by
      simp [actual, List.flatMap, List.map_map, Function.comp_def]
    rw [heq, List.length_map, hperm.length_eq, Tile.pixels_length]
    rfl
  have hs := summarize_sound (hc tiles fun _ h => h)
    (show 0 < actual.flatten.length by rw [hsize]; exact Nat.mul_pos hw hh)
  dsimp only at hs
  rw [hsize] at hs
  exact ⟨hperm, hs⟩

theorem screen_summary_sound (f : Format) (cap budget : ℕ) (screen : Screen)
    (hz : 0 < screen.zoom) (hw : 0 < screen.width) (hh : 0 < screen.height) :
    let root : Tile := ⟨0, 0, screen.width, screen.height⟩
    let tiles := partition root budget
    let bounds : List WeightedLoss := tiles.map fun tile =>
      let b := tile.region screen
      ⟨tile.weight, lossBounds cap (exactBounds b cap) (roundedBounds f b cap)⟩
    let actual := tiles.map fun tile => tile.pixels.map fun xy =>
      pixelLoss f cap (screen.pixel xy.1 xy.2)
    let s := summarize bounds
    (tiles.flatMap Tile.pixels).Perm root.pixels ∧
    s.pixels = screen.width * screen.height ∧
    s.meanLo ≤ mean (unitValues actual.flatten) ∧ mean (unitValues actual.flatten) ≤ s.meanHi ∧
    s.medianLo ≤ median (unitValues actual.flatten) ∧ median (unitValues actual.flatten) ≤ s.medianHi := by
  refine screen_summary_with f cap budget screen (fun _ _ => .eq) _ ?_ hw hh
  intro tile _ x y h
  have hpitch : 0 ≤ screen.pitch := by
    unfold Screen.pitch Screen.spanY
    exact div_nonneg (div_nonneg (by norm_num) hz.le) (by positivity)
  exact region_loss_sound f cap (tile.region_contains screen h hpitch)

end FractalSharkProofs.DirectPrecision
