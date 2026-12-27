module

public import FractalSharkProofs.ReferenceOrbit.LosslessAccess

/-! Physical interning and span lookup. A proposed match can come from KMP,
an earlier logical span, a hash slot, or a page-local candidate. The encoder
can always decline to reuse it. Correctness needs neither a collision-free
hash nor a particular family of repeating orbits. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.Lossless

variable {α : Type} {w : Nat}

/-- The two lists describe the mathematical state of the append-only writer.
The logical list of IDs is represented by spans for an orbit and by indexed
or dense pages for an LA table. Physical IDs always name payloads directly. -/
structure Intern (α : Type) where
  physical : List α
  ids : List Nat

def Intern.lookup (d : Intern α) (i : Nat) := d.ids[i]?.bind (d.physical[·]?)

def Intern.Represents (d : Intern α) (xs : List α) : Prop :=
  d.ids.length = xs.length ∧ ∀ i, d.lookup i = xs[i]?

def Intern.add [DecidableEq α] (d : Intern α) (a : α) (guess : Nat) : Intern α :=
  if d.physical[guess]? = some a then ⟨d.physical,d.ids ++ [guess]⟩
  else ⟨d.physical ++ [a],d.ids ++ [d.physical.length]⟩

theorem Intern.add_exact [DecidableEq α] {d : Intern α} {xs : List α}
    (h : d.Represents xs) (a : α) (guess : Nat) :
    (d.add a guess).Represents (xs ++ [a]) := by
  obtain ⟨len,ok⟩ := h
  unfold Intern.add
  split
  · rename_i hit
    refine ⟨by simp [len],fun i => ?_⟩
    unfold Intern.lookup at *
    by_cases hi : i < xs.length
    · simpa [List.getElem?_append,len,hi] using ok i
    · simp [List.getElem?_append,len,hi]
      cases i - xs.length <;> simp [hit]
  · refine ⟨by simp [len],fun i => ?_⟩
    unfold Intern.lookup at *
    by_cases hi : i < xs.length
    · have hx := ok i
      rw [List.getElem?_eq_getElem hi] at hx
      have hi' : i < d.ids.length := len ▸ hi
      rw [List.getElem?_eq_getElem hi',Option.bind_some] at hx
      have hj := (List.getElem?_eq_some_iff.mp hx).choose
      simp only [List.getElem?_append_left hi',List.getElem?_append_left hi,
        List.getElem?_eq_getElem hi',Option.bind_some,List.getElem?_append_left hj,
        hx,List.getElem?_eq_getElem hi]
    · simp only [List.getElem?_append_right (show d.ids.length ≤ i by omega),
        List.getElem?_append_right (show xs.length ≤ i by omega),len]
      cases i - xs.length <;> simp

/-- A candidate strategy is allowed to inspect the prefix, never the future.
Selecting an out-of-bounds ID unconditionally emits a new physical entry. -/
abbrev Strategy (α : Type) := Intern α → α → Nat

def intern [DecidableEq α] (guess : Strategy α) (xs : List α) : Intern α :=
  xs.foldl (fun d a => d.add a (guess d a)) ⟨[],[]⟩

theorem intern_exact [DecidableEq α] (guess : Strategy α) (xs : List α) :
    (intern guess xs).Represents xs := by
  suffices ∀ ys (d : Intern α), d.Represents ys →
      (xs.foldl (fun e a => e.add a (guess e a)) d).Represents (ys ++ xs) by
    exact this [] ⟨[],[]⟩ ⟨rfl,fun _ => by simp [Intern.lookup]⟩
  induction xs with
  | nil => intro ys d h; simpa
  | cons a xs ih =>
    intro ys d h
    simpa using ih (ys ++ [a]) _ (Intern.add_exact h a (guess d a))

/-- If the failure link retains a border then flushing the other samples
and keeping the overlapping prefix changes no pending input. -/
theorem resolve_pending (pending prefixWords : List α) (keep : Nat)
    (border : pending.drop (pending.length - keep) = prefixWords.take keep) :
    pending.take (pending.length - keep) ++ prefixWords.take keep = pending := by
  rw [← border, List.take_append_drop]

def cuts (f : Nat → Nat) (n : Nat) :=
  (List.range n).filter fun i => decide (i = 0 ∨ f i ≠ f (i-1)+1)

/-- Position::Seek on an ordered finite array. All accesses, even to
intermediate midpoints, stay within the array. -/
def upper (key : Nat → Nat) (target lo hi : Nat) : Nat :=
  if lo < hi then
    let mid := lo + (hi-lo)/2
    if key mid ≤ target then upper key target (mid+1) hi
    else upper key target lo mid
  else lo
termination_by hi-lo
decreasing_by all_goals omega

theorem upper_spec (key : Nat → Nat) (target n lo hi : Nat)
    (sorted : ∀ i j, i < j → j < n → key i < key j)
    (bounds : lo ≤ hi ∧ hi ≤ n)
    (left : ∀ j, j < lo → key j ≤ target)
    (right : ∀ j, hi ≤ j → j < n → target < key j) :
    let out := upper key target lo hi
    lo ≤ out ∧ out ≤ hi ∧ (∀ j, j < out → key j ≤ target) ∧
      (∀ j, out ≤ j → j < n → target < key j) := by
  rw [upper]
  split
  · rename_i lt
    let mid := lo + (hi-lo)/2
    have range : lo ≤ mid ∧ mid < hi := by dsimp [mid]; omega
    dsimp only
    split
    · rename_i smaller
      change key mid ≤ target at smaller
      have l : ∀ j, j < mid+1 → key j ≤ target := by
        intro j hj
        by_cases h : j = mid
        · exact h ▸ smaller
        · exact Nat.le_trans (Nat.le_of_lt (sorted j mid (by omega) (by omega))) smaller
      have step := upper_spec key target n (mid+1) hi sorted (by omega) l right
      exact ⟨Nat.le_trans (by omega : lo ≤ mid+1) step.1,step.2⟩
    · rename_i bigger
      change ¬ key mid ≤ target at bigger
      have r : ∀ j, mid ≤ j → j < n → target < key j := by
        intro j h hj
        by_cases he : j = mid
        · subst j; omega
        · exact Nat.lt_trans (by omega) (sorted mid j (by omega) hj)
      have step := upper_spec key target n lo mid sorted (by omega) left r
      exact ⟨step.1,Nat.le_trans step.2.1 (by omega : mid ≤ hi),step.2.2⟩
  · have eq : lo = hi := by omega
    subst hi
    exact ⟨Nat.le_refl _, Nat.le_refl _,left,right⟩
termination_by hi-lo
decreasing_by all_goals omega

def seek (f : Nat → Nat) (n i : Nat) : Nat :=
  let starts := cuts f n
  let key := fun k => starts.getD k 0
  let p := key (upper key i 1 starts.length - 1)
  f p + (i-p)

theorem seek_exact (f : Nat → Nat) (n i : Nat) (hi : i < n) : seek f n i = f i := by
  let starts := cuts f n
  let key := fun k => starts.getD k 0
  have mem : 0 ∈ starts := by simp [starts,cuts,show 0 < n by omega]
  have pos := List.length_pos_of_mem mem
  have atKey : ∀ j (hj : j < starts.length), key j = starts[j] := by
    intro j hj
    simp [key,List.getD,List.getElem?_eq_getElem hj]
  have sorted : ∀ a b, a < b → b < starts.length → key a < key b := by
    intro a b hab hb
    rw [atKey b hb,atKey a (by omega)]
    exact List.pairwise_iff_getElem.mp (List.pairwise_lt_range.filter _) _ _ _ _ hab
  have zero : key 0 = 0 := by
    obtain ⟨j,hj,eq⟩ := List.mem_iff_getElem.mp mem
    have val : key j = 0 := (atKey j hj).trans eq
    by_cases h : j = 0
    · exact h ▸ val
    · have := sorted 0 j (by omega) hj
      omega
  let out := upper key i 1 starts.length
  obtain ⟨lo,hi',l,r⟩ := upper_spec key i starts.length 1 starts.length sorted
    (by omega) (by intro j hj; rw [show j = 0 by omega,zero]; omega) (by intros; omega)
  let p := key (out - 1)
  have hp : p ≤ i := l _ (by change out-1 < out; change 1 ≤ out at lo; omega)
  have linear : ∀ k, p < k → k ≤ i → f k = f (k-1)+1 := by
    intro k hpk hki
    apply Classical.byContradiction
    intro bad
    have hk : k ∈ starts := List.mem_filter.mpr
      ⟨List.mem_range.mpr (by omega),decide_eq_true (Or.inr bad)⟩
    obtain ⟨j,hj,eq⟩ := List.mem_iff_getElem.mp hk
    have val : key j = k := (atKey j hj).trans eq
    have bound : j < out := by
      apply Nat.lt_of_not_ge
      intro h
      have := r j h hj
      omega
    by_cases h : j = out - 1
    · have : p = k := by rw [← val,h]
      omega
    · have : key j < p := sorted _ _ (by omega) (by change out - 1 < starts.length; change out ≤ _ at hi'; omega)
      omega
  change f p + (i-p) = f i
  suffices ∀ j, p ≤ j → j ≤ i → f p + (j-p) = f j from this i hp (Nat.le_refl _)
  intro j
  induction j with
  | zero => intro hj _; simp [Nat.eq_zero_of_le_zero hj]
  | succ j ih =>
    intro hj hj'
    by_cases h : p = j+1
    · simp [h]
    have := ih (by omega) (by omega)
    rw [linear (j+1) (by omega) hj', Nat.add_sub_cancel]
    omega

/-- An omitted span directory is the identity case. In all other cases a
single predecessor search resolves the physical address, even for a source
that itself lies in an earlier shared span. -/
def address (ids : List Nat) (i : Nat) : Option Nat :=
  if i < ids.length then
    some (seek (fun j => ids.getD j 0) ids.length i)
  else none

theorem address_exact (ids : List Nat) (i : Nat) :
    address ids i = ids[i]? := by
  unfold address
  split
  · rename_i h
    simp [seek_exact _ _ _ h,List.getD,List.getElem?_eq_getElem h]
  · rename_i h
    simp [List.getElem?_eq_none (Nat.le_of_not_gt h)]

theorem advance_exact (f : Nat → Nat) (n i : Nat) (hi : i+1 < n) :
    (if i+1 ∈ cuts f n then f (i+1) else seek f n i + 1) = seek f n (i+1) := by
  rw [seek_exact _ _ _ (by omega),seek_exact _ _ _ hi]
  by_cases b : f (i+1) = f i + 1
  · simp [b]
  · simp [cuts,hi,b]

inductive Upload where
  | packed | direct
  deriving DecidableEq, Repr, Inhabited

/-- A direct upload stages one converted sample per physical index. The
staging buffer reads the packed host representation, including corrections.
No full second logical orbit is needed. -/
def stagePhysical (c : Codec w) (xs : List (Sample w)) :=
  let blocks := c.store xs
  List.ofFn fun j : Fin xs.length => (c.read blocks j.val).getD default

theorem stagePhysical_exact (c : Codec w) (xs : List (Sample w)) :
    stagePhysical c xs = xs := by
  simp only [stagePhysical,physical_exact,List.getElem?_eq_getElem (Fin.isLt _),
    Option.getD_some,List.ofFn_getElem]

/-- Conversion to paired words happens after exact recovery in a packed
reader, or once per physical entry when filling a direct dictionary. -/
def readOrbit (c : Codec w) (upload : Upload) (convert : Sample w → α)
    (d : Intern (Sample w)) (i : Nat) : Option α := do
  let p ← address d.ids i
  match upload with
  | .packed => (c.read (c.store d.physical) p).map convert
  | .direct => ((stagePhysical c d.physical).map convert)[p]?

theorem readOrbit_exact (c : Codec w) (upload : Upload) (convert : Sample w → α)
    (strategy : Strategy (Sample w)) (xs : List (Sample w)) (i : Nat) :
    readOrbit c upload convert (intern strategy xs) i = (xs.map convert)[i]? := by
  have same := (intern_exact strategy xs).2 i
  unfold Intern.lookup at same
  simp only [readOrbit,address_exact,List.getElem?_map,← same]
  cases (intern strategy xs).ids[i]? with
  | none => rfl
  | some p =>
    cases upload <;> simp [stagePhysical_exact,physical_exact]

end FractalSharkProofs.ReferenceOrbit.Lossless
