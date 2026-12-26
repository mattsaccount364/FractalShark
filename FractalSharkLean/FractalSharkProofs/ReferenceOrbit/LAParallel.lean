module
public import Mathlib.Data.List.Basic
import Mathlib.Data.List.Perm.Basic

/-! Shared LA v2/v3 construction. Child lists denote slices of the immutable
previous stage. The payload can include every bit of both coefficients,
thresholds and the reference. No algebraic law is imposed on composition. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAParallel

variable {M R A : Type}

structure Child (M R : Type) where
  magnitude : M
  minimum : M
  steps : Nat
  payload : R
  deriving DecidableEq

structure Ops (M R : Type) where
  lower : M → M → M
  detects : M → M → Bool
  compose : R → Child M R → R

-- The deadline test compares the accumulated orbit length with the
-- period. The first child index is relative to the preceding stage.
structure Meta (M : Type) where
  minimum : M
  first : Nat
  steps : Nat
  deriving DecidableEq

structure Row (M R : Type) where
  info : Meta M
  payload : R
  deriving DecidableEq

def seed (i : Nat) (x : Child M R) : Row M R := ⟨⟨x.minimum, i, x.steps⟩, x.payload⟩

def advance (b : Ops M R) (s : Meta M) (x : Child M R) : Meta M :=
  ⟨b.lower (b.lower x.magnitude s.minimum) x.minimum, s.first, s.steps + x.steps⟩

def compose (b : Ops M R) (r : Row M R) (x : Child M R) : Row M R :=
  ⟨advance b r.info x, b.compose r.payload x⟩

-- A failed lookahead consumes the next child unconditionally as part of
-- a two-child seed. A missing successor leaves a singleton final row.
def forceNext (b : Ops M R) (m : M) (xs : List (Child M R)) : Bool :=
  match xs with
  | [] => false
  | y :: _ => !b.detects m y.magnitude

/-- Online CreateNewLAStage after period discovery. A cut discards the
trial payload but retains its combined minimum for lookahead. -/
def online (b : Ops M R) (period : Nat) (i : Nat) (forced : Bool) (r : Row M R) :
    List (Child M R) → List (Row M R)
  | [] => [r]
  | x :: xs =>
    let trial := compose b r x
    let hit := b.detects r.info.minimum (b.lower x.magnitude r.info.minimum)
    if !forced && (hit || decide (period ≤ r.info.steps)) then
      r :: online b period (i+1) (forceNext b trial.info.minimum xs) (seed i x) xs
    else online b period (i+1) false trial xs

structure Span (M R : Type) where
  first : Nat
  head : Child M R
  tail : List (Child M R)

def replay (b : Ops M R) (s : Span M R) : Row M R :=
  s.tail.foldl (compose b) (seed s.first s.head)

/-- ComposePlannedStage stores endpoints. Here head and tail denote the
children between those endpoints. The scan never calls b.compose. -/
def scan (b : Ops M R) (period i : Nat) (forced : Bool) (s : Span M R) (m : Meta M) :
    List (Child M R) → List (Span M R)
  | [] => [s]
  | x :: xs =>
    let candidate := b.lower x.magnitude m.minimum
    let combined := b.lower candidate x.minimum
    if !forced && (b.detects m.minimum candidate || decide (period ≤ m.steps)) then
      s :: scan b period (i+1) (forceNext b combined xs)
        ⟨i, x, []⟩ ⟨x.minimum, i, x.steps⟩ xs
    else
      scan b period (i+1) false {s with tail := s.tail ++ [x]}
        ⟨combined, m.first, m.steps + x.steps⟩ xs

theorem replay_append (b : Ops M R) (s : Span M R) (x : Child M R) :
    replay b {s with tail := s.tail ++ [x]} = compose b (replay b s) x := by
  simp [replay, List.foldl_append]

/-- Every output row including the pending last row agrees, for any
one- or two-child seed (or longer accepted prefix) and any suffix. -/
theorem planned_eq_online (b : Ops M R) (period i : Nat) (forced : Bool)
    (s : Span M R) (xs : List (Child M R)) :
    (scan b period i forced s (replay b s).info xs).map (replay b) =
      online b period i forced (replay b s) xs := by
  induction xs generalizing s i forced with
  | nil => rfl
  | cons x xs ih =>
    simp only [scan, online]
    split
    · rw [List.map_cons]
      exact congrArg (List.cons (replay b s))
        (ih (i+1) _ ⟨i, x, []⟩)
    · have h := ih (i+1) false {s with tail := s.tail ++ [x]}
      rw [replay_append] at h
      exact h

/-- The native plan stores the first child of each span, with the stage
count as the final exclusive bound. Reading those indexed slices covers
the original children once in order, including a forced two-child seed. -/
theorem scan_indexed (b : Ops M R) (period i : Nat) (forced : Bool)
    (s : Span M R) (m : Meta M) (xs : List (Child M R))
    (cursor : i = s.first + (s.head :: s.tail).length) :
    (scan b period i forced s m xs).flatMap
      (fun t => (t.head :: t.tail).zipIdx t.first) =
    ((s.head :: s.tail) ++ xs).zipIdx s.first := by
  induction xs generalizing i forced s m with
  | nil => simp [scan]
  | cons x xs ih =>
    rw [scan]
    split
    · rw [List.flatMap_cons, ih (i+1) _ ⟨i, x, []⟩ _ rfl,
          List.zipIdx_append (xs := s.head :: s.tail) (ys := x :: xs), ← cursor]
      rfl
    · rw [ih (i+1) _ _ _ (by simp [cursor, Nat.add_assoc])]
      simp

/-- Prefix sum offsets for the selected worker ranges, or blocks of
replayed parents. Empty ranges contribute neither writes nor gaps. -/
def writes (base : Nat) : List (List A) → List (A × Nat)
  | [] => []
  | r :: rs => r.zipIdx base ++ writes (base + r.length) rs

theorem writes_eq (base : Nat) (ranges : List (List A)) :
    writes base ranges = ranges.flatten.zipIdx base := by
  induction ranges generalizing base with
  | nil => rfl
  | cons r rs ih => simp [writes, ih, List.zipIdx_append]

/-- Each address receives exactly the value at that index of serial
concatenation, regardless of worker completion order. Applies to paired
(row, minimum) writes. No write touches the prefix or the sentinel. -/
theorem scatter (base : Nat) (ranges : List (List A)) (schedule : List (A × Nat))
    (order : schedule.Perm (writes base ranges)) (value : A) (i : Nat) :
    (value, i) ∈ schedule ↔ base ≤ i ∧ ranges.flatten[i-base]? = some value := by
  rw [order.mem_iff, writes_eq, List.mk_mem_zipIdx_iff_le_and_getElem?_sub]

/-- The continuation may append the sentinel, build all remaining stages
and AT, then run the deterministic pixel loop and publish its buffer. -/
theorem same_result (b : Ops M R) (period i : Nat) (s : Span M R)
    (xs : List (Child M R)) (finish : List (Row M R) → A) :
    finish ((scan b period i false s (replay b s).info xs).map (replay b)) =
      finish (online b period i false (replay b s) xs) := by
  rw [planned_eq_online]

end FractalSharkProofs.ReferenceOrbit.LAParallel
