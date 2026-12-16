module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.AlignedHigh

/-! Joint acceptance and exact repair at the two real publication widths.
Internal consumers take only the leading active words. A caller which
exports raw digits must retain the pre-step operands and materialize the
full result, including at an unexpected termination or checkpoint. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.OutputGuard
open AlignedHigh
open NativeWord (Word pack stable)

def emit (bits : ℕ) (x y : Line) (p : View.Point) : Pair :=
  ⟨pack bits x.e (join x p.x), pack bits y.e (join y p.y)⟩

def trial (bits : ℕ) (x y : Line) (p : ReducedProduct.Window) : Option Pair := do
  let re ← stable bits x.e (affine x p.re)
  let im ← stable bits y.e (affine y p.im)
  return ⟨re,im⟩

theorem agrees {bits : ℕ} {x y : Line} {b : ReducedProduct.Window} {p : View.Point}
    {out : Pair} (bound : inside b p) (ok : trial bits x y b = some out) :
    out = emit bits x y p := by
  simp only [trial,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,
    Option.some.injEq] at ok
  obtain ⟨_,re,_,im,rfl⟩ := ok
  rw [NativeWord.unique (lift x bound.1) re,NativeWord.unique (lift y bound.2) im]
  rfl

def empty : Pair := ⟨NativeWord.zero,NativeWord.zero⟩

-- In rendering the HDR derivative is an observer of the leading words.
-- Only Newton issues the additional pair of HP components.
abbrev Values := Pair × Pair

def full (nr : Bool) (bits : ℕ) (t : Task) : Values :=
  (emit bits t.re t.im (square t.z),
   if nr then emit bits t.slopeRe t.slopeIm (slope t.z t.d) else empty)

def attempt (nr : Bool) (bits : ℕ) (c : Cut) (t : Task) : Option Values := do
  let z ← trial bits t.re t.im (squareBox c t.z)
  if nr then
    let d ← trial bits t.slopeRe t.slopeIm (slopeBox c t.z t.d)
    return (z,d)
  else return (z,empty)

theorem joint {nr : Bool} {bits : ℕ} {c : Cut} {t : Task} {v : Values}
    (ok : attempt nr bits c t = some v) : v = full nr bits t := by
  cases nr <;> simp only [attempt, Bool.false_eq_true,ite_false,ite_true,Option.bind_eq_bind,
    Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at ok
  · obtain ⟨_,hz,rfl⟩ := ok
    rw [agrees (z_bounds ..) hz]
    rfl
  · obtain ⟨_,hz,_,hd,rfl⟩ := ok
    rw [agrees (z_bounds ..) hz,agrees (d_bounds ..) hd]
    rfl

-- An inconclusive endpoint sends the entire grid through the incumbent
-- transition on the unchanged input. No tentative component is committed.
def repaired (nr : Bool) (bits : ℕ) (c : Cut) (t : Task) :=
  match attempt nr bits c t with
  | some v => v
  | none => full nr bits t

theorem repair (nr : Bool) (bits : ℕ) (c : Cut) (t : Task) :
    repaired nr bits c t = full nr bits t := by
  unfold repaired
  split
  · exact joint ‹_›
  · rfl

def keep (extra : ℕ) (v : Values) : Values := (readTop extra v.1,readTop extra v.2)

theorem projection (nr : Bool) (bits extra : ℕ) (w : 0 < bits) (t : Task) :
    keep extra (full nr (bits+extra) t) = full nr bits t := by
  cases nr <;> simp [keep,readTop,full,emit,NativeWord.project _ _ w,empty]
  rfl

-- A true flag denotes a full publication at this transition. A false
-- flag denotes an internal observation (including the HDR view).
structure Step where
  cut : Cut
  publish : Bool

def fast (nr : Bool) (bits extra : ℕ) (s : Step) (t : Task) : Values :=
  if s.publish then repaired nr (bits+extra) s.cut t else repaired nr bits s.cut t

def observable (extra : ℕ) (s : Step) (v : Values) :=
  if s.publish then v else keep extra v

def active (extra : ℕ) (s : Step) (v : Values) :=
  if s.publish then keep extra v else v

theorem equivalent (nr : Bool) (bits extra : ℕ) (w : 0 < bits) (s : Step) (t : Task) :
    fast nr bits extra s t = observable extra s (full nr (bits+extra) t) ∧
    active extra s (fast nr bits extra s t) = keep extra (full nr (bits+extra) t) := by
  by_cases h : s.publish = true <;> simp [fast,observable,active,h,repair,projection nr bits extra w]

-- Inputs to prepare are already active. Use the same constant and unit
-- argument on both paths, and the OLD z for the derivative.
def run (nr : Bool) (bits extra : ℕ) (c : Pair) (one : Word) (short : Bool) :
    List Step → Values → List Values
  | [], _ => []
  | s::ss, v =>
    let t := prepare v.1 v.2 c one
    let out := if short then fast nr bits extra s t
      else observable extra s (full nr (bits+extra) t)
    out :: run nr bits extra c one short ss (active extra s out)

theorem trace (nr : Bool) (bits extra : ℕ) (w : 0 < bits) (c : Pair) (one : Word)
    (ss : List Step) (v : Values) :
    run nr bits extra c one true ss v = run nr bits extra c one false ss v := by
  induction ss generalizing v with
  | nil => rfl
  | cons s ss ih =>
    have h := (equivalent nr bits extra w s (prepare v.1 v.2 c one)).1
    simp only [run,ite_true,Bool.false_eq_true,ite_false,h,ih]

-- If a stop is discovered after a short step, replay the saved input
-- once at storage width. The leading words cannot change on replay.
theorem backfill (nr : Bool) (bits extra : ℕ) (w : 0 < bits) (c : Cut) (t : Task) :
    keep extra (full nr (bits+extra) t) = repaired nr bits c t := by
  rw [repair,projection nr bits extra w]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.OutputGuard
