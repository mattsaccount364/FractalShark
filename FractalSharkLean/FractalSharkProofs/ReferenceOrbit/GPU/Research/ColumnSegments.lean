module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnScan
import Mathlib.Tactic.Ring

/-! A cooperative alternative to Finish. Compute raw high words before
segmenting. Then each segment requires just one previous raw high and
a ternary prefix. There is no assumption about a zero incoming borrow. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnSegments
open ColumnScan
open FusedCarry (base value)
open WideCarry (low high)

-- Each adjusted word includes its predecessor's *unpropagated* high.
-- At a block boundary the first thread must obtain this halo word.
def adjusted : List (ℤ × ℤ) → ℤ → List ℤ
  | [],_ => []
  | (x,y)::ps,h => (low x y 0+h)::adjusted ps (high x y 0)

def halo : List (ℤ × ℤ) → ℤ → ℤ
  | [],h => h
  | (x,y)::ps,_ => halo ps (high x y 0)

theorem independent (xs ys : List (ℤ × ℤ)) (h : ℤ) :
    adjusted (xs++ys) h = adjusted xs h ++ adjusted ys (halo xs h) := by
  induction xs generalizing h with
  | nil => rfl
  | cons p ps ih => simp [adjusted,halo,ih]

def bounded (xs : List ℤ) := ∀ x ∈ xs, room x

theorem rooms {m : ℕ} (size : m ≤ 2^20) (xs : List (ℤ × ℤ))
    (ok : ∀ p ∈ xs, WideCarry.safe m p.1 ∧ WideCarry.safe m p.2)
    (h : ℤ) (prev : |h| < 2^55) : bounded (adjusted xs h) := by
  induction xs generalizing h with
  | nil => simp [bounded,adjusted]
  | cons p ps ih =>
    obtain ⟨x,y⟩ := p
    obtain ⟨⟨hx,hy⟩,rest⟩ := List.forall_mem_cons.mp ok
    have init : WideCarry.valid m 0 := by
      simpa [WideCarry.valid] using (WideCarry.capacity size).1
    have small := (WideCarry.closed size hy (WideCarry.closed size hx init).2).2
    have next : |high x y 0| < 2^55 := lt_of_le_of_lt small (WideCarry.capacity size).2.2.2.2
    have r := WideCarry.split x y 0
    rw [adjusted,bounded,List.forall_mem_cons]
    exact ⟨(adjustment r.1 r.2.1 prev).1,ih rest _ next⟩

def digits : List ℤ → ℤ → List ℤ
  | [],_ => []
  | x::xs,b => (x+b)%radix :: digits xs (read (transferCode x) b)

def run (xs : List ℤ) := execute (xs.map transferCode)
def code (xs : List ℤ) := prefixCode (xs.map transferCode)

theorem summary {xs : List ℤ} (ok : bounded xs) :
    validCode (code xs) ∧ ∀ b, Trit b → read (code xs) b = run xs b := by
  apply prefix_correct
  intro v hm
  obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hm
  exact (encoded (ok x hx)).2.2.1

theorem cut (xs ys : List ℤ) (b : ℤ) :
    digits (xs++ys) b = digits xs b ++ digits ys (run xs b) ∧
    run (xs++ys) b = run ys (run xs b) := by
  induction xs generalizing b with
  | nil => exact ⟨rfl,rfl⟩
  | cons x xs ih =>
    obtain ⟨parts,last⟩ := ih (read (transferCode x) b)
    exact ⟨congrArg ((x+b)%radix :: ·) parts,last⟩

-- Returning the final trit as well as the emitted words accounts for
-- sign extension when the last segment is incomplete or empty.
def resolve : List (List ℤ) → ℤ → List ℤ × ℤ
  | [],b => ([],b)
  | xs::gs,b =>
    let tail := resolve gs (read (code xs) b)
    (digits xs b ++ tail.1, tail.2)

theorem partition (gs : List (List ℤ)) (ok : bounded gs.flatten) (b : ℤ) (hb : Trit b) :
    resolve gs b = (digits gs.flatten b, run gs.flatten b) := by
  induction gs generalizing b with
  | nil => rfl
  | cons xs gs ih =>
    rw [List.flatten_cons,bounded] at ok
    have valid : bounded xs := fun x hm => ok _ (List.mem_append_left _ hm)
    have rest : bounded gs.flatten := fun x hm => ok _ (List.mem_append_right _ hm)
    have h := summary valid
    rw [resolve,ih rest _ (h.1 b hb),h.2 b hb,List.flatten_cons,
      (cut xs gs.flatten b).1,(cut xs gs.flatten b).2]

-- Any block obtains its incoming state from the single composed
-- prefix of the preceding segments. Different parenthesizations agree.
theorem parallel (gs : List (List ℤ)) (ok : bounded gs.flatten) (b : ℤ) (hb : Trit b) :
    read (prefixCode (gs.map code)) b = run gs.flatten b := by
  have v : ∀ q ∈ gs.map code, validCode q := by
    intro q h
    obtain ⟨xs,hx,rfl⟩ := List.mem_map.mp h
    exact (summary (xs := xs) (fun x hm => ok x (List.mem_flatten.mpr ⟨xs,hx,hm⟩))).1
  rw [(prefix_correct _ v).2 b hb]
  clear v
  induction gs generalizing b with
  | nil => rfl
  | cons xs gs ih =>
    rw [List.flatten_cons,bounded] at ok
    have h := summary (xs := xs) (fun x hm => ok x (List.mem_append_left _ hm))
    have rest : bounded gs.flatten := fun x hm => ok _ (List.mem_append_right _ hm)
    rw [List.map_cons,execute,ih rest _ (h.1 b hb),h.2 b hb,List.flatten_cons,(cut _ _ _).2]

def join : List ℤ → ℤ → ℤ
  | [],c => c
  | x::xs,c => x+radix*join xs c

theorem serial (ps : List (ℤ × ℤ)) (h b : ℤ) :
    join (digits (adjusted ps h) b) (halo ps h + run (adjusted ps h) b) = fused ps h b := by
  induction ps generalizing h b with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨x,y⟩ := p
    rw [fused,adjusted,digits,join,halo]
    exact congrArg (fun z => (low x y 0+h+b)%radix + radix*z)
      (ih (high x y 0) (read (transferCode (low x y 0+h)) b))

theorem publish {m : ℕ} (size : m ≤ 2^20) {xs : List ℤ}
    (ok : TileStream.bounded xs (WideCarry.limit m))
    (blocks : List (List ℤ)) (cover : blocks.flatten = adjusted (ColumnFinish.pair xs) 0) :
    let out := resolve blocks 0
    join out.1 (halo (ColumnFinish.pair xs) 0+out.2) = ColumnFinish.total m xs := by
  have w : bounded blocks.flatten := by
    rw [cover]
    exact rooms size _ (ColumnFinish.all_safe ok) 0 (by decide)
  dsimp only
  rw [partition blocks w 0 (by decide),cover]
  exact (serial _ 0 0).trans (published size ok)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnSegments
