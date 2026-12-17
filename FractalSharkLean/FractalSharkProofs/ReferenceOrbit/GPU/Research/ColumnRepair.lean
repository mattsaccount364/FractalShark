module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnOptions
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity

/-! Guarded common-origin products with operand-specific debits. Inputs
are the aligned active digits, including any zero padding introduced by
alignment. An observed trailing-zero count may be an underestimate.
The integer convolution is unchanged even when the debit is smaller. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRepair
open HeadTiles (block head)
open NativeWord (pack Word)

theorem empty (b k : ℕ) (x : ℤ) : head b k x 0 = 0 := by
  induction k generalizing x with
  | zero => simp [head]
  | succ k ih => simp [head,ih]

-- The first u tile rows of x and first v tile columns of y cannot
-- contribute. At most k-u-v nonempty rows remain in the cut triangle.
-- The estimate uses no sample of the low result and no floating log.
theorem omitted (b k u v : ℕ) (x y : ℤ)
    (hx : 2^(b*u) ∣ x) (hy : 2^(b*v) ∣ y) :
    0 ≤ x*y-head b k x y ∧ x*y-head b k x y ≤ ((k-u-v:ℕ):ℤ)*block b k := by
  refine ⟨(HeadTiles.carry b k x y).1,?_⟩
  induction k generalizing x y u with
  | zero => simp [head]
  | succ k ih =>
    let R := (2:ℤ)^b
    let M := block b k
    have rp : 0 < R := by unfold R; positivity
    have mp : 0 < M := by unfold M block; positivity
    have next : block b (k+1) = M*R := by
      unfold M R block
      rw [Nat.mul_succ b (k+1),pow_add]
    have step : x*y-head b (k+1) x y =
        (x/R*(y%M)-head b k (x/R) (y%M))*R + x%R*(y%M) := by
      rw [head]
      have dec : x*y = x*(y%M+M*(y/M)) := by rw [Int.emod_add_mul_ediv]
      have dx := Int.emod_add_mul_ediv x R
      rw [dec]
      unfold M R at *
      linear_combination -(y%block b k)*dx
    rw [step,next]
    by_cases high : k+1 ≤ v
    · have d : M ∣ 2^(b*v) := pow_dvd_pow _ (Nat.mul_le_mul_left b high)
      rw [Int.emod_eq_zero_of_dvd (d.trans hy),empty]
      simp only [mul_zero,sub_self,zero_mul,add_zero]
      exact mul_nonneg (by positivity) (mul_nonneg mp.le rp.le)
    have d : 2^(b*v) ∣ M := pow_dvd_pow _ (Nat.mul_le_mul_left b (by omega))
    have low : 2^(b*v) ∣ y%M := by
      rw [Int.emod_def]
      exact dvd_sub hy (dvd_mul_of_dvd_left d _)
    cases u with
    | zero =>
      have recBound := ih 0 (x/R) (y%M) (by simp) low
      have mul := mul_le_mul_of_nonneg_right recBound rp.le
      have tail := mul_le_mul (Int.emod_lt_of_pos x rp).le (Int.emod_lt_of_pos y mp).le
        (Int.emod_nonneg _ mp.ne') rp.le
      refine (add_le_add mul tail).trans_eq ?_
      rw [show k+1-0-v = k-0-v+1 by omega]
      push_cast
      ring
    | succ u =>
      rw [Nat.mul_succ,pow_add,mul_comm] at hx
      obtain ⟨a,ha⟩ := hx
      have prod : x = R*(2^(b*u)*a) := by rw [ha,mul_assoc]
      have divided : 2^(b*u) ∣ x/R := by
        rw [prod,Int.mul_ediv_cancel_left _ rp.ne']
        exact dvd_mul_right _ _
      have base : R ∣ x := ⟨_,prod⟩
      rw [Int.emod_eq_zero_of_dvd base,zero_mul,add_zero,show k+1-(u+1) = k-u by omega,
        ← mul_assoc]
      exact mul_le_mul_of_nonneg_right (ih u _ _ divided low) rp.le

theorem exact {b k u v : ℕ} {x y : ℤ} (hx : 2^(b*u) ∣ x) (hy : 2^(b*v) ∣ y)
    (covered : k ≤ u+v) : head b k x y = x*y := by
  have h := omitted b k u v x y hx hy
  rw [show k-u-v = 0 by omega] at h
  simp only [Nat.cast_zero,zero_mul] at h
  omega

-- A component is a list of signed products and one already aligned
-- constant. Double a contribution by repeating it. Negative products
-- debit their entire possible error at the injection word.
structure Term where
  x : ℤ
  y : ℤ
  u : ℕ
  v : ℕ
  negative : Bool

def Term.valid (b : ℕ) (t : Term) := 2^(b*t.u) ∣ t.x ∧ 2^(b*t.v) ∣ t.y
def Term.units (k : ℕ) (t : Term) := k-t.u-t.v
def Term.trueValue (t : Term) := ColumnOptions.attach t.negative (t.x*t.y)
def Term.lower (b k : ℕ) (t : Term) :=
  let h := head b k t.x t.y
  if t.negative then -h-t.units k*block b k else h

theorem bound {b : ℕ} (k : ℕ) (t : Term) (ok : t.valid b) :
    t.lower b k ≤ t.trueValue ∧ t.trueValue ≤ t.lower b k + t.units k*block b k := by
  have h := omitted b k t.u t.v t.x t.y ok.1 ok.2
  simp only [Term.lower,Term.trueValue,ColumnOptions.attach,Term.units]
  split <;> omega

def units (k : ℕ) (xs : List Term) := (xs.map (Term.units k)).sum
def lower (b k : ℕ) (c : ℤ) (xs : List Term) := c+(xs.map (Term.lower b k)).sum
def total (c : ℤ) (xs : List Term) := c+(xs.map Term.trueValue).sum

theorem sum {b : ℕ} (k : ℕ) (c : ℤ) (xs : List Term) (ok : ∀ x ∈ xs, x.valid b) :
    lower b k c xs ≤ total c xs ∧ total c xs ≤ lower b k c xs + units k xs*block b k ∧
    units k xs ≤ xs.length*k := by
  induction xs with
  | nil => simp [lower,total,units]
  | cons t xs ih =>
    obtain ⟨good,rest⟩ := List.forall_mem_cons.mp ok
    have h := bound k t good
    have small : t.units k ≤ k := by unfold Term.units; omega
    have r := ih rest
    simp only [total,lower,units,List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul,
      Nat.cast_add,add_mul] at r ⊢
    omega

structure Job where
  exponent : ℤ
  constant : ℤ
  terms : List Term
  tiles : ℕ

def Job.valid (b : ℕ) (j : Job) := ∀ t ∈ j.terms, t.valid b
def Job.complete (bits : ℕ) (j : Job) := pack bits j.exponent (total j.constant j.terms)

def attempt (b bits : ℕ) (j : Job) : Option Word :=
  let n := units j.tiles j.terms
  let l := lower b j.tiles j.constant j.terms
  let errorBits := n.log2+1 + b*(j.tiles+1)
  if n == 0 || GuardWindow.clear 32 bits errorBits l then some (pack bits j.exponent l)
  else none

theorem stable {b : ℕ} (bits : ℕ) (j : Job) (ok : j.valid b)
    (w : Word) (yes : attempt b bits j = some w) : w = j.complete bits := by
  let n := units j.tiles j.terms
  obtain ⟨lo,hi,_⟩ := sum j.tiles j.constant j.terms ok
  unfold attempt at yes
  dsimp only at yes
  split at yes
  · next fit =>
    obtain rfl := (Option.some.inj yes).symm
    rcases Bool.or_eq_true_iff.mp fit with done | clear
    · rw [beq_iff_eq.mp done,Nat.cast_zero,zero_mul,add_zero] at hi
      rw [le_antisymm lo hi]
      rfl
    apply GuardWindow.accepts j.exponent clear lo
    apply hi.trans
    apply add_le_add_right
    rw [pow_add]
    have enough : (n:ℤ) ≤ 2^(n.log2+1) := by exact_mod_cast (show n < 2^(n.log2+1) from Nat.lt_log2_self).le
    exact mul_le_mul_of_nonneg_right enough (by unfold block; positivity)
  · contradiction

-- Only the failed components need to be recomputed, provided a second
-- Step reads the pre-step snapshot and publishes after a common join.
-- Jobs can have different depths and a checkpoint can request all bits.
def repair (b bits : ℕ) (j : Job) : Word :=
  (attempt b bits j).getD (j.complete bits)

theorem selective {b : ℕ} (bits : ℕ) (j : Job) (ok : j.valid b) :
    repair b bits j = j.complete bits := by
  unfold repair
  cases h : attempt b bits j with
  | none => rfl
  | some w => exact stable bits j ok w h

theorem checkpoint {b : ℕ} (bits : ℕ) (jobs : List Job) (ok : ∀ j ∈ jobs, j.valid b) :
    jobs.map (repair b bits) = jobs.map (Job.complete bits) := by
  apply List.map_congr_left
  exact fun j h => selective bits j (ok _ h)

theorem history {α : Type} (b : ℕ) (make : α → ℕ → List Job)
    (valid : ∀ s n j, j ∈ make s n → j.valid b) (publish : α → List Word → α)
    (widths : List ℕ) (s : α) :
    widths.foldl (fun p n => publish p ((make p n).map (repair b n))) s =
    widths.foldl (fun p n => publish p ((make p n).map (Job.complete n))) s := by
  induction widths generalizing s with
  | nil => rfl
  | cons n ns ih =>
    rw [List.foldl_cons,List.foldl_cons,checkpoint n _ (valid s n),ih]

-- Width and guard reduction do not commute. A failed attempt at a
-- checkpoint cannot be repaired at just the active width.
theorem width_witness :
    pack 32 0 (2^63+1) = pack 32 0 (2^63) ∧
    pack 64 0 (2^63+1) ≠ pack 64 0 (2^63) := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRepair
