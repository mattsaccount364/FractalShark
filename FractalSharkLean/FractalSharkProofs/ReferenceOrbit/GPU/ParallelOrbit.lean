module

public import FractalSharkProofs.ReferenceOrbit.GPU.WholeOrbit
import Mathlib.Tactic.Ring

/-! Ordered parallel carry emission inside all four output streams.
A schedule controls partition sizes only. It cannot supply output data. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.ParallelOrbit
open FusedCarry Spectral Iteration ParallelCarry FeatureEndpoint
noncomputable section

/-- Regroup a signed aligned integer into base-2^32 words before
combining it with the inverse stream. This is a logical representation,
independent of the instruction sequence used to extract a slice. -/
def split32 (sgn : ℤ) : ℕ → ℕ → List ℤ
  | 0,_ => []
  | n+1,x => sgn*(x%4294967296 : ℕ) :: split32 sgn n (x/4294967296)

theorem split32_spec (sgn : ℤ) (unit : sgn = 1 ∨ sgn = -1)
    (n x : ℕ) (h : x < 4294967296^n) :
    value (split32 sgn n x) = sgn*x ∧
    ∀ i, (word (split32 sgn n x) i).natAbs ≤ 4294967295 := by
  induction n generalizing x with
  | zero =>
    have : x = 0 := by simpa using h
    simp [split32, value, this, word]
  | succ n ih =>
    rw [pow_succ] at h
    obtain ⟨e,hb⟩ := ih _ ((Nat.div_lt_iff_lt_mul (by decide : 0 < 4294967296)).mpr h)
    rw [split32, value, e]
    constructor
    · unfold base
      rcases unit with rfl | rfl <;> simp <;> omega
    · rintro (_|i)
      · simp only [word, List.getElem?_cons_zero, Option.getD_some]
        rcases unit with rfl | rfl <;> simp <;> omega
      · exact hb i

def linear (x : ℤ) :=
  split32 (if x < 0 then -1 else 1) (Nat.log 4294967296 x.natAbs+1) x.natAbs

theorem linear_spec (x : ℤ) : value (linear x) = x ∧
    ∀ i, (word (linear x) i).natAbs ≤ 4294967295 := by
  have h := split32_spec (if x < 0 then -1 else 1) (by split <;> simp)
    _ x.natAbs (Nat.lt_pow_succ_log_self (by decide : 1 < 4294967296) _)
  refine ⟨h.1.trans ?_,h.2⟩
  split <;> omega

structure Schedule where
  parts : List ℤ → List (List ℤ)
  ordered : ∀ xs, (parts xs).flatten = xs

/-- A concrete example, including both empty and ragged pieces. -/
def bisect (i : ℕ) : Schedule :=
  ⟨fun xs => [xs.take i,xs.drop i],fun xs => by simp⟩

variable (q : Schedule) {s u : ℕ}

def collect (out : Output s u) (p : ℤ) (a : Iteration.Linear) : ℝ :=
  let e := min p a.exponent
  let xs := recover s out.words.length out.bins
  let addend := linear (value a.limbs * 2^(a.exponent-e).toNat)
  let parts := q.parts (fuse (p-e).toNat xs addend)
  let digits := emit 0 parts
  ((value digits.1 + base^parts.flatten.length * digits.2 : ℤ) : ℝ) * 2^e

theorem collect_eq (out : Output s u) (p : ℤ) (a : Iteration.Linear)
    (lo : 1 ≤ s) (hi : s ≤ 25) (hu : u ≤ 12*2^s*65535^2) :
    collect q out p a = gather out p a := by
  unfold collect gather
  dsimp only
  rw [parallel_finish out lo hi hu _ _ _ (q.ordered _) (linear_spec _).2,
    finish_exact _ lo hi hu, finish_exact _ lo hi hu, align_value, (linear_spec _).1]

def step {m n : ℕ} (f : Frame s m n) : Jet :=
  let re := (f.x.add f.y).mul (f.x.add f.y.neg) f.zz
  let im := (f.x.mul f.y f.zz).twice
  let a := f.x.mul f.dx f.zd
  let b := f.y.mul f.dy f.zd
  let t := (f.x.add f.y).mul (f.dx.add f.dy) f.zd
  ⟨⟨collect q re (f.e+f.e) f.cx, collect q im (f.e+f.e) f.cy⟩,
   ⟨collect q (a.add b.neg).twice (f.e+f.de) one,
    collect q ((t.add a.neg).add b.neg).twice (f.e+f.de) zero⟩,
    Refinement.secondComponents (· + ·) (· - ·) (· * ·) id f.before⟩

theorem step_eq {m n : ℕ} (f : Frame s m n) : step q f = f.fourWay := by
  dsimp only [step,Frame.fourWay,Frame.twoWay,Frame.derivative]
  rw [collect_eq _ _ _ _ f.lo f.hi (by omega),collect_eq _ _ _ _ f.lo f.hi (by omega),
    collect_eq _ _ _ _ f.lo f.hi (by omega),collect_eq _ _ _ _ f.lo f.hi (by omega)]

def execute : Dispatch.Job → Jet
  | .origin c => ⟨c,1,0⟩
  | .transform f => step q f

theorem execute_eq (j : Dispatch.Job) : execute q j = j.execute := by
  cases j with
  | origin => rfl
  | transform f => exact step_eq q f

variable {c : ℂ} (d : Dispatch.Device c)

/-- The schedule may change with the iteration number. -/
def loop (schedule : ℕ → Schedule) : ℕ → ℕ → Jet → Dispatch.Result
  | 0,_,x => ⟨⟨0,0,.limit⟩,[],x⟩
  | fuel+1,i,x =>
    if d.near i x then ⟨Trace.terminal .nearReturn,[x.z],x⟩
    else if d.escaped i x then ⟨Trace.terminal .escape,[x.z],x⟩
    else match d.issue i x with
      | none => ⟨Trace.terminal .unsupported,[],x⟩
      | some j => (loop schedule fuel (i+1) (execute (schedule i) j)).push x.z

theorem schedule_independent (schedule : ℕ → Schedule) (n i : ℕ) (x : Jet) :
    loop d schedule n i x = Dispatch.run d n i x := by
  induction n generalizing i x with
  | zero => rfl
  | succ n ih =>
    rw [loop, Dispatch.run]
    split
    · rfl
    split
    · rfl
    cases h : d.issue i x <;> simp [execute_eq,ih]

theorem published_orbit (schedule : ℕ → Schedule) (n : ℕ) :
    loop d schedule n 1 ⟨c,1,0⟩ =
      Dispatch.specification (c := c) 1 (Trace.runFrom (Dispatch.decision d) n 1) := by
  rw [schedule_independent]
  exact Dispatch.render_spec _ _

end
end FractalSharkProofs.ReferenceOrbit.GPU.ParallelOrbit
