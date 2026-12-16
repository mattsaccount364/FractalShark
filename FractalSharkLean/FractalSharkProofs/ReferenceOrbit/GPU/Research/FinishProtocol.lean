module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.StoredCorrection
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.CompletionCosts

/-! Checkpoint and speculative completion protocol. Preserve the original
trajectory on a miss. Every speculative success, including a saved point
submitted again on resume, must discharge the same publication check. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.FinishProtocol
open PrecisionEstimate (Parameter)
open IntegerScan (G Pair)
open FinalAcceptance (Request)

-- The poll and divisor indices are absolute. Restarting their schedule
-- at each chunk would change both the rejection and cancellation paths.
theorem append (g : G) (norm keep : ℕ) (a : Pair) (r C : ℤ) (p : ℕ)
    (stop : ℕ → Bool) (m n i : ℕ) (s : IntegerScan.State) :
    ScaledDisk.scan g norm keep a r C p stop (m+n) i s =
    (ScaledDisk.scan g norm keep a r C p stop m i s).bind
      (ScaledDisk.scan g norm keep a r C p stop n (i+m)) := by
  induction m generalizing i s with
  | zero => simp [ScaledDisk.scan]
  | succ m ih =>
    rw [Nat.succ_add,ScaledDisk.scan,ScaledDisk.scan]
    split
    · rfl
    split
    · rfl
    rw [ih,show i+1+m = i+m.succ by omega]

-- A checkpoint is a hint. Partial state requires a matching key (including
-- the two radii, center, precision and phase) and a valid prefix invariant.
def restore (key saved n p : ℕ) (s : IntegerScan.State) : ℕ × IntegerScan.State :=
  if key = saved ∧ 0 < n ∧ n < p then (n,s) else (0,default)

theorem restart (key saved p : ℕ) (s : IntegerScan.State) : restore key saved 0 p s = (0,default) := by
  simp [restore]

theorem resume (g : G) (norm keep : ℕ) (a : Pair) (r C : ℤ) (p : ℕ)
    (stop : ℕ → Bool) (key saved n : ℕ) (s : IntegerScan.State)
    (prefixOK : key = saved → 0 < n → n < p →
      ScaledDisk.scan g norm keep a r C p stop n 0 default = some s) :
    let t := restore key saved n p s
    ScaledDisk.scan g norm keep a r C p stop (p-t.1) t.1 t.2 =
      ScaledDisk.scan g norm keep a r C p stop p 0 default := by
  unfold restore
  split
  · rename_i h
    have eq := append g norm keep a r C p stop n (p-n) 0 default
    rw [Nat.add_sub_of_le h.2.2.le,prefixOK h.1 h.2.1 h.2.2,zero_add] at eq
    exact eq.symm
  · simp

theorem interrupted (g : G) (norm keep : ℕ) (a : Pair) (r C : ℤ) (p i n : ℕ)
    (s : IntegerScan.State) (stop : ℕ → Bool) (poll : i%64 = 0) (cancel : stop i = true) :
    ScaledDisk.scan g norm keep a r C p stop (n+1) i s = none := by
  rw [ScaledDisk.scan]
  simp [poll,cancel]

-- Each attempt starts at a completed endpoint. The list contains only
-- the screen hits, in order. The final full-width solver is the caller's
-- fallback. Rejected scans have no access to its checkpoint.
structure Attempt where
  g : G
  a : Pair
  r : ℤ
  norm : ℕ
  keep : ℕ
  stop : ℕ → Bool
  copy : Pair → Parameter
  cancelled : Bool
  ns : ℕ

def evaluate (q : Request) (sq : ℚ) (t : Attempt) :=
  StoredCorrection.run q sq t.g t.norm t.keep t.a t.r t.stop t.copy

inductive End where
  | retry
  | cancelled
  | verified (y : Parameter)

structure Result where
  state : End
  paid : ℕ

def loop (q : Request) (sq : ℚ) : List Attempt → Result
  | [] => ⟨.retry,0⟩
  | t :: ts =>
    if t.cancelled then ⟨.cancelled,t.ns⟩
    else match evaluate q sq t with
      | some y => ⟨.verified y,t.ns⟩
      | none =>
        let tail := loop q sq ts
        ⟨tail.state,t.ns + tail.paid⟩

theorem cancel (q : Request) (sq : ℚ) (t : Attempt) (ts : List Attempt)
    (h : t.cancelled = true) : loop q sq (t::ts) = ⟨.cancelled,t.ns⟩ := by
  simp [loop,h]

theorem misses (q : Request) (sq : ℚ) (ts : List Attempt)
    (h : ∀ t ∈ ts, t.cancelled = false ∧ evaluate q sq t = none) :
    loop q sq ts = ⟨.retry,(ts.map Attempt.ns).sum⟩ := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    obtain ⟨⟨live,miss⟩,rest⟩ := List.forall_mem_cons.mp h
    simp [loop,live,miss,ih rest]

theorem safe (q : Request) (sq : ℚ) (ts : List Attempt) (y : Parameter)
    (ok : (loop q sq ts).state = .verified y) : StoredCorrection.Valid q sq y := by
  induction ts with
  | nil => cases ok
  | cons t ts ih =>
    rw [loop] at ok
    split at ok
    · cases ok
    split at ok
    · rename_i u h
      cases ok
      exact (StoredCorrection.sound h).1
    · exact ih ok

-- A measured saved suffix includes the prior verifier. The other terms
-- are total fees across *all* attempts, including rejected attempts.
def maxFee (base saved targetPercent : ℕ) :=
  CompletionCosts.ceiling (targetPercent*base/100) (base-saved) 1

theorem deadline {base saved pct limit : ℕ}
    (ok : maxFee base saved pct = some limit) (fees : ℕ) :
    100*(base-saved+fees) ≤ pct*base ↔ fees ≤ limit := by
  rw [← CompletionCosts.quoted ok fees,one_mul,Nat.le_div_iff_mul_le (by decide),Nat.mul_comm _ 100]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.FinishProtocol
