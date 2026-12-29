module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapWord
public import FractalSharkProofs.ReferenceOrbit.ReturnMapSeries
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Checked replay of the delayed-error experiment. The scan forgets
each row as soon as the two coordinates have been certified. Agreement
at all intermediate samples is deliberately checked separately from
agreement at the final return. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapReplay
section

open GPU.Research.IntegerScan ReturnMapBall ReturnMapWord ReturnMapSeries

def agrees (g : G) (x y : Ball) (expected : Bool) : Bool :=
  match words g x, words g y with
  | some s, some t => (s == t) == expected
  | _, _ => false

variable {g : G} {z x y : Ball} {c a b : ℂ}

theorem agrees_ok (hx : x.contains g a) (hy : y.contains g b) {expected : Bool}
    (ok : agrees g x y expected = true) : PairAgrees a b ↔ expected = true := by
  unfold agrees at ok
  cases h : words g x <;> cases k : words g y <;> simp [h,k] at ok
  rw [ReturnMapWord.compare hx hy h k,← ok]
  simp

/-- First count k successful copies, then require an actual difference
at the next sample. The returned ball is the direct endpoint. -/
def copies (g : G) (z : Ball) : ℕ → Ball → Ball → Option Ball
  | 0, x, y => if agrees g x y false then some y else none
  | k+1, x, y =>
    if agrees g x y true then copies g z k (update g z x) (update g z y) else none

theorem copies_ok (hc : z.contains g c) {s p k : ℕ}
    (hx : x.contains g (orbit c s)) (hy : y.contains g (orbit c (p+s)))
    {v : Ball} (ok : copies g z k x y = some v) :
    v.contains g (orbit c (p+(s+k))) ∧
      ∀ j ≤ k, PairAgrees (orbit c (s+j)) (orbit c (p+(s+j))) ↔ j < k := by
  induction k generalizing x y s with
  | zero =>
    rw [copies] at ok
    split at ok
    · rename_i pass
      obtain rfl := Option.some.inj ok
      refine ⟨hy,fun j hj => ?_⟩
      have hj₀ : j = 0 := by omega
      simpa [hj₀] using agrees_ok hx hy pass
    · contradiction
  | succ k ih =>
    rw [copies] at ok
    split at ok
    · rename_i pass
      have hy' : (update g z y).contains g (orbit c (p+(s+1))) := by
        rw [← Nat.add_assoc p s 1,orbit]
        exact step_ok hc hy
      obtain ⟨last,prior⟩ := ih (s := s+1) (step_ok hc hx) hy' ok
      rw [show s+(k+1) = s+1+k by omega]
      refine ⟨last,?_⟩
      intro j hj
      cases j with
      | zero => simpa using agrees_ok hx hy pass
      | succ j =>
        rw [show s+(j+1) = s+1+j by omega,Nat.succ_lt_succ_iff]
        exact prior j (by omega)
    · contradiction

/-- The base slot now carries the direct orbit. Each other slot is
an independently continued low-order prediction. -/
def advance (g : G) (z : Ball) (q : Series Ball) : Series Ball :=
  ⟨update g z q.base,update g z q.linear,update g z q.quad,update g z q.cubic⟩

def pattern (g : G) (q : Series Ball) (matchLow : Bool) : Bool :=
  agrees g q.base q.linear matchLow && agrees g q.base q.quad matchLow &&
    agrees g q.base q.cubic true

def scan (g : G) (z : Ball) : ℕ → Series Ball → Option (Series Ball)
  | 0, q => if pattern g q false then some q else none
  | n+1, q => if pattern g q true then scan g z n (advance g z q) else none

def Match (q : Series ℂ) (low : Prop) : Prop :=
  (PairAgrees q.base q.linear ↔ low) ∧ (PairAgrees q.base q.quad ↔ low) ∧
    PairAgrees q.base q.cubic

theorem pattern_ok {q : Series Ball} {u : Series ℂ} (hq : q.covers g u) {low : Bool}
    (ok : pattern g q low = true) : Match u (low = true) := by
  simp only [pattern,Bool.and_eq_true] at ok
  obtain ⟨hz,ha,hb,hh⟩ := hq
  exact ⟨agrees_ok hz ha ok.1.1,agrees_ok hz hb ok.1.2,(agrees_ok hz hh ok.2).mpr rfl⟩

noncomputable def after (c : ℂ) (q : Series ℂ) (n : ℕ) : Series ℂ :=
  ⟨follow c q.base n,follow c q.linear n,follow c q.quad n,follow c q.cubic n⟩

theorem scan_ok {n : ℕ} {q v : Series Ball} {u : Series ℂ}
    (hc : z.contains g c)
    {s : ℕ} (initial : q.covers g (after c u s)) (ok : scan g z n q = some v) :
    v.covers g (after c u (s+n)) ∧ ∀ j ≤ n, Match (after c u (s+j)) (j < n) := by
  induction n generalizing q s with
  | zero =>
    rw [scan] at ok
    split at ok
    · rename_i pass
      obtain rfl := Option.some.inj ok
      refine ⟨initial,fun j hj => ?_⟩
      have hj₀ : j = 0 := by omega
      simpa [hj₀] using pattern_ok initial pass
    · contradiction
  | succ n ih =>
    rw [scan] at ok
    split at ok
    · rename_i pass
      obtain ⟨hz,ha,hb,hh⟩ := initial
      have post : (advance g z q).covers g (after c u (s+1)) :=
        ⟨step_ok hc hz,step_ok hc ha,step_ok hc hb,step_ok hc hh⟩
      obtain ⟨last,prior⟩ := ih post ok
      rw [show s+(n+1) = s+1+n by omega]
      refine ⟨last,fun j hj => ?_⟩
      cases j with
      | zero => simpa using pattern_ok (q := q) (u := after c u s) ⟨hz,ha,hb,hh⟩ pass
      | succ j =>
        rw [show s+(j+1) = s+1+j by omega,Nat.succ_lt_succ_iff]
        exact prior j (by omega)
    · contradiction

/-- A bounded-memory experiment. With old length k+1 and gap d,
the return is at p = k+1+d. The suffix has n ordinary transitions.
The four last rows can be inspected without retaining the trace. -/
structure Witness where
  returning : Ball
  chosen : Series Ball
  last : Series Ball

def replay (g : G) (z : Ball) (k d n : ℕ) : Option Witness := do
  let q := train g z k
  let t := (update g z)^[d] q.base
  let direct ← copies g z k z (update g z t)
  let start := { q.eval g (t.sq g) with base := direct }
  let last ← scan g z n start
  return ⟨t,start,last⟩

noncomputable def proposals (c : ℂ) (p k : ℕ) : Series ℂ :=
  { partials (coeff c k) ((orbit c p)^2) with base := orbit c (p+(k+1)) }

/-- For *every* complex parameter in the input disk an accepted
scan proves k initial matches and a mismatch at offset k+1. All
three predictions have identical projections for n rows. At the next return
precisely the first two fail the pair test. -/
theorem replay_ok (hc : z.contains g c) {k d n : ℕ} {w : Witness}
    (ok : replay g z k d n = some w) :
    let p := k+1+d
    let q := proposals c p k
    w.returning.contains g (orbit c p) ∧ w.chosen.covers g q ∧
      w.last.covers g (after c q n) ∧
      (∀ j ≤ k, PairAgrees (orbit c (1+j)) (orbit c (p+(1+j))) ↔ j < k) ∧
      (∀ j ≤ n, Match (after c q j) (j < n)) := by
  let p := k+1+d
  let q := train g z k
  let t := (update g z)^[d] q.base
  have seed : q.covers g (coeff c k) := trained hc k
  have back := seed.1
  rw [base] at back
  have ht : t.contains g (orbit c p) := by
    have atReturn := continued hc back d
    rwa [follow_orbit] at atReturn
  have hi : z.contains g (orbit c 1) := by simpa [orbit] using hc
  have hj : (update g z t).contains g (orbit c (p+1)) := step_ok hc ht
  change (do
    let direct ← copies g z k z (update g z t)
    let start := { q.eval g (t.sq g) with base := direct }
    let last ← scan g z n start
    pure (Witness.mk t start last)) = some w at ok
  cases old : copies g z k z (update g z t) with
  | none => simp [old] at ok
  | some direct =>
    obtain ⟨hend,earlier⟩ := copies_ok hc hi hj old
    rw [Nat.add_comm 1 k] at hend
    let start := { q.eval g (t.sq g) with base := direct }
    have approx := evaluate seed (sq_ok ht)
    have init : start.covers g (after c (proposals c p k) 0) := ⟨hend,approx.2⟩
    cases current : scan g z n start with
    | none =>
      rw [old] at ok
      change (scan g z n start).bind (fun t' => some ⟨t,start,t'⟩) = some w at ok
      simp [current] at ok
    | some final =>
      rw [old] at ok
      change (scan g z n start).bind (fun t' => some ⟨t,start,t'⟩) = some w at ok
      rw [current,Option.bind_some,Option.some.injEq] at ok
      subst w
      obtain ⟨last,all⟩ := scan_ok hc init current
      rw [Nat.zero_add] at last
      simp only [Nat.zero_add] at all
      exact ⟨ht,⟨hend,approx.2⟩,last,earlier,all⟩

/-- Exact rational coordinates are floored once. Two grid units
cover both component roundings simultaneously. -/
def encode (g : G) (p : PrecisionEstimate.Parameter) : Ball :=
  ⟨⟨⌊p.x*g.scale⌋,⌊p.y*g.scale⌋⟩,2⟩

theorem encode_ok (g : G) (p : PrecisionEstimate.Parameter) : (encode g p).contains g p.value := by
  have h := g.quantize_error p
  rw [norm_sub_rev] at h
  simpa only [Ball.contains,encode,pair,GPU.Research.IntegerScan.read,
    FractalSharkProofs.DirectPrecision.ReturnMap.Grid.quantize,
    FractalSharkProofs.DirectPrecision.ReturnMap.Grid.down,
    FractalSharkProofs.DirectPrecision.ReturnMap.Grid.slack,Int.cast_ofNat] using h

theorem verified {point : PrecisionEstimate.Parameter} {k d n : ℕ} {w : Witness}
    (ok : replay g (encode g point) k d n = some w) :
    let c := point.value
    let p := k+1+d
    (∀ j ≤ k, PairAgrees (orbit c (1+j)) (orbit c (p+(1+j))) ↔ j < k) ∧
      ∀ j ≤ n, Match (after c (proposals c p k) j) (j < n) :=
  (replay_ok (encode_ok g point) ok).2.2.2

/-- Independent copy probe. It requires the first *different* pair
too, so an inconclusive interval cannot inflate or shorten the run. -/
def probe (g : G) (z : Ball) (p k : ℕ) : Option Ball := do
  let t := (update g z)^[p] origin
  let _ ← copies g z k z (update g z t)
  return t

theorem probe_ok {p k : ℕ} {v : Ball} (hc : z.contains g c) (pass : probe g z p k = some v) :
    v.contains g (orbit c p) ∧
    ∀ j ≤ k, PairAgrees (orbit c (1+j)) (orbit c (p+(1+j))) ↔ j < k := by
  let t := (update g z)^[p] origin
  have atZero : origin.contains g (orbit c 0) := origin_ok g
  have ht : t.contains g (orbit c p) := by
    have h := continued hc atZero p
    rwa [follow_orbit,Nat.zero_add] at h
  unfold probe at pass
  cases xs : copies g z k z (update g z t) with
  | none =>
    change (copies g z k z (update g z t)).bind (fun _ => some t) = some v at pass
    simp [xs] at pass
  | some direct =>
    change (copies g z k z (update g z t)).bind (fun _ => some t) = some v at pass
    rw [xs,Option.bind_some,Option.some.injEq] at pass
    have h₀ : z.contains g (orbit c 1) := by simpa [orbit] using hc
    have h₁ : (update g z t).contains g (orbit c (p+1)) := step_ok hc ht
    rw [← pass]
    exact ⟨ht,(copies_ok hc h₀ h₁ xs).2⟩

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapReplay
