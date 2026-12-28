module

import FractalSharkProofs.ReferenceOrbit.ReturnMapWork

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapWork

open Asymptotics

-- The quartic, sextic and octic scans need 8, 14 and 22 scalar
-- products per row versus 12, 20 and 32 with four-product arithmetic.
example : [2,3,4].map scalarProducts = [8,14,22] := by decide

-- A mixed precision example without a map. At a quadratic price, 100
-- full-width and 104 half-width steps (four speculative) are cheaper
-- than 200 full-width steps provided the surcharge is below 7400.
private def contracted : List Stage := [⟨100,10⟩,⟨104,5⟩]

example (B : ℕ) : Stage.cost contracted (fun p => p^2) + B < 200 * 10^2 ↔ B < 7400 := by
  rw [Stage.faster_iff (extra := 4) (P := 10) (M := fun p => p^2) B
    (fun _ _ h => Nat.pow_le_pow_left h 2)
    (by simp [contracted]) (by decide)]
  rw [show Stage.saved contracted (fun p => p^2) 10 = 7800 by decide]
  omega

-- View 13 under Direct. The first contraction occurs at sample 32769,
-- the second at 65537. The last batch includes lookahead. M is a price
-- for the effective grid, including any hardware plateaus. In particular
-- a decrease in arithmetic width alone does not imply a speedup.
private def directExample : List Stage := [⟨32768,14784⟩, ⟨32768,10560⟩, ⟨5120,8000⟩]

example (M : ℕ → ℕ) (B : ℕ) :
    Stage.cost directExample M + B < 69078 * M 14784 ↔
      32768 * M 10560 + 5120 * M 8000 + B < 36310 * M 14784 := by
  simp only [Stage.cost, directExample, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  omega

-- Idealized 32-bit limb-pair work, before carry, launch or delivery costs.
-- No claim is made that Direct wall time is quadratic in the active width.
example (B : ℕ) :
    Stage.cost directExample (fun p => (p/32)^2) + B < 69078 * (14784/32)^2 ↔ B < 3861716440 := by
  rw [show Stage.cost directExample (fun p => (p/32)^2) = 10882568192 by decide,
    show 69078 * (14784/32)^2 = 14744284632 by decide]
  omega

-- View 30 has two short contractions separated by a full-grid recovery.
-- Reconstruct device work (including discarded lookahead) from the batch
-- counters. The two contracted stages charge S per step if both can use
-- the shorter transform. F is the full-grid price. B is the additional
-- setup, state transfer, replay control and other non-product work.
-- The same capture at fixed precision executes 671744 full advances.
private def transformExample : List Stage :=
  [⟨654336,380544⟩, ⟨6144,203072⟩, ⟨1024,380544⟩, ⟨12288,203328⟩]

example : Stage.steps transformExample = 673792 := by decide

example (F S B : ℕ) :
    Stage.cost transformExample (fun bits => if bits = 380544 then F else S) + B <
      671744 * F ↔ 18432 * S + B < 16384 * F := by
  simp [Stage.cost, transformExample]
  omega

-- The shorter trace in View 14 uses just the first successful map. As
-- below, one endpoint is credited in each complete block, not duplicated
-- among the 87390 interior rows, and all 44527 advances are charged.
private def firstLevel : Trace :=
  { plain := 29295, extra := 44527 - 29295, missed := 0, tail := 0, partialRows := 0
    levels := [⟨9711,3,by decide,by decide,9,false⟩] }

example : firstLevel.samples = 116694 := by decide
example : firstLevel.work 0 1 1 = 93117 := by decide
example : firstLevel.work 0 1 1 < firstLevel.full 1 := by decide

-- A non-divisor pair of nested periods from a View 12 trace. The inner
-- endpoint terminates each run of 9710 reused rows and is counted once.
-- Charge all 44527 GPU advances, including the 9711-row wide recapture,
-- lookahead and checkpoint restores. The final tail is charged twice.
-- This instantiates the counting model, not the certificate or the clock.
private def nestedExample : Trace :=
  { plain := 29295, extra := 44527 - 29295, missed := 0, tail := 35898, partialRows := 0
    levels := [⟨116694,1,by decide,by decide,15,false⟩, ⟨9711,3,by decide,by decide,9,false⟩] }

example : Nested 9711 116694 nestedExample.levels := by
  simp [nestedExample, Nested]

example : nestedExample.samples = 1903002 := by decide
example : Productive nestedExample.samples nestedExample.levels := by
  rw [show nestedExample.samples = 1903002 by decide]
  simp [Productive, nestedExample]
example : nestedExample.work 0 1 1 = 281638 := by decide
example : 6 * nestedExample.work 0 1 1 < nestedExample.full 1 := by decide

-- Exact delivery budget for this trace, charging a coefficient product
-- or endpoint product at the same price F as a full ordinary advance.
-- W absorbs fixed control, delivery and amortized setup per logical sample.
example (W F : ℕ) :
    nestedExample.work W F F < nestedExample.full F ↔ 1903002 * W < 1621364 * F := by
  have count : nestedExample.samples = 1903002 := by decide
  have charge : nestedExample.outside + trained nestedExample.levels +
      evaluated nestedExample.levels = 281638 := by decide
  rw [Trace.work, Trace.full, count, add_assoc, ← Nat.add_mul, charge]
  omega

-- Alternatively account for a pessimistic eight interrupted stretches
-- when their actual lengths are unavailable. Start with no extra advances
-- so that no recaptured or speculative row is charged twice.
example : 6 * (({ nestedExample with extra := 0 } : Trace).withCapture 9711 8 1024).work 0 1 1 <
    nestedExample.full 1 := by decide

-- Charge a complete refit at degree eight, all reconstruction endpoints,
-- a final incomplete block and abandoned work even if no further map fits.
private def retried : Trace :=
  { plain := 8, extra := 1, missed := 2, tail := 0, partialRows := 3
    levels := [⟨8,2,by decide,by decide,5,true⟩] }

example : retried.samples = 51 := by decide
example : retried.outside = 25 := by decide
example : trained retried.levels = 81 := by decide
example : evaluated retried.levels = 40 := by decide

-- Two successful levels starting with the same period b at every zoom
-- depth. After n-1 repeats the engine promotes to period b*n. A further
-- n-1 repeats give b*n² samples. Even full-price endpoints suffice and
-- no decrease of the initial period's endpoint cost is assumed.
private def fromFixed (b n : ℕ) : Trace :=
  { plain := b, extra := 0, missed := 0, tail := 0, partialRows := 0
    levels := [⟨b*n,4,by decide,by decide,n-1,false⟩, ⟨b,4,by decide,by decide,n-1,false⟩] }

private theorem fixed_promotes {b n : ℕ} (hb : 0 < b) (hn : 2 ≤ n) :
    (fromFixed b n).Promoted n 1 := by
  have mul (p : ℕ) : p + p * (n-1) = p*n := by
    calc
      _ = p * (1 + (n-1)) := by ring
      _ = _ := by rw [show 1 + (n-1) = n by omega]
  have count : (fromFixed b n).samples = b*n*n := by
    simp only [Trace.samples, fromFixed, covered, List.map_cons, List.map_nil, List.sum_cons,
      List.sum_nil, add_zero]
    rw [add_comm (b*n*(n-1)), ← add_assoc, mul, mul]
  have long : n ≤ b*n := by simpa using Nat.mul_le_mul_right n (show 1 ≤ b from hb)
  refine ⟨⟨b*n,4,by decide,by decide,n-1,false⟩, [⟨b,4,by decide,by decide,n-1,false⟩],
    rfl,?_,?_,?_,long,?_⟩
  · simp [fromFixed, hb, show 0 < b*n by omega]
  · rw [count]
    simp only [fromFixed, Productive, mul]
    exact ⟨by omega, le_rfl, by omega, le_rfl, trivial⟩
  · change b + 0 + 8 * 0 + 2 * 0 ≤ 1 * (b*n)
    simpa using Nat.mul_le_mul_left b (show 1 ≤ n by omega)
  · rw [count]
    exact le_of_eq (Nat.mul_comm n (b*n))

-- A doubled binary exponent with full-step work at least linear in bits.
example {b : ℕ} (hb : 0 < b) {M : ℕ → ℕ} (linear : ∀ p, p ≤ M p) :
    (fun n : ℕ => ((fromFixed b n).work 1 (M (2*n)) (M (2*n)) : ℝ)) =o[Filter.atTop]
      (fun n : ℕ => ((fromFixed b n).full (M (2*n)) : ℝ)) := by
  apply Trace.promoted_order (k := id) (K := 1) Filter.tendsto_id
  filter_upwards [Filter.eventually_ge_atTop 2] with n hn
  exact ⟨fixed_promotes hb hn, by simpa using (show n ≤ 2*n by omega).trans (linear (2*n))⟩

#print axioms product_cap
#print axioms coefficient_saving
#print axioms Stage.account
#print axioms Stage.faster_iff
#print axioms productive_depth
#print axioms Level.training_bound
#print axioms Level.evaluation_bound
#print axioms nested_cost
#print axioms productive_coverage
#print axioms productive_cost
#print axioms Trace.promoted_scale
#print axioms Trace.promoted_order
#print axioms Trace.output_floor
#print axioms Trace.restart_floor
#print axioms Trace.finite
#print axioms Trace.scaled
#print axioms Trace.strict
#print axioms Trace.capture_cost
#print axioms Trace.Saving.withCapture
#print axioms Trace.captured_order
#print axioms Trace.strict_order
#print axioms Trace.doubled_depth
#print axioms Trace.fixed_parent
#print axioms Trace.sample_count
#print axioms Trace.quadratic_rates
#print axioms Trace.quadratic_order
#print axioms Trace.no_reuse

end FractalSharkProofs.ReferenceOrbit.ReturnMapWork
