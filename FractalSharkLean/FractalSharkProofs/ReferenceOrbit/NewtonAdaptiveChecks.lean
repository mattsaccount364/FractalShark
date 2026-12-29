module

import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveSolver
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePrecision
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit

open FeatureEndpoint NewtonAdaptivePublication NewtonAdaptiveWork

-- An exact hit at the proper divisor is sufficient for rejection,
-- even if the derivative there vanishes and Small would return false.
example (g : Guard) (seed c : ℂ) (r : ℝ) (bits : ℕ)
    (hit : (g.atIndex c 1).z = 0) : IsEmpty (Published g seed c r bits 2) :=
  ⟨fun w => (w.numerical.2.2 1 (by decide) (by decide) (by decide)).1 hit⟩

-- The block used for jumping need not divide the candidate period.
example : ¬Listed 35452 8861 := by rw [divisors (by decide)]; decide

-- A positive resume at half-period still owes that boundary check.
example {g : Guard} {c : ℂ} {bits : ℕ} (s : Scan g c bits 35452)
    (atBoundary : s.start = 17726) :
    ShortClear bits g.read (evaluate (g.step c) Jet.zero s.saved s.start 17726) := by
  rw [s.same atBoundary.le]
  simpa [Test] using s.coverage (by decide) (j := 17726) (by decide) (by decide)

-- The rounded comparison is inclusive and needs a positive denominator.
example : Small 4 ⟨1,256⟩ := by norm_num [NewtonAdaptivePublication.Small]
example : ¬Small 4 ⟨0,0⟩ := by norm_num [NewtonAdaptivePublication.Small]

-- Two independent height-limited fits may be tried before the plain
-- fallback. No sequence of same-coordinate retries can cycle.
example (n : ℕ) : Chain n .mapped n .complete 6 :=
  .next (.restore n true) (.next (.rebuildAfter n) (.next (.restoreFresh n)
    (.next (.fallback n (by decide)) (.next (.check n (by decide))
      (.next (.publish n) (.stop n .complete))))))
example (n len : ℕ) (w : Chain n .mapped n .mapped len) : len = 0 := by
  have h := attempts w
  omega

-- With a squared entrance twenty bits below the domain scale,
-- a cubic suffices for a sixty-bit tail when M ≤ 2^20.
example {M ρ : ℝ} (bound : M ≤ (2:ℝ)^(20:ℤ))
    (ratio : 0 ≤ ρ ∧ ρ ≤ (2:ℝ)^(-(20:ℤ))) :
    M * ρ^(3+1:ℕ) ≤ (2:ℝ)^(-(60:ℤ)) :=
  NewtonAdaptivePrecision.degree bound ratio (by decide)

-- A possible amplification of 200 bits and 8865 remaining steps
-- require fourteen bits for the step count. This is a sufficient
-- bound on the local charge, conditional on the measured gain.
example {g e : ℝ} (gain : 0 ≤ g ∧ g ≤ (2:ℝ)^(200:ℤ))
    (noise : e ≤ (2:ℝ)^((12:ℤ)-326)) :
    g*e ≤ (2:ℝ)^(-(100:ℤ)-14) :=
  NewtonAdaptivePrecision.sufficient_width gain.2 gain.1 noise (by decide)

-- Operation counts from the native regression scenarios. These check
-- the arithmetic of the schedules, not the machine's complex values.
example : 1684725 + 4604915 = 7 * 898520 ∧
    16044 * (trainProducts false 2 + trainProducts false 3 + trainProducts false 5)
      = 1508136 := by decide
example : 583752 + 514260 = 2 * 549006 ∧ 60 * 8571 = 514260 ∧
    8570 * trainProducts false 5 = 565620 := by decide
example : 1682551 + 1483381 = 7 * 452276 ∧
    33034 * (trainProducts false 3 + trainProducts false 4) +
    16522 * trainProducts false 4 + 4967 * trainProducts false 5 = 2838596 := by decide
-- A degree-four stream can also supply the first two requests.
-- Retaining the short degree-five pass gives a conservative comparison.
example : 33034 * trainProducts false 4 + 4967 * trainProducts false 5 = 1583114 ∧
    1583114 < 2838596 := by decide
example : fitsWork 33034 (rowPrice 4 - rowPrice 3) 16522 (rowPrice 4) := by
  unfold fitsWork
  decide
-- The degree-five request can also be deferred. The remaining
-- triangle supplies two shorter prefixes without another traversal.
example : 33034 * trainProducts false 4 = 1255292 ∧
    1255292 < 1583114 ∧
    1093836 + 216394 + 2*249429 = 4 * 452272 ∧
    1702393 + 1463539 = 7 * 452276 := by decide
example : [1,2,3,4,5].map (NewtonAdaptivePrecision.coefficientBits 5184) =
    [4352,3520,2688,1856,1024] := by decide
-- A length-138753 upgrade cannot pay for itself even if an entire
-- 452272-step traversal were still available at seven products per row.
example : ¬ fitsWork 138752 (rowPrice 5) 452272 7 := by
  unfold fitsWork
  decide
example : 4870 + 49767 + 16267 = 2 * 35452 ∧
    1057 * (trainProducts true 4 + trainProducts true 5) +
    8860 * trainProducts true 4 = 101937 := by decide

-- There are missing binary intervals, and the longer interval need
-- not be an integer multiple of the shorter one.
example : Levels 16384 [8861,1058] :=
  .cons (low := 8192) (by decide) (by decide) (by decide)
    (.cons (low := 1024) (by decide) (by decide) (by decide) (.nil _))

#print axioms NewtonAdaptiveTransport.Radii.refl
#print axioms NewtonAdaptiveTransport.Radii.Holds.widen
#print axioms NewtonAdaptiveTransport.Radii.Holds.transfer
#print axioms NewtonAdaptiveTransport.Radii.Holds.weighted
#print axioms NewtonAdaptiveTransport.unweight
#print axioms NewtonAdaptiveTransport.actual
#print axioms NewtonAdaptiveTransport.pair
#print axioms NewtonAdaptiveTransport.square_disk
#print axioms NewtonAdaptiveTransport.ordinary
#print axioms NewtonAdaptiveTransport.quotient
#print axioms NewtonAdaptiveTransport.stored
#print axioms NewtonAdaptiveTransport.head
#print axioms NewtonAdaptiveTransport.resume

#print axioms NewtonAdaptivePolynomial.scalar_mul
#print axioms NewtonAdaptivePolynomial.scalar_add
#print axioms NewtonAdaptivePolynomial.Term.eval_join
#print axioms NewtonAdaptivePolynomial.Term.degree_join
#print axioms NewtonAdaptivePolynomial.Term.mass_join
#print axioms NewtonAdaptivePolynomial.Term.mass_pos
#print axioms NewtonAdaptivePolynomial.mass_pos
#print axioms NewtonAdaptivePolynomial.val_cross
#print axioms NewtonAdaptivePolynomial.mass_cross
#print axioms NewtonAdaptivePolynomial.cut_cross
#print axioms NewtonAdaptivePolynomial.power
#print axioms NewtonAdaptivePolynomial.monomial
#print axioms NewtonAdaptivePolynomial.truncation
#print axioms NewtonAdaptivePolynomial.train_eq
#print axioms NewtonAdaptivePolynomial.stream_state
#print axioms NewtonAdaptivePolynomial.shared_prefix
#print axioms NewtonAdaptivePolynomial.same_rows
#print axioms NewtonAdaptivePolynomial.scatter_hit
#print axioms NewtonAdaptivePolynomial.parallel_rows
#print axioms NewtonAdaptivePolynomial.mass_bound
#print axioms NewtonAdaptivePolynomial.identity
#print axioms NewtonAdaptivePolynomial.skipped
#print axioms NewtonAdaptivePolynomial.shared_skipped

#print axioms NewtonAdaptiveTable.difference
#print axioms NewtonAdaptiveTable.fold
#print axioms NewtonAdaptiveTable.channel
#print axioms NewtonAdaptiveTable.Triangular.solve
#print axioms NewtonAdaptiveTable.Diagonal.distinct
#print axioms NewtonAdaptiveTable.Diagonal.correct

#print axioms NewtonAdaptiveAxes.mixed_term
#print axioms NewtonAdaptiveAxes.mixed
#print axioms NewtonAdaptiveAxes.no_constant
#print axioms NewtonAdaptiveAxes.entrance
#print axioms NewtonAdaptiveAxes.predict_add
#print axioms NewtonAdaptiveAxes.constant
#print axioms NewtonAdaptiveAxes.origin
#print axioms NewtonAdaptiveAxes.predict_term
#print axioms NewtonAdaptiveAxes.predict_triangle
#print axioms NewtonAdaptiveAxes.shift
#print axioms NewtonAdaptiveAxes.power_z
#print axioms NewtonAdaptiveAxes.axis_z
#print axioms NewtonAdaptiveAxes.separate

#print axioms NewtonAdaptivePath.magnitude_pos
#print axioms NewtonAdaptivePath.tube
#print axioms NewtonAdaptivePath.gain_eq
#print axioms NewtonAdaptivePath.label
#print axioms NewtonAdaptivePath.entrance
#print axioms NewtonAdaptivePath.Trained.sound
#print axioms NewtonAdaptivePath.EntranceFit.sound
#print axioms NewtonAdaptivePath.half_bound
#print axioms NewtonAdaptivePath.Interpolated.sound
#print axioms NewtonAdaptivePath.fresh
#print axioms NewtonAdaptivePath.Path.sharedJump
#print axioms NewtonAdaptivePath.Path.sound
#print axioms NewtonAdaptivePath.Path.account
#print axioms NewtonAdaptivePath.Path.restart

#print axioms NewtonAdaptivePrecision.difference
#print axioms NewtonAdaptivePrecision.extend
#print axioms NewtonAdaptivePrecision.envelope_ge
#print axioms NewtonAdaptivePrecision.observation
#print axioms NewtonAdaptivePrecision.price
#print axioms NewtonAdaptivePrecision.positive
#print axioms NewtonAdaptivePrecision.Stretch.input
#print axioms NewtonAdaptivePrecision.Stretch.attach
#print axioms NewtonAdaptivePrecision.sufficient_width
#print axioms NewtonAdaptivePrecision.continuation
#print axioms NewtonAdaptivePrecision.rates
#print axioms NewtonAdaptivePrecision.split_rates
#print axioms NewtonAdaptivePrecision.coefficient_grid
#print axioms NewtonAdaptivePrecision.coefficient_price
#print axioms NewtonAdaptivePrecision.no_curvature
#print axioms NewtonAdaptivePrecision.degree

#print axioms NewtonAdaptiveCorrection.divisor
#print axioms NewtonAdaptiveCorrection.halley_margin
#print axioms NewtonAdaptiveCorrection.Delivered.sound
#print axioms NewtonAdaptiveCorrection.allowance
#print axioms NewtonAdaptiveCorrection.bridge
#print axioms NewtonAdaptiveCorrection.advance

#print axioms NewtonAdaptivePublication.divisors
#print axioms NewtonAdaptivePublication.Scan.same
#print axioms NewtonAdaptivePublication.Scan.coverage
#print axioms NewtonAdaptivePublication.CpuRow.scheduled_eq
#print axioms NewtonAdaptivePublication.cpu_resume
#print axioms NewtonAdaptivePublication.Scan.cpu_serial
#print axioms NewtonAdaptivePublication.Published.numerical
#print axioms NewtonAdaptivePublication.Local.path
#print axioms NewtonAdaptivePublication.small_value
#print axioms NewtonAdaptivePublication.Published.residual
#print axioms NewtonAdaptivePublication.Published.isolated

#print axioms NewtonAdaptiveWork.decreases
#print axioms NewtonAdaptiveWork.attempts
#print axioms NewtonAdaptiveWork.bounded
#print axioms NewtonAdaptiveWork.publication_gate
#print axioms NewtonAdaptiveWork.accounting
#print axioms NewtonAdaptiveWork.scans
#print axioms NewtonAdaptiveWork.break_even
#print axioms NewtonAdaptiveWork.archive
#print axioms NewtonAdaptiveWork.cheaper
#print axioms NewtonAdaptiveWork.row_prices
#print axioms NewtonAdaptiveWork.job_prices
#print axioms NewtonAdaptiveWork.Assigned.gap
#print axioms NewtonAdaptiveWork.Assigned.peak
#print axioms NewtonAdaptiveWork.fitsWork_iff
#print axioms NewtonAdaptiveWork.promotion
#print axioms NewtonAdaptiveWork.shared_saves
#print axioms NewtonAdaptiveWork.demand
#print axioms NewtonAdaptiveWork.Levels.sum
#print axioms NewtonAdaptiveWork.Levels.total
#print axioms NewtonAdaptiveWork.sub_cost
#print axioms NewtonAdaptiveWork.Fits.limit
#print axioms NewtonAdaptiveWork.Levels.training
#print axioms NewtonAdaptiveWork.Fits.promoted_limit
#print axioms NewtonAdaptiveWork.Levels.promoted_training

#print axioms NewtonAdaptiveSolver.top_ok
#print axioms NewtonAdaptiveSolver.bottom_ok
#print axioms NewtonAdaptiveSolver.update
#print axioms NewtonAdaptiveSolver.Run.contract
#print axioms NewtonAdaptiveSolver.end_to_end

end FractalSharkProofs.ReferenceOrbit
