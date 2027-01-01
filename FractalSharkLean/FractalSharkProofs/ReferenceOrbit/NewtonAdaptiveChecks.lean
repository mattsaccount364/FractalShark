module

import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveSolver
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePrecision
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveMajorant
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveHostFit
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePieces
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveReplay
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveFitExecution
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveReduction
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveValidation
import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveRounds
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

-- Counts with no independent scan. The two View 5 candidates have
-- distinct periods. In the first all of the work remains ordinary.
-- The View 28 click likewise differs from the controlled center.
example : 48135 = 3 * 16045 ∧ 165455 + 10 * 16045 = 3 * 108635 ∧
    16045 + 279 * 16045 = 5 * 898520 ∧ 16045 + 335 * 16045 = 3 * 1797040 ∧
    276289 + 349288 + 2088079 = 6 * 452276 ∧
    237 + 2435 + 13141 + 19639 = 35452 := by decide

-- Example prices in limb pairs. A mixed degree-four fit through 1058
-- can keep its 12-limb grid for the suffix to 1901 even if the new
-- request proposed only ten limbs. There are 843 extra rows, and
-- extra composition and transfer work must fit the resulting credit.
example (extra : ℕ) : 29548800 + extra < 36958464 ↔ extra < 7409664 := by
  have first : GridCharges 12 108 1058 16438464 16438464 0 :=
    .first (r := 108) (by decide)
  have extend : GridCharges 12 108 1901 29548800 36958464 7409664 :=
    .extend (v := 10) (r := 108) first (by decide) (by decide) (by decide)
      (by decide) (by unfold fitsWork; decide)
  exact extend.break_even (by decide) extra

-- Guarded schedules from the native regression scenarios. These check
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
example : [1,2,3,4,5].map (fun i => NewtonAdaptivePrecision.coefficientBits 5184 5 i) =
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

-- The 52,859-step fit in the saved period-452276 case used 64 anchors
-- and the 1661-step fit could use the scalar tape without more squares.
example : 52794 + 64 = 52859 - 1 ∧ 1661 - 1 ≤ 52859 - 1 ∧
    325574 + 847732 + 2444902 = 8 * 452276 := by decide

-- A degree-seven mixed fit has 35 nonconstant monomials. The View 28
-- controlled probe skips more steps than the single mixed fit and
-- its joins require complex products. The units have different costs.
example : NewtonAdaptive.Device.start 7 + 7 + 1 = 35 ∧
    16044 * trainProducts false 7 + 255 * joinProducts false 7 < 279 * 16045 := by decide
example : [1,2,3,4,5,6,7].map (fun i => NewtonAdaptivePrecision.coefficientBits 512 7 i) =
    [512,512,512,512,512,512,512] := by decide

#print axioms NewtonAdaptive.Device.budget
#print axioms NewtonAdaptive.Device.entrance_budget
#print axioms NewtonAdaptive.Device.shape_budget
#print axioms NewtonAdaptive.Reduction.read_column
#print axioms NewtonAdaptive.Reduction.copied_exact
#print axioms NewtonAdaptive.Reduction.horner_column
#print axioms NewtonAdaptive.Reduction.selected
#print axioms NewtonAdaptive.Reduction.dot_paid
#print axioms NewtonAdaptive.Reduction.plan_diagonal
#print axioms NewtonAdaptive.Reduction.stage
#print axioms NewtonAdaptive.Reduction.reduction
#print axioms NewtonAdaptive.Reduction.owner
#print axioms NewtonAdaptive.Reduction.commute
#print axioms NewtonAdaptive.Reduction.phase
#print axioms NewtonAdaptive.Reduction.uniform
#print axioms NewtonAdaptive.Reduction.gather_eq
#print axioms NewtonAdaptive.Reduction.protected_join
#print axioms NewtonAdaptive.Reduction.diagonal
#print axioms NewtonAdaptive.Reduction.roll_sum
#print axioms NewtonAdaptive.Reduction.useful_merge
#print axioms NewtonAdaptive.Device.triangle
#print axioms NewtonAdaptive.Device.representative_exact
#print axioms NewtonAdaptive.Device.impulse_value
#print axioms NewtonAdaptive.Device.impulse_column
#print axioms NewtonAdaptive.Device.unit_exact
#print axioms NewtonAdaptive.Device.accumulate_exact
#print axioms NewtonAdaptive.Device.row
#print axioms NewtonAdaptive.Device.quotient
#print axioms NewtonAdaptive.Device.writer
#print axioms NewtonAdaptive.Device.disjoint
#print axioms NewtonAdaptive.Device.normalize
#print axioms NewtonAdaptive.Device.sign_magnitude
#print axioms NewtonAdaptive.Device.unpack_folds
#print axioms NewtonAdaptive.Device.unpack_error

#print axioms NewtonAdaptive.Majorant.Paid.cell
#print axioms NewtonAdaptive.Majorant.Paid.mul
#print axioms NewtonAdaptive.Majorant.folding
#print axioms NewtonAdaptive.Majorant.square_error
#print axioms NewtonAdaptive.Majorant.row_paid
#print axioms NewtonAdaptive.Majorant.slots
#print axioms NewtonAdaptive.HostFit.plus
#print axioms NewtonAdaptive.HostFit.minus
#print axioms NewtonAdaptive.HostFit.times
#print axioms NewtonAdaptive.HostFit.grid
#print axioms NewtonAdaptive.HostFit.gauss
#print axioms NewtonAdaptive.HostFit.square
#print axioms NewtonAdaptive.HostFit.complex_sum
#print axioms NewtonAdaptive.HostFit.bilinear
#print axioms NewtonAdaptive.HostFit.leading
#print axioms NewtonAdaptive.HostFit.Fold.price
#print axioms NewtonAdaptive.HostFit.term_count
#print axioms NewtonAdaptive.HostFit.diagonal
#print axioms NewtonAdaptive.HostFit.absolute
#print axioms NewtonAdaptive.HostFit.terms_le
#print axioms NewtonAdaptive.HostFit.host_row

#print axioms NewtonAdaptivePieces.Model.join
#print axioms NewtonAdaptivePieces.Pieces.model
#print axioms NewtonAdaptivePieces.regroup
#print axioms NewtonAdaptivePieces.same_train
#print axioms NewtonAdaptivePieces.trained
#print axioms NewtonAdaptivePieces.entrance

#print axioms NewtonAdaptiveReplay.anchor
#print axioms NewtonAdaptiveReplay.replay
#print axioms NewtonAdaptiveReplay.floor_safe
#print axioms NewtonAdaptiveReplay.tape
#print axioms NewtonAdaptiveReplay.suffix
#print axioms NewtonAdaptiveReplay.cut_saved
#print axioms NewtonAdaptiveReplay.cut_index
#print axioms NewtonAdaptiveReplay.cut_exact
#print axioms NewtonAdaptiveReplay.cut_work
#print axioms NewtonAdaptiveReplay.cut_span
#print axioms NewtonAdaptiveReplay.cut_pair
#print axioms NewtonAdaptiveReplay.window_handoff
#print axioms NewtonAdaptiveReplay.stream_order
#print axioms NewtonAdaptiveReplay.window_size
#print axioms NewtonAdaptiveReplay.split
#print axioms NewtonAdaptiveReplay.Journal.envelope
#print axioms NewtonAdaptiveReplay.Journal.domain
#print axioms NewtonAdaptiveReplay.forecast
#print axioms NewtonAdaptiveReplay.first_bid
#print axioms NewtonAdaptiveReplay.firstGoal_bounds
#print axioms NewtonAdaptiveReplay.training_floor
#print axioms NewtonAdaptiveReplay.training_bounds
#print axioms NewtonAdaptiveReplay.seed_bounds
#print axioms NewtonAdaptiveReplay.bare_seed
#print axioms NewtonAdaptiveReplay.half_slope
#print axioms NewtonAdaptiveReplay.constant_screen
#print axioms NewtonAdaptiveReplay.outside_half
#print axioms NewtonAdaptiveReplay.node_factor
#print axioms NewtonAdaptiveReplay.table_screen
#print axioms NewtonAdaptiveReplay.value_factor
#print axioms NewtonAdaptiveReplay.value_node_factor
#print axioms NewtonAdaptiveReplay.value_screen
-- View 12 after LA search. The same requested root width is kept
-- for the independent full scan, regardless of the first bid.
example : NewtonAdaptiveReplay.trainingGoal 43776 43587 43331 (some (-1353)) = 23083 := by decide
example : NewtonAdaptiveReplay.trainingGoal 43776 43587 43331 none = 43587 := by decide
example : NewtonAdaptiveReplay.trainingGoal 5184 5010 4754 (some (-88)) = 5010 := by decide

-- Saved View 36 seed without a search observation. The bid never
-- certifies a smaller period or reduces the final validation width.
example : NewtonAdaptiveReplay.seedGoal 87104 86960 86704 30283355 none = 43416 := by decide
example : NewtonAdaptiveReplay.seedGoal 87104 86960 86704 63 none = 86960 := by decide
example : NewtonAdaptiveReplay.seedGoal 87104 86960 86704 30283355 (some (-72)) = 43488 := by decide
#print axioms NewtonAdaptiveReplay.capped
#print axioms NewtonAdaptiveReplay.no_underbid
#print axioms NewtonAdaptiveReplay.transform_drop
#print axioms NewtonAdaptive.FitExecution.start
#print axioms NewtonAdaptive.FitExecution.advance
#print axioms NewtonAdaptive.FitExecution.piece
#print axioms NewtonAdaptive.FitExecution.Stages.valid
#print axioms NewtonAdaptive.FitExecution.horner_join
#print axioms NewtonAdaptive.FitExecution.translated

#print axioms NewtonAdaptiveWork.Families.total
#print axioms NewtonAdaptiveWork.measured_break_even
#print axioms NewtonAdaptiveWork.bounded_break_even
#print axioms NewtonAdaptiveWork.capacity_mono
#print axioms NewtonAdaptiveWork.slot_price
#print axioms NewtonAdaptiveWork.Packed.before
#print axioms NewtonAdaptiveWork.Packed.total
#print axioms NewtonAdaptiveWork.deferred_summary
#print axioms NewtonAdaptiveWork.Packed.replay
#print axioms NewtonAdaptiveWork.distinct_slots
#print axioms NewtonAdaptiveWork.join_prices
#print axioms NewtonAdaptiveWork.Partition.work
#print axioms NewtonAdaptiveWork.Partition.linear
#print axioms NewtonAdaptiveWork.anchor_saving
#print axioms NewtonAdaptiveWork.two_pass
#print axioms NewtonAdaptiveWork.parallel_budget
#print axioms NewtonAdaptiveWork.translated_budget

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
#print axioms NewtonAdaptiveTable.Diagonal.factor
#print axioms NewtonAdaptiveTable.Prepared.evaluate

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
#print axioms NewtonAdaptivePath.part_label
#print axioms NewtonAdaptivePath.reweight_label
#print axioms NewtonAdaptivePath.Path.reweightedJump
#print axioms NewtonAdaptivePath.part_collision
#print axioms NewtonAdaptivePath.part_remainder
#print axioms NewtonAdaptive.Device.entrance_launch
#print axioms NewtonAdaptive.Device.reciprocal_fits
#print axioms NewtonAdaptivePath.partProduct_append
#print axioms NewtonAdaptivePath.extension_gain
#print axioms NewtonAdaptivePath.Interpolated.sound
#print axioms NewtonAdaptivePath.Path.extendedTableJump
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
#print axioms NewtonAdaptiveRounds.HostProduct.price
#print axioms NewtonAdaptiveRounds.HostAxis.price
#print axioms NewtonAdaptiveRounds.host_slope
#print axioms NewtonAdaptiveRounds.host_scale
#print axioms NewtonAdaptiveRounds.slope_bill
#print axioms NewtonAdaptiveRounds.host_charge
#print axioms NewtonAdaptiveRounds.of_product
#print axioms NewtonAdaptiveRounds.SlopeRow.charged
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
#print axioms NewtonAdaptiveWork.Fits.promoted
#print axioms NewtonAdaptiveWork.Levels.promoted_training

#print axioms NewtonAdaptiveSolver.top_ok
#print axioms NewtonAdaptiveSolver.bottom_ok
#print axioms NewtonAdaptiveSolver.update
#print axioms NewtonAdaptiveSolver.Run.contract
#print axioms NewtonAdaptiveSolver.end_to_end

#print axioms NewtonAdaptiveValidation.Budget.positive
#print axioms NewtonAdaptiveValidation.Response.shift
#print axioms NewtonAdaptiveValidation.Budget.response
#print axioms NewtonAdaptiveValidation.Budget.disk
#print axioms NewtonAdaptiveValidation.Budget.accept
#print axioms NewtonAdaptiveValidation.Located.isolated
#print axioms NewtonAdaptiveValidation.Located.common
#print axioms NewtonAdaptiveValidation.rejects_earlier
#print axioms NewtonAdaptiveValidation.head_gap
#print axioms NewtonAdaptiveValidation.translated_gap
#print axioms NewtonAdaptiveValidation.interior
#print axioms NewtonAdaptiveValidation.Enclosure.transfer
#print axioms NewtonAdaptiveValidation.Entrance.follow
#print axioms NewtonAdaptiveValidation.Entrance.last
#print axioms NewtonAdaptiveValidation.Covered.budget
#print axioms NewtonAdaptiveValidation.Covered.publish
#print axioms NewtonAdaptiveValidation.Validated.sign
#print axioms NewtonAdaptiveValidation.Validated.scan
#print axioms NewtonAdaptiveValidation.begin_block
#print axioms NewtonAdaptiveValidation.append_block
#print axioms NewtonAdaptiveValidation.use_block
#print axioms NewtonAdaptiveValidation.stored
#print axioms NewtonAdaptiveValidation.rounded_end
#print axioms NewtonAdaptiveValidation.Bounded.sound
#print axioms NewtonAdaptiveValidation.Bounded.manual
#print axioms NewtonAdaptiveValidation.omit_curvature
#print axioms NewtonAdaptiveValidation.same_scan
#print axioms NewtonAdaptiveValidation.end_to_end
#print axioms NewtonAdaptiveValidation.auto
#print axioms NewtonAdaptiveValidation.st
#print axioms NewtonAdaptiveValidation.mt
#print axioms NewtonAdaptiveValidation.direct
#print axioms NewtonAdaptiveValidation.ntt

#print axioms NewtonAdaptiveRounds.transport
#print axioms NewtonAdaptiveRounds.norm

#print axioms NewtonAdaptivePieces.checkpoint
#print axioms NewtonAdaptivePieces.Checkpoint.extend
#print axioms NewtonAdaptivePieces.Checkpoint.same
#print axioms NewtonAdaptivePieces.Checkpoint.trained
#print axioms NewtonAdaptivePieces.Checkpoint.entrance

#print axioms NewtonAdaptiveWork.extend_grid
#print axioms NewtonAdaptiveWork.Extensions.single_pass
#print axioms NewtonAdaptiveWork.GridCharges.account
#print axioms NewtonAdaptiveWork.GridCharges.break_even

#print axioms NewtonAdaptiveReplay.Received.prefix
#print axioms NewtonAdaptiveReplay.Received.drain
#print axioms NewtonAdaptiveReplay.Received.failed

#print axioms NewtonAdaptivePrecision.split_price
#print axioms NewtonAdaptivePrecision.tail_price
#print axioms NewtonAdaptivePrecision.jump_horizon
#print axioms NewtonAdaptivePrecision.affordable_iff
#print axioms NewtonAdaptivePrecision.entrance_response
#print axioms NewtonAdaptivePrecision.predict_chain

end FractalSharkProofs.ReferenceOrbit
