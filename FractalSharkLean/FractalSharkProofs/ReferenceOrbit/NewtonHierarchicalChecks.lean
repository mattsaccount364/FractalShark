module

import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalSolver
import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPrecision
import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalMajorant
import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalHostFit
import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPieces
import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalReplay
import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalFitExecution
import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalReduction
import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalValidation
import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalRounds
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit

open FeatureEndpoint NewtonHierarchicalPublication NewtonHierarchicalWork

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
example : Small 4 ⟨1,256⟩ := by norm_num [NewtonHierarchicalPublication.Small]
example : ¬Small 4 ⟨0,0⟩ := by norm_num [NewtonHierarchicalPublication.Small]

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
  NewtonHierarchicalPrecision.degree bound ratio (by decide)

-- A possible amplification of 200 bits and 8865 remaining steps
-- require fourteen bits for the step count. This is a sufficient
-- bound on the local charge, conditional on the measured gain.
example {g e : ℝ} (gain : 0 ≤ g ∧ g ≤ (2:ℝ)^(200:ℤ))
    (noise : e ≤ (2:ℝ)^((12:ℤ)-326)) :
    g*e ≤ (2:ℝ)^(-(100:ℤ)-14) :=
  NewtonHierarchicalPrecision.sufficient_width gain.2 gain.1 noise (by decide)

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
example : [1,2,3,4,5].map (fun i => NewtonHierarchicalPrecision.coefficientBits 5184 5 i) =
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
example : NewtonHierarchical.Device.start 7 + 7 + 1 = 35 ∧
    16044 * trainProducts false 7 + 255 * joinProducts false 7 < 279 * 16045 := by decide
example : [1,2,3,4,5,6,7].map (fun i => NewtonHierarchicalPrecision.coefficientBits 512 7 i) =
    [512,512,512,512,512,512,512] := by decide

#print axioms NewtonHierarchical.Device.budget
#print axioms NewtonHierarchical.Device.entrance_budget
#print axioms NewtonHierarchical.Device.shape_budget
#print axioms NewtonHierarchical.Reduction.read_column
#print axioms NewtonHierarchical.Reduction.copied_exact
#print axioms NewtonHierarchical.Reduction.horner_column
#print axioms NewtonHierarchical.Reduction.selected
#print axioms NewtonHierarchical.Reduction.dot_paid
#print axioms NewtonHierarchical.Reduction.plan_diagonal
#print axioms NewtonHierarchical.Reduction.stage
#print axioms NewtonHierarchical.Reduction.reduction
#print axioms NewtonHierarchical.Reduction.owner
#print axioms NewtonHierarchical.Reduction.commute
#print axioms NewtonHierarchical.Reduction.phase
#print axioms NewtonHierarchical.Reduction.uniform
#print axioms NewtonHierarchical.Reduction.gather_eq
#print axioms NewtonHierarchical.Reduction.protected_join
#print axioms NewtonHierarchical.Reduction.diagonal
#print axioms NewtonHierarchical.Reduction.roll_sum
#print axioms NewtonHierarchical.Reduction.useful_merge
#print axioms NewtonHierarchical.Device.triangle
#print axioms NewtonHierarchical.Device.representative_exact
#print axioms NewtonHierarchical.Device.impulse_value
#print axioms NewtonHierarchical.Device.impulse_column
#print axioms NewtonHierarchical.Device.unit_exact
#print axioms NewtonHierarchical.Device.accumulate_exact
#print axioms NewtonHierarchical.Device.row
#print axioms NewtonHierarchical.Device.quotient
#print axioms NewtonHierarchical.Device.writer
#print axioms NewtonHierarchical.Device.disjoint
#print axioms NewtonHierarchical.Device.normalize
#print axioms NewtonHierarchical.Device.sign_magnitude
#print axioms NewtonHierarchical.Device.unpack_folds
#print axioms NewtonHierarchical.Device.unpack_error

#print axioms NewtonHierarchical.Majorant.Paid.cell
#print axioms NewtonHierarchical.Majorant.Paid.mul
#print axioms NewtonHierarchical.Majorant.folding
#print axioms NewtonHierarchical.Majorant.square_error
#print axioms NewtonHierarchical.Majorant.row_paid
#print axioms NewtonHierarchical.Majorant.slots
#print axioms NewtonHierarchical.HostFit.plus
#print axioms NewtonHierarchical.HostFit.minus
#print axioms NewtonHierarchical.HostFit.times
#print axioms NewtonHierarchical.HostFit.grid
#print axioms NewtonHierarchical.HostFit.gauss
#print axioms NewtonHierarchical.HostFit.square
#print axioms NewtonHierarchical.HostFit.complex_sum
#print axioms NewtonHierarchical.HostFit.bilinear
#print axioms NewtonHierarchical.HostFit.leading
#print axioms NewtonHierarchical.HostFit.Fold.price
#print axioms NewtonHierarchical.HostFit.term_count
#print axioms NewtonHierarchical.HostFit.diagonal
#print axioms NewtonHierarchical.HostFit.absolute
#print axioms NewtonHierarchical.HostFit.terms_le
#print axioms NewtonHierarchical.HostFit.host_row

#print axioms NewtonHierarchicalPieces.Model.join
#print axioms NewtonHierarchicalPieces.Pieces.model
#print axioms NewtonHierarchicalPieces.regroup
#print axioms NewtonHierarchicalPieces.same_train
#print axioms NewtonHierarchicalPieces.trained
#print axioms NewtonHierarchicalPieces.entrance

#print axioms NewtonHierarchicalReplay.anchor
#print axioms NewtonHierarchicalReplay.replay
#print axioms NewtonHierarchicalReplay.floor_safe
#print axioms NewtonHierarchicalReplay.tape
#print axioms NewtonHierarchicalReplay.suffix
#print axioms NewtonHierarchicalReplay.cut_saved
#print axioms NewtonHierarchicalReplay.cut_index
#print axioms NewtonHierarchicalReplay.cut_exact
#print axioms NewtonHierarchicalReplay.cut_work
#print axioms NewtonHierarchicalReplay.cut_span
#print axioms NewtonHierarchicalReplay.cut_pair
#print axioms NewtonHierarchicalReplay.window_handoff
#print axioms NewtonHierarchicalReplay.stream_order
#print axioms NewtonHierarchicalReplay.window_size
#print axioms NewtonHierarchicalReplay.split
#print axioms NewtonHierarchicalReplay.Journal.envelope
#print axioms NewtonHierarchicalReplay.Journal.domain
#print axioms NewtonHierarchicalReplay.forecast
#print axioms NewtonHierarchicalReplay.first_bid
#print axioms NewtonHierarchicalReplay.firstGoal_bounds
#print axioms NewtonHierarchicalReplay.training_floor
#print axioms NewtonHierarchicalReplay.training_bounds
#print axioms NewtonHierarchicalReplay.seed_bounds
#print axioms NewtonHierarchicalReplay.bare_seed
#print axioms NewtonHierarchicalReplay.half_slope
#print axioms NewtonHierarchicalReplay.constant_screen
#print axioms NewtonHierarchicalReplay.outside_half
#print axioms NewtonHierarchicalReplay.node_factor
#print axioms NewtonHierarchicalReplay.table_screen
#print axioms NewtonHierarchicalReplay.value_factor
#print axioms NewtonHierarchicalReplay.value_node_factor
#print axioms NewtonHierarchicalReplay.value_screen
-- View 12 after LA search. The same requested root width is kept
-- for the independent full scan, regardless of the first bid.
example : NewtonHierarchicalReplay.trainingGoal 43776 43587 43331 (some (-1353)) = 23083 := by decide
example : NewtonHierarchicalReplay.trainingGoal 43776 43587 43331 none = 43587 := by decide
example : NewtonHierarchicalReplay.trainingGoal 5184 5010 4754 (some (-88)) = 5010 := by decide

-- Saved View 36 seed without a search observation. The bid never
-- certifies a smaller period or reduces the final validation width.
example : NewtonHierarchicalReplay.seedGoal 87104 86960 86704 30283355 none = 43416 := by decide
example : NewtonHierarchicalReplay.seedGoal 87104 86960 86704 63 none = 86960 := by decide
example : NewtonHierarchicalReplay.seedGoal 87104 86960 86704 30283355 (some (-72)) = 43488 := by decide
#print axioms NewtonHierarchicalReplay.capped
#print axioms NewtonHierarchicalReplay.no_underbid
#print axioms NewtonHierarchicalReplay.transform_drop
#print axioms NewtonHierarchical.FitExecution.start
#print axioms NewtonHierarchical.FitExecution.advance
#print axioms NewtonHierarchical.FitExecution.piece
#print axioms NewtonHierarchical.FitExecution.Stages.valid
#print axioms NewtonHierarchical.FitExecution.horner_join
#print axioms NewtonHierarchical.FitExecution.translated

#print axioms NewtonHierarchicalWork.Families.total
#print axioms NewtonHierarchicalWork.measured_break_even
#print axioms NewtonHierarchicalWork.bounded_break_even
#print axioms NewtonHierarchicalWork.capacity_mono
#print axioms NewtonHierarchicalWork.slot_price
#print axioms NewtonHierarchicalWork.Packed.before
#print axioms NewtonHierarchicalWork.Packed.total
#print axioms NewtonHierarchicalWork.deferred_summary
#print axioms NewtonHierarchicalWork.Packed.replay
#print axioms NewtonHierarchicalWork.distinct_slots
#print axioms NewtonHierarchicalWork.join_prices
#print axioms NewtonHierarchicalWork.Partition.work
#print axioms NewtonHierarchicalWork.Partition.linear
#print axioms NewtonHierarchicalWork.anchor_saving
#print axioms NewtonHierarchicalWork.two_pass
#print axioms NewtonHierarchicalWork.parallel_budget
#print axioms NewtonHierarchicalWork.translated_budget

#print axioms NewtonHierarchicalTransport.Radii.refl
#print axioms NewtonHierarchicalTransport.Radii.Holds.widen
#print axioms NewtonHierarchicalTransport.Radii.Holds.transfer
#print axioms NewtonHierarchicalTransport.Radii.Holds.weighted
#print axioms NewtonHierarchicalTransport.unweight
#print axioms NewtonHierarchicalTransport.actual
#print axioms NewtonHierarchicalTransport.pair
#print axioms NewtonHierarchicalTransport.square_disk
#print axioms NewtonHierarchicalTransport.ordinary
#print axioms NewtonHierarchicalTransport.quotient
#print axioms NewtonHierarchicalTransport.stored
#print axioms NewtonHierarchicalTransport.head
#print axioms NewtonHierarchicalTransport.resume

#print axioms NewtonHierarchicalPolynomial.scalar_mul
#print axioms NewtonHierarchicalPolynomial.scalar_add
#print axioms NewtonHierarchicalPolynomial.Term.eval_join
#print axioms NewtonHierarchicalPolynomial.Term.degree_join
#print axioms NewtonHierarchicalPolynomial.Term.mass_join
#print axioms NewtonHierarchicalPolynomial.Term.mass_pos
#print axioms NewtonHierarchicalPolynomial.mass_pos
#print axioms NewtonHierarchicalPolynomial.val_cross
#print axioms NewtonHierarchicalPolynomial.mass_cross
#print axioms NewtonHierarchicalPolynomial.cut_cross
#print axioms NewtonHierarchicalPolynomial.power
#print axioms NewtonHierarchicalPolynomial.monomial
#print axioms NewtonHierarchicalPolynomial.truncation
#print axioms NewtonHierarchicalPolynomial.train_eq
#print axioms NewtonHierarchicalPolynomial.stream_state
#print axioms NewtonHierarchicalPolynomial.shared_prefix
#print axioms NewtonHierarchicalPolynomial.same_rows
#print axioms NewtonHierarchicalPolynomial.scatter_hit
#print axioms NewtonHierarchicalPolynomial.parallel_rows
#print axioms NewtonHierarchicalPolynomial.mass_bound
#print axioms NewtonHierarchicalPolynomial.identity
#print axioms NewtonHierarchicalPolynomial.skipped
#print axioms NewtonHierarchicalPolynomial.shared_skipped

#print axioms NewtonHierarchicalTable.difference
#print axioms NewtonHierarchicalTable.fold
#print axioms NewtonHierarchicalTable.channel
#print axioms NewtonHierarchicalTable.Triangular.solve
#print axioms NewtonHierarchicalTable.Diagonal.distinct
#print axioms NewtonHierarchicalTable.Diagonal.correct
#print axioms NewtonHierarchicalTable.Diagonal.factor
#print axioms NewtonHierarchicalTable.Prepared.evaluate

#print axioms NewtonHierarchicalAxes.mixed_term
#print axioms NewtonHierarchicalAxes.mixed
#print axioms NewtonHierarchicalAxes.no_constant
#print axioms NewtonHierarchicalAxes.entrance
#print axioms NewtonHierarchicalAxes.predict_add
#print axioms NewtonHierarchicalAxes.constant
#print axioms NewtonHierarchicalAxes.origin
#print axioms NewtonHierarchicalAxes.predict_term
#print axioms NewtonHierarchicalAxes.predict_triangle
#print axioms NewtonHierarchicalAxes.shift
#print axioms NewtonHierarchicalAxes.power_z
#print axioms NewtonHierarchicalAxes.axis_z
#print axioms NewtonHierarchicalAxes.separate

#print axioms NewtonHierarchicalPath.magnitude_pos
#print axioms NewtonHierarchicalPath.tube
#print axioms NewtonHierarchicalPath.gain_eq
#print axioms NewtonHierarchicalPath.label
#print axioms NewtonHierarchicalPath.entrance
#print axioms NewtonHierarchicalPath.Trained.sound
#print axioms NewtonHierarchicalPath.EntranceFit.sound
#print axioms NewtonHierarchicalPath.half_bound
#print axioms NewtonHierarchicalPath.part_label
#print axioms NewtonHierarchicalPath.reweight_label
#print axioms NewtonHierarchicalPath.Path.reweightedJump
#print axioms NewtonHierarchicalPath.part_collision
#print axioms NewtonHierarchicalPath.part_remainder
#print axioms NewtonHierarchical.Device.entrance_launch
#print axioms NewtonHierarchical.Device.reciprocal_fits
#print axioms NewtonHierarchicalPath.partProduct_append
#print axioms NewtonHierarchicalPath.extension_gain
#print axioms NewtonHierarchicalPath.Interpolated.sound
#print axioms NewtonHierarchicalPath.Path.extendedTableJump
#print axioms NewtonHierarchicalPath.fresh
#print axioms NewtonHierarchicalPath.Path.sharedJump
#print axioms NewtonHierarchicalPath.Path.sound
#print axioms NewtonHierarchicalPath.Path.account
#print axioms NewtonHierarchicalPath.Path.restart

#print axioms NewtonHierarchicalPrecision.difference
#print axioms NewtonHierarchicalPrecision.extend
#print axioms NewtonHierarchicalPrecision.envelope_ge
#print axioms NewtonHierarchicalPrecision.observation
#print axioms NewtonHierarchicalPrecision.price
#print axioms NewtonHierarchicalPrecision.positive
#print axioms NewtonHierarchicalPrecision.Stretch.input
#print axioms NewtonHierarchicalPrecision.Stretch.attach
#print axioms NewtonHierarchicalPrecision.sufficient_width
#print axioms NewtonHierarchicalRounds.HostProduct.price
#print axioms NewtonHierarchicalRounds.HostAxis.price
#print axioms NewtonHierarchicalRounds.host_slope
#print axioms NewtonHierarchicalRounds.host_scale
#print axioms NewtonHierarchicalRounds.slope_bill
#print axioms NewtonHierarchicalRounds.host_charge
#print axioms NewtonHierarchicalRounds.of_product
#print axioms NewtonHierarchicalRounds.SlopeRow.charged
#print axioms NewtonHierarchicalPrecision.continuation
#print axioms NewtonHierarchicalPrecision.rates
#print axioms NewtonHierarchicalPrecision.split_rates
#print axioms NewtonHierarchicalPrecision.coefficient_grid
#print axioms NewtonHierarchicalPrecision.coefficient_price
#print axioms NewtonHierarchicalPrecision.no_curvature
#print axioms NewtonHierarchicalPrecision.degree

#print axioms NewtonHierarchicalCorrection.divisor
#print axioms NewtonHierarchicalCorrection.halley_margin
#print axioms NewtonHierarchicalCorrection.Delivered.sound
#print axioms NewtonHierarchicalCorrection.allowance
#print axioms NewtonHierarchicalCorrection.bridge
#print axioms NewtonHierarchicalCorrection.advance

#print axioms NewtonHierarchicalPublication.divisors
#print axioms NewtonHierarchicalPublication.Scan.same
#print axioms NewtonHierarchicalPublication.Scan.coverage
#print axioms NewtonHierarchicalPublication.CpuRow.scheduled_eq
#print axioms NewtonHierarchicalPublication.cpu_resume
#print axioms NewtonHierarchicalPublication.Scan.cpu_serial
#print axioms NewtonHierarchicalPublication.Published.numerical
#print axioms NewtonHierarchicalPublication.Local.path
#print axioms NewtonHierarchicalPublication.small_value
#print axioms NewtonHierarchicalPublication.Published.residual
#print axioms NewtonHierarchicalPublication.Published.isolated

#print axioms NewtonHierarchicalWork.decreases
#print axioms NewtonHierarchicalWork.attempts
#print axioms NewtonHierarchicalWork.bounded
#print axioms NewtonHierarchicalWork.publication_gate
#print axioms NewtonHierarchicalWork.accounting
#print axioms NewtonHierarchicalWork.scans
#print axioms NewtonHierarchicalWork.break_even
#print axioms NewtonHierarchicalWork.archive
#print axioms NewtonHierarchicalWork.cheaper
#print axioms NewtonHierarchicalWork.row_prices
#print axioms NewtonHierarchicalWork.job_prices
#print axioms NewtonHierarchicalWork.Assigned.gap
#print axioms NewtonHierarchicalWork.Assigned.peak
#print axioms NewtonHierarchicalWork.fitsWork_iff
#print axioms NewtonHierarchicalWork.promotion
#print axioms NewtonHierarchicalWork.shared_saves
#print axioms NewtonHierarchicalWork.demand
#print axioms NewtonHierarchicalWork.Levels.sum
#print axioms NewtonHierarchicalWork.Levels.total
#print axioms NewtonHierarchicalWork.sub_cost
#print axioms NewtonHierarchicalWork.Fits.limit
#print axioms NewtonHierarchicalWork.Levels.training
#print axioms NewtonHierarchicalWork.Fits.promoted_limit
#print axioms NewtonHierarchicalWork.Fits.promoted
#print axioms NewtonHierarchicalWork.Levels.promoted_training

#print axioms NewtonHierarchicalSolver.top_ok
#print axioms NewtonHierarchicalSolver.bottom_ok
#print axioms NewtonHierarchicalSolver.update
#print axioms NewtonHierarchicalSolver.Run.contract
#print axioms NewtonHierarchicalSolver.end_to_end

#print axioms NewtonHierarchicalValidation.Budget.positive
#print axioms NewtonHierarchicalValidation.Response.shift
#print axioms NewtonHierarchicalValidation.Budget.response
#print axioms NewtonHierarchicalValidation.Budget.disk
#print axioms NewtonHierarchicalValidation.Budget.accept
#print axioms NewtonHierarchicalValidation.Located.isolated
#print axioms NewtonHierarchicalValidation.Located.common
#print axioms NewtonHierarchicalValidation.rejects_earlier
#print axioms NewtonHierarchicalValidation.head_gap
#print axioms NewtonHierarchicalValidation.translated_gap
#print axioms NewtonHierarchicalValidation.interior
#print axioms NewtonHierarchicalValidation.Enclosure.transfer
#print axioms NewtonHierarchicalValidation.Entrance.follow
#print axioms NewtonHierarchicalValidation.Entrance.last
#print axioms NewtonHierarchicalValidation.Covered.budget
#print axioms NewtonHierarchicalValidation.Covered.publish
#print axioms NewtonHierarchicalValidation.Validated.sign
#print axioms NewtonHierarchicalValidation.Validated.scan
#print axioms NewtonHierarchicalValidation.begin_block
#print axioms NewtonHierarchicalValidation.append_block
#print axioms NewtonHierarchicalValidation.use_block
#print axioms NewtonHierarchicalValidation.stored
#print axioms NewtonHierarchicalValidation.rounded_end
#print axioms NewtonHierarchicalValidation.Bounded.sound
#print axioms NewtonHierarchicalValidation.Bounded.manual
#print axioms NewtonHierarchicalValidation.omit_curvature
#print axioms NewtonHierarchicalValidation.same_scan
#print axioms NewtonHierarchicalValidation.end_to_end
#print axioms NewtonHierarchicalValidation.auto
#print axioms NewtonHierarchicalValidation.st
#print axioms NewtonHierarchicalValidation.mt
#print axioms NewtonHierarchicalValidation.direct
#print axioms NewtonHierarchicalValidation.ntt

#print axioms NewtonHierarchicalRounds.transport
#print axioms NewtonHierarchicalRounds.norm

#print axioms NewtonHierarchicalPieces.checkpoint
#print axioms NewtonHierarchicalPieces.Checkpoint.extend
#print axioms NewtonHierarchicalPieces.Checkpoint.same
#print axioms NewtonHierarchicalPieces.Checkpoint.trained
#print axioms NewtonHierarchicalPieces.Checkpoint.entrance

#print axioms NewtonHierarchicalWork.extend_grid
#print axioms NewtonHierarchicalWork.Extensions.single_pass
#print axioms NewtonHierarchicalWork.GridCharges.account
#print axioms NewtonHierarchicalWork.GridCharges.break_even

#print axioms NewtonHierarchicalReplay.Received.prefix
#print axioms NewtonHierarchicalReplay.Received.drain
#print axioms NewtonHierarchicalReplay.Received.failed

#print axioms NewtonHierarchicalPrecision.split_price
#print axioms NewtonHierarchicalPrecision.tail_price
#print axioms NewtonHierarchicalPrecision.jump_horizon
#print axioms NewtonHierarchicalPrecision.affordable_iff
#print axioms NewtonHierarchicalPrecision.entrance_response
#print axioms NewtonHierarchicalPrecision.predict_chain

end FractalSharkProofs.ReferenceOrbit
