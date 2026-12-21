module

import FractalSharkProofs.ReferenceOrbit.LAv3SavedGrid
import FractalSharkProofs.ReferenceOrbit.LAv3Attribution
import FractalSharkProofs.ReferenceOrbit.LAv3JetGuard
import FractalSharkProofs.ReferenceOrbit.LAv3JetRoute
import FractalSharkProofs.ReferenceOrbit.LAv3Leases
import FractalSharkProofs.ReferenceOrbit.LAv3HostCache
import FractalSharkProofs.ReferenceOrbit.LAv3PairOps
import FractalSharkProofs.ReferenceOrbit.LAv3ReuseBudget
import FractalSharkProofs.ReferenceOrbit.LAv3Rebuild
import FractalSharkProofs.ReferenceOrbit.LAv3ATContract
import FractalSharkProofs.ReferenceOrbit.LAv3ATLedger
import FractalSharkProofs.ReferenceOrbit.LAv3ATMetrics

namespace FractalSharkProofs.ReferenceOrbit.LAv3

/-! Closed dispatch, lifetime and pricing cases. The observed coordinates
are controls for attribution. Candidate decisions have no view selector. -/

example :
    Attribution.boundary ⟨2748668,2880000,1,2880000,2880000⟩ 2488535 = .transform ∧
    Attribution.boundary ⟨0,2880000,1,2880000,2880000⟩ 2488535 = .table ∧
    Attribution.boundary ⟨0,10,1,15,15⟩ 12 = .later ∧
    (Attribution.live ⟨0,10,9,10,10⟩ 10).cursor = 0 ∧
    (Attribution.live ⟨0,9,9,10,10⟩ 10).cursor = 9 := by decide +kernel

-- At p = 15 the bound on the omitted square just fits. A zero
-- denominator disables the relative shortcut for a nonzero correction.
example :
    JetRoute.small 15 24 1 1 1 = true ∧ JetRoute.small 14 24 1 1 1 = false ∧
    JetRoute.small 15 24 1 1 0 = false ∧ JetRoute.small 15 24 0 1 0 = true ∧
    JetRoute.ready ⟨8,4,2⟩ 12 9 4 = true ∧ JetRoute.ready ⟨8,4,2⟩ 12 8 4 = false ∧
    JetRoute.ready ⟨8,4,2⟩ 12 10 5 = false ∧
    (JetRoute.commit ⟨8,4,2⟩ 4 true).cursor = 0 ∧
    JetRoute.deadline 100 94 1 = some 1 ∧ JetRoute.deadline 100 96 1 = none := by
  decide +kernel

private def original : Reuse.Base := ⟨9,2048,10000,32,.double,true,0⟩
private def pairKey : Leases.Key :=
  ⟨⟨{original with conversion := .pair},some original⟩,⟨true,true,⟨-6,-3⟩,4,1/8⟩⟩
private def edit : Leases.Key :=
  {pairKey with config := {pairKey.config with shift := ⟨-5,-3⟩}}
private def firstLoad := Leases.run Leases.empty ⟨pairKey,.normal,.success⟩
private def firstBundle := Leases.Bundle.mk pairKey 1 1
private def secondLoad := Leases.run firstLoad ⟨edit,.normal,.success⟩

-- Table-only replacement retains the original and converted payloads.
-- A conversion of a different original cannot use the existing pair.
example :
    firstLoad.live = some firstBundle ∧
    secondLoad.live = some ⟨edit,1,2⟩ ∧
    Leases.upload firstLoad.device ⟨edit,1,2⟩ = .table ∧
    Leases.select firstLoad.live pairKey .all = .both ∧
    Leases.complete ⟨pairKey.bases.output,none⟩ = false ∧
    Leases.complete ⟨pairKey.bases.output,some {original with source := 10}⟩ = false ∧
    Leases.select firstLoad.live {pairKey with bases :=
      ⟨pairKey.bases.output,some {original with workingBits := 4096}⟩} .normal = .both := by
  decide +kernel

private def pinned := Leases.pin (Leases.pin firstLoad firstBundle) firstBundle
private def failed := Leases.run pinned ⟨edit,.normal,.transferFailure⟩
private def superseded := Leases.beginJob failed edit .normal
private def retired := Leases.evict superseded.1
private def oneReader := Leases.release retired firstBundle

-- A failed upload leaves the old generation visible. Eviction cancels
-- a late publication but cannot invalidate either outstanding reader.
example :
    failed.live = firstLoad.live ∧ failed.device = firstLoad.device ∧
    (Leases.finish retired superseded.2 .success).1 = retired ∧
    oneReader.pins = [firstBundle] ∧ (Leases.release oneReader firstBundle).pins = [] ∧
    (Leases.run failed ⟨edit,.normal,.success⟩).live = some ⟨edit,1,3⟩ := by decide +kernel

private def fees : ReuseBudget.Fees := ⟨20,50,10,15,2,3⟩
private def mix : ReuseBudget.Mix := ⟨2,1,1,0⟩

example :
    ReuseBudget.check pairKey edit ⟨⟨some (-5),some (-4)⟩,⟨none,none⟩⟩ = true ∧
    ReuseBudget.check pairKey edit ⟨⟨none,some (-5)⟩,⟨none,none⟩⟩ = false ∧
    ReuseBudget.old fees mix = 200 ∧
    ReuseBudget.new fees mix 1 1 52 = 190 ∧
    ReuseBudget.new fees mix 1 1 53 = 191 ∧
    ReuseBudget.peak 2 10 3 4 0 = 19 ∧ ReuseBudget.peak 2 10 3 4 10 = 29 := by
  decide +kernel

#print axioms SavedGrid.additive
#print axioms SavedGrid.distinct
#print axioms SavedGrid.interaction
#print axioms SavedGrid.corpus
#print axioms Attribution.cap_cursor
#print axioms Attribution.past_transform
#print axioms Attribution.past_table
#print axioms Attribution.cannot_recover
#print axioms Attribution.matches_iff
#print axioms Attribution.hidden
#print axioms Attribution.interaction
#print axioms Attribution.persists
#print axioms Attribution.coalesce
#print axioms Attribution.conversion_bounds
#print axioms Attribution.crossover
#print axioms Attribution.net_repairs
#print axioms Attribution.censored
#print axioms JetGuard.physical
#print axioms JetGuard.one
#print axioms JetGuard.chain
#print axioms JetGuard.coefficients
#print axioms JetGuard.remainder
#print axioms JetGuard.selected
#print axioms JetGuard.build_error
#print axioms JetGuard.drop_cost
#print axioms JetGuard.skip
#print axioms JetRoute.relative
#print axioms JetRoute.retry
#print axioms JetRoute.progress
#print axioms JetRoute.rebase
#print axioms JetRoute.robust
#print axioms JetRoute.reject
#print axioms JetRoute.aggregate
#print axioms JetRoute.break_even
#print axioms JetRoute.amortize
#print axioms JetRoute.leading
#print axioms JetRoute.magnitude
#print axioms JetRoute.lookup
#print axioms JetRoute.surcharge
#print axioms JetRoute.selector

example :
    (JetRoute.priced ⟨4,3,1,0,8⟩ 2 4).probes = 10 ∧
    (Jet.trim 8 (-1023)).natAbs = 1020 ∧ (Jet.trim 1 257).natAbs = 256 := by decide +kernel
#print axioms Leases.pair_source
#print axioms Leases.convert_change
#print axioms Leases.forced
#print axioms Leases.exact_hit
#print axioms Leases.selected_key
#print axioms Leases.fresh
#print axioms Leases.resident
#print axioms Leases.orbit_only
#print axioms Leases.late
#print axioms Leases.failed
#print axioms Leases.atomic
#print axioms Leases.after_evict
#print axioms Leases.refill
#print axioms Leases.generations
#print axioms Leases.semantics
#print axioms Leases.maintain
#print axioms Leases.stale
#print axioms Leases.readers
#print axioms Leases.duplicate
#print axioms Leases.drained
#print axioms ReuseBudget.compatible
#print axioms ReuseBudget.prefix_sound
#print axioms ReuseBudget.ledger
#print axioms ReuseBudget.five
-- The coarse upload budget is inclusive. No quote is possible
-- without a compatible edit or when table construction uses all credit.
example :
    ReuseBudget.uploadLimit 20 80 25 0 100 1 = some 5 ∧
    ReuseBudget.uploadLimit 20 80 25 0 100 2 = some 2 ∧
    ReuseBudget.uploadLimit 20 80 25 0 0 1 = none ∧
    ReuseBudget.uploadLimit 20 80 80 0 1000 1 = none := by decide +kernel

#print axioms ReuseBudget.enough
#print axioms ReuseBudget.budget
#print axioms ReuseBudget.ceiling
#print axioms ReuseBudget.fits
#print axioms ReuseBudget.price_of_copy

-- Two equally sized leaves and a physical boundary use five interior
-- references. The two extra linear products buy one level of parallelism.
private def tree : Rebuild.Tree := .fork (.leaf [0,0]) 0 (.leaf [0,0])

example :
    Rebuild.joins tree = 1 ∧ Rebuild.work false tree = 12 ∧
    Rebuild.work true tree = 25 ∧ Rebuild.span false tree = 8 ∧
    Rebuild.span true tree = 17 := by decide +kernel

#print axioms Rebuild.bridge
#print axioms Rebuild.project
#print axioms Rebuild.through
#print axioms Rebuild.equivalent
#print axioms Rebuild.product_loss
#print axioms Rebuild.quadratic_loss
#print axioms Rebuild.count
#print axioms Rebuild.floor
#print axioms Rebuild.gain

-- One worker still holds the first v3 image after another has detached
-- and rebuilt an identical table. Only a completed replacement may draw.
example :
    let q : Reuse.Config := ⟨true,true,⟨-9,-11⟩,0,1⟩
    let a := HostCache.assign ⟨0,fun _ => none⟩ ⟨1,some q⟩
    let b := HostCache.change a.1 a.2 none false
    let c := HostCache.change b.1 b.2 (some q) false
    let same := HostCache.change c.1 c.2 (some q) false
    a.2.image = c.2.image ∧ a.2.serial = 1 ∧ b.2.serial = 2 ∧ c.2.serial = 3 ∧
    same.2.serial = 3 ∧ HostCache.upload (some a.2) c.2 false = none ∧
    HostCache.upload (some b.2) c.2 true = some c.2 := by decide +kernel

#print axioms HostCache.coverage
#print axioms HostCache.prepared
#print axioms HostCache.orphan
#print axioms HostCache.issue
#print axioms HostCache.unique
#print axioms HostCache.replace
#print axioms HostCache.drawable
#print axioms HostCache.failed
#print axioms HostCache.detach_rebuild
#print axioms PairOps.one
#print axioms PairOps.renorm
#print axioms PairOps.twoSum
#print axioms PairOps.multiply
#print axioms PairOps.add
#print axioms PairOps.discarded
#print axioms PairOps.combine
#print axioms PairOps.products
#print axioms PairOps.budget
#print axioms PairOps.decisions
#print axioms PairOps.identical

-- The constructor examples cover a real coefficient, a head carry,
-- the sharp residual tie, a subnormal copy, and range rejection.
-- StudyAT also checks every component of each saved AT section.
set_option maxHeartbeats 2000000 in
example :
    ATDyadic.predict 0xbff0e441d5e1da47 =
      some ⟨0xbff0e441d5e1da47,0xbff0e441e0000000,0x3e643c4b80000000⟩ ∧
    ATDyadic.signedUlps ⟨0xbff0e441d5e1da47,0xbff0e441e0000000,0x3e643c4b80000000⟩ =
      some 7 ∧
    ATDyadic.predict 0x3ff0000010000001 =
      some ⟨0x3ff0000010000001,0x3ff0000000000000,0x3e70000000000000⟩ ∧
    ATDyadic.predict 0x47f0000000000000 = none := by decide +kernel

#print axioms ATGrid.nearest
#print axioms ATGrid.word
#print axioms ATGrid.optimal
#print axioms ATGrid.sharp
#print axioms ATGrid.eight
#print axioms ATGrid.subtraction
#print axioms ATGrid.tiny
#print axioms ATGrid.separated
#print axioms ATGrid.renormalize
#print axioms ATGrid.recopy
#print axioms ATGrid.hdr_fits
#print axioms ATGrid.total
#print axioms ATGrid.rejected
#print axioms ATGrid.constructor_result
#print axioms ATGrid.shared
#print axioms ATGrid.through_double
#print axioms ATGrid.double_midpoint
#print axioms ATGrid.tight
#print axioms ATGrid.carry
#print axioms ATGrid.extremes
#print axioms ATBias.grouped
#print axioms ATBias.inward
#print axioms ATBias.disk
#print axioms ATBias.accumulate
#print axioms ATBias.unavoidable
#print axioms ATBias.projected
#print axioms ATBias.view28_loss
#print axioms ATLedger.local_step
#print axioms ATLedger.local_join
#print axioms ATLedger.ratio
#print axioms ATLedger.normalized_B
#print axioms ATLedger.two_factors
#print axioms ATLedger.factor
#print axioms ATLedger.undo
#print axioms ATLedger.reciprocal
#print axioms ATLedger.bits
#print axioms ATLedger.disk_step
#print axioms ATLedger.serial_price
#print axioms ATLedger.extra_pass
#print axioms ATLedger.sticky_price
#print axioms ATLedger.Prefix.product
#print axioms ATLedger.Prefix.bridge
#print axioms ATLedger.Prefix.composite
#print axioms ATLedger.Prefix.all_steps
#print axioms ATLedger.Prefix.inverse
#print axioms ATLedger.Prefix.conservative
#print axioms ATLedger.Prefix.compensated
#print axioms ATLedger.Prefix.counted
#print axioms ATLedger.Prefix.amortized

example : [16045,52859,116694,16045].map
    (fun n => ATLedger.Prefix.cost n 0 1 0 0 0 0) =
    [128352,422864,933544,128352] := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.LAv3
