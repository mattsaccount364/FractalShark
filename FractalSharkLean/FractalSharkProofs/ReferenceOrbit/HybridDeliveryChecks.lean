module

import FractalSharkProofs.ReferenceOrbit.HybridDelivery
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit.HybridDelivery

open HybridPublication

example (r : Publication) {b : ℕ} (p : Packet r b)
    (d : Upload p) (m : OrbitStorage.Mode) :
    (OrbitStorage.readers p.plan d.send m).pixel (r.stop.entered+1) = none := by
  rw [(p.access d.send m _).2,ite_eq_right (by omega)]

-- A paired conversion may cost precision even for an exact compressor.
-- With an identity upload only RC can have any such charge.
example (r : Publication) {b : ℕ} (p : Packet r b) (m : OrbitStorage.Mode)
    (ok : m ≠ .lossyRC) (j : ℕ) (hj : j ≤ r.stop.entered) :
    let same : Upload p := ⟨id,p.unpack,by
      rw [id,p.origin,p.represents 0 (Nat.zero_le _),r.accepted.origin r.reference.zero]⟩
    same.charge m j = 0 := by
  intro same
  exact same.unchanged ok hj rfl

#print axioms Upload.numeric

#print axioms Packet.length
#print axioms Packet.last
#print axioms Packet.read
#print axioms Packet.origin
#print axioms Packet.access
#print axioms Packet.extent
#print axioms Upload.first
#print axioms Upload.direct
#print axioms Upload.unchanged
#print axioms Upload.reader
#print axioms Upload.edge
#print axioms controlled
#print axioms exact_plane
#print axioms certified_plane
#print axioms certified_choice

end FractalSharkProofs.ReferenceOrbit.HybridDelivery
