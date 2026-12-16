module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.PackedState

/-! The rendering policy chooses a radix from the workspace, then the
leader checks the aligned support of both squares before publishing a
matrix plan. The Newton transform has a different coefficient bound. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.RenderPacking
open Production
open Montgomery (prime)

-- m is the last index, not the count. Division avoids an overflowing
-- product in the kernel. The bound includes the signed terminal digit.
theorem centered (m : ℕ) :
    m < balancedLimit ↔ 2*(m+1)*(2^24 * 2^24) ≤ (prime-1)/2 := by
  rw [show balancedLimit = 16383 by decide +kernel,
      show (prime-1)/2 = 9223372034707292160 by decide +kernel]
  omega

-- The high bit of the previous raw digit is the low bit of the
-- overlapping window. No propagation through previously recoded digits.
theorem window (raw carry : ℕ) (bit : carry < 2) :
    let x := 2*raw+carry
    (↑(x/2) : ℤ) + ↑(x%2) - (if x/2 ≥ 2^24 then 2^25 else 0) =
      RadixWindow.change (2^24) raw carry := by
  dsimp [RadixWindow.change,RadixWindow.high]
  split_ifs <;> omega

theorem capacity (s n gap : ℕ) :
    2*span 25 n gap+1 ≤ 2*s ∧ span 25 n gap < balancedLimit ↔
      32*n + 25*(rounds gap 25+1) ≤ 25*min s balancedLimit := by
  unfold span rounds Protocol.ceilDiv
  omega

-- At every B22 support hit in a promoted bucket there is room for
-- B25, including its terminal and centered bound. Output offsets,
-- carry space and cached stages are still tested independently.
theorem preservesSupport {s n gap : ℕ} (bucket : balancedBucket s = true)
    (fits : span 22 n gap ≤ s) :
    2*span 25 n gap+1 ≤ 2*s ∧ span 25 n gap < balancedLimit := by
  simp only [balancedBucket,decide_eq_true_eq] at bucket
  rw [show balancedLimit = 16383 by decide +kernel]
  unfold span rounds Protocol.ceilDiv at *
  omega

theorem fallback (a : Space) (band : balancedBucket a.storage = true)
    (miss : balancedTrial a = none) : current a = trial a 16 := by
  simp [current,unguarded,band,miss,Option.or]

theorem unmodified (a : Space) (out : balancedBucket a.storage = false) :
    current a = unsignedPlan a := by
  unfold current
  split
  · rename_i small
    have h : ¬ 1024 < 2*a.storage := by
      simp only [balancedBucket,decide_eq_false_iff_not] at out
      unfold singleBlockLimit at small
      omega
    simp [unsignedPlan,select,h]
  · simp [unguarded,out]

theorem bypass (a : Space) (small : 2*a.storage ≤ singleBlockLimit) :
    current a = trial a 16 := by simp [current,small]

theorem unchanged (a : Space) (distributed : singleBlockLimit < 2*a.storage) :
    current a = unguarded a := by simp [current,Nat.not_le.mpr distributed]

theorem wideMinimum {a : Space} {p : Shape} (ok : current a = some p) (wide : p.width ≠ 16) :
    singleBlockLimit < 2*a.storage := by
  by_contra! small
  rw [bypass a small] at ok
  exact wide (Published.trialWidth ok).1

theorem previousIssued {a : Space} {p : Shape} (band : balancedBucket a.storage = true)
    (ok : unguarded a = some p) (wide : p.width ≠ 16) : balancedTrial a = some p := by
  simp only [unguarded, band, ite_true] at ok
  cases h : balancedTrial a with
  | none =>
    have base : trial a 16 = some p := by simpa [h,Option.or] using ok
    exact (wide (Published.trialWidth base).1).elim
  | some t => simpa [h,Option.or] using ok

theorem issued {a : Space} {p : Shape} (band : balancedBucket a.storage = true)
    (ok : current a = some p) (wide : p.width ≠ 16) : balancedTrial a = some p := by
  rw [unchanged a (wideMinimum ok wide)] at ok
  exact previousIssued band ok wide

theorem admitted {a : Space} {p : Shape} {j : ℕ} (storage : 2*a.storage = 2^j)
    (valid : a.maxStage ≤ 25)
    (ok : balancedTrial a = some p) :
    let m := balancedSlots a
    p.width = 25 ∧ p.stage = j ∧ 1 ≤ j ∧ j ≤ 25 ∧ a.valid j ∧
    p.words ≤ 2^a.maxStage/2+4 ∧ tokens p.words a.threads ≤ 2^30 ∧
    m+1+(m+1-1) ≤ 2^j ∧ 2*(m+1)*(2^24*2^24) ≤ (prime-1)/2 := by
  unfold balancedTrial at ok
  dsimp only at ok
  rw [storage,Nat.log2_two_pow] at ok
  split at ok
  · rename_i h
    obtain ⟨_,size,small,cap,cache,room,tok⟩ := h
    cases ok
    have pos : 1 ≤ j := by
      by_contra! fail
      rw [show j = 0 by omega,pow_zero] at storage
      omega
    exact ⟨rfl,rfl,pos,cap.trans valid,cache,room,tok,by omega,(centered _).mp small⟩
  · contradiction

-- Bind both clipped operand magnitudes to the same shifted support.
-- PackedState.result composes signed encoding, four spectral operations,
-- centered lifting, partitioned carry and final signed normalization.
def admittedFrame {a : Space} {p : Shape} {j x y gx gy : ℕ}
    (storage : 2*a.storage = 2^j)
    (valid : a.maxStage ≤ 25) (ok : balancedTrial a = some p)
    (hx : x < 2^(32*a.limbs)) (hy : y < 2^(32*a.limbs))
    (sx : gx ≤ a.gap) (sy : gy ≤ a.gap)
    (negX negY : Bool) (cx cy : ℤ) :
    Published.Frame 25 j (balancedSlots a+1) (2^24) := by
  obtain ⟨_,_,lo,hi,_,_,_,support,room⟩ := admitted storage valid ok
  have shift {g : ℕ} (le : g ≤ a.gap) : span 25 a.limbs g ≤ balancedSlots a := by
    unfold balancedSlots span rounds Protocol.ceilDiv
    omega
  exact PackedState.aligned j 25 (balancedSlots a) _ _ a.productOffset negX negY true cx cy
    (by decide) (by simp [Packing.Gather]) (PackedState.fits (by decide) hx (shift sx))
    (PackedState.fits (by decide) hy (shift sy)) lo hi support room

def selectedFrame {a : Space} {p : Shape} {j x y gx gy : ℕ}
    (storage : 2*a.storage = 2^j) (band : balancedBucket a.storage = true)
    (valid : a.maxStage ≤ 25) (ok : current a = some p) (wide : p.width ≠ 16)
    (hx : x < 2^(32*a.limbs)) (hy : y < 2^(32*a.limbs))
    (sx : gx ≤ a.gap) (sy : gy ≤ a.gap)
    (negX negY : Bool) (cx cy : ℤ) :
    Published.Frame 25 j (balancedSlots a+1) (2^24) :=
  admittedFrame storage valid (issued band ok wide) hx hy sx sy negX negY cx cy

theorem execute {a : Space} {p : Shape} {j x y gx gy : ℕ}
    (storage : 2*a.storage = 2^j) (band : balancedBucket a.storage = true)
    (valid : a.maxStage ≤ 25) (ok : current a = some p) (wide : p.width ≠ 16)
    (hx : x < 2^(32*a.limbs)) (hy : y < 2^(32*a.limbs))
    (sx : gx ≤ a.gap) (sy : gy ≤ a.gap)
    (negX negY : Bool) (cx cy : ℤ) (bits : ℕ) (q : ParallelOrbit.Schedule) :
    let X := if negX then -(↑(x*2^gx):ℤ) else ↑(x*2^gx)
    let Y := if negY then -(↑(y*2^gy):ℤ) else ↑(y*2^gy)
    let f := selectedFrame storage band valid ok wide hx hy sx sy negX negY cx cy
    PackedState.store bits (f.execute q) =
      PackedState.store bits ((X*X-Y*Y)*2^a.productOffset+cx,2*X*Y*2^a.productOffset+cy) := by
  dsimp only
  rw [Published.step]
  simp only [Published.Frame.ideal,selectedFrame,admittedFrame,PackedState.aligned,
    Qualification.sourceValue]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.RenderPacking
