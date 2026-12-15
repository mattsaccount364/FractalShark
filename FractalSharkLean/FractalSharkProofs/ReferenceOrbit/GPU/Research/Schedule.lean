module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Model
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Products
public import FractalSharkProofs.ReferenceOrbit.GPU.Plan
import Mathlib.Tactic.Ring

/-! Cost coordinates are deliberately separate. Counts of radix-two butterfly
equivalents, center products, globally exchanged words, maximum tile rounds
and collective calls are not interchangeable. A shorter transform can leave
the slowest block doing exactly as many rounds. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule

-- Input mantissa limbs are active uint32 words after trimming. The caller
-- has already included any MPIR/parameter guard words in the target.
def supported := (List.range 12).map (fun i => (2:ℕ)^(8+i))
def capacity (n : ℕ) := supported.find? (n ≤ ·)
def compensate (target lostBits : ℕ) := target + rounds lostBits 32

theorem compensation (n loss : ℕ) :
    32*n+loss ≤ 32*compensate n loss ∧ 32*compensate n loss < 32*n+loss+32 := by
  unfold compensate rounds Protocol.ceilDiv
  omega

def span (limbs gap width : ℕ) := rounds (32*limbs+gap) width
def need (z d : ℕ) := Plan.required z d

/-- Reusing a larger plan (for example publishing the next shape with
the previous normalization) requires a range check on both inputs. -/
theorem cached {z d s minimum : ℕ} :
    Plan.stages minimum (need z d) ≤ s ↔
    minimum ≤ s ∧ z + (z-1) ≤ 2^s ∧ z + (d-1) ≤ 2^s := by
  rw [Plan.minimal,need,Plan.required,max_le_iff]

theorem packed {n g b m : ℕ} (hb : 0 < b) :
    span n g b ≤ m ↔ 32*n+g ≤ m*b := rounds_le hb

theorem split_fit {z d : ℕ} (h : d ≤ z) : need z d = z + (z-1) := by
  unfold need Plan.required
  omega

-- One radix-two transform. The recurrence counts pairs along each
-- branch of the DIF tree, excluding twiddle and representation costs.
def pairs : ℕ → ℕ
  | 0 => 0
  | s+1 => 2*pairs s + 2^s

theorem pairs_cost (s : ℕ) : 2*pairs s = s*2^s := by
  induction s with
  | zero => rfl
  | succ s ih => rw [pairs,pow_succ,mul_add,mul_left_comm,ih]; ring

def transforms (nr : Bool) : ℕ := if nr then 8 else 4
def products (nr : Bool) : ℕ := if nr then 5 else 2
def work (nr : Bool) (s : ℕ) := transforms nr * pairs s

theorem halve_stage (nr : Bool) (s : ℕ) :
    work nr (s+1) = 2 * work nr s + transforms nr * 2^s := by
  rw [work,work,pairs]; ring

/-- Minimum two-way exchanges for an out-of-place schedule with one
forward store/read and one inverse store/read per cut, all streams.
Each word is a 64-bit field element. Other global traffic is excluded. -/
def exchange (nr : Bool) (s cuts : ℕ) := cuts * (2*transforms nr*2^s)

theorem remove_cut (nr : Bool) (s cuts : ℕ) :
    exchange nr s (cuts+1) = exchange nr s cuts + 2*transforms nr*2^s := by
  simp [exchange,Nat.succ_mul]

-- MatrixDimensionBits, MatrixRowsPerTile in KernelHpSharkReferenceOrbit_cu.h.
def dims (nr large : Bool) (s : ℕ) :=
  max 1 (rounds s (if nr && !large then 10 else 11))
def bits (s d i : ℕ) := s/d + if i ≥ d-s%d then 1 else 0
def tiles (nr : Bool) (s f : ℕ) :=
  let rows := if f ≤ (if nr then 8 else 10) then 2 else 1
  rounds (2^s) (rows*2^f)

def passes (s d : ℕ) :=
  let outer := (List.range (d-1)).map (bits s d)
  outer ++ [bits s d (d-1)] ++ outer.reverse

theorem pass_count (s d : ℕ) : (passes s d).length = 2*(d-1)+1 := by
  simp [passes]
  omega

def critical (nr : Bool) (s b : ℕ) (shape : List ℕ) :=
  (shape.map (fun f => rounds (tiles nr s f) b)).sum

/-- A different tile aspect ratio changes the grid rounds without
changing the mathematical forward or inverse transform. -/
theorem retile (s i j : ℕ) (hi : i ≤ s) (hj : j ≤ s) (cap : s ≤ 25)
    (a : ℕ → Spectral.K) (k : ℕ) :
    Layout.scheduled s i (Spectral.root s) a k = Layout.scheduled s j (Spectral.root s) a k ∧
    Layout.scheduled s i (Spectral.root s)⁻¹ a k = Layout.scheduled s j (Spectral.root s)⁻¹ a k := by
  rw [Layout.scheduled_eq _ _ _ _ _ hi (Spectral.twiddle_period cap),
      Layout.scheduled_eq _ _ _ _ _ hj (Spectral.twiddle_period cap),
      Layout.scheduled_inverse _ _ _ _ hi cap, Layout.scheduled_inverse _ _ _ _ hj cap]
  exact ⟨rfl,rfl⟩

/-- The current 65-block shape and a legal stage split to benchmark.
A wide tile may cost more registers and time, so raw rounds are only
a screening metric. -/
theorem captured_shape :
    passes 16 (dims false true 16) = [8,8,8] ∧
    critical false 16 65 [8,8,8] = 6 ∧
    critical false 16 65 [9,7,9] = 6 ∧
    critical false 15 65 [7,8,7] = 5 ∧
    critical false 15 65 [8,7,8] = 4 := by decide +kernel

/-- Carry extent for normal View 5 steps with c components in (-1,-1/2).
The linear term can dominate even when the two packed lengths agree. -/
def words (limbs gap lowDepth : ℕ) :=
  2*limbs + 2 + max (rounds gap 16) (rounds (2*lowDepth) 32)

theorem word_budget (n gap depth : ℕ) (h : 0 < n) :
    words n gap depth =
      rounds (max (16*(2*span n gap 16-1)) (64*n+2*depth)) 32 + 2 := by
  unfold words span rounds Protocol.ceilDiv
  omega

def totalWords (iters limbs extra : ℕ) := iters*(2*limbs+2)+extra

theorem infer_limbs (l : ℕ) :
    totalWords updates l 834 = first.carryWords ↔ l = 10000 := by
  change 1000*(2*l+2)+834 = 20002834 ↔ _
  omega

/-- A possible cycle model for each complete cooperative iteration. The
parameter residual collects work outside the matrix and carry rounds
including serial planning, metadata, synchronization and any look-back.
Calibration constrains only their sum at the observed operating point. -/
def compatible (p : Prices) :=
  first.cycles ≤ updates * p.elapsed capturedBlocks 0 ∧
  updates * p.elapsed capturedBlocks 0 ≤ second.cycles

theorem underdetermined :
    compatible ⟨20000,20000,20000,10000,5000⟩ ∧
    compatible ⟨5000,5000,5000,30000,55000⟩ := by unfold compatible; decide +kernel

-- Coalescing the plan and the last two reductions into the existing
-- publication removes three calls only if their data dependencies are
-- discharged independently (for instance by a last-writer descriptor).
theorem publish_break_even (p low high metadata rest : ℕ) :
    rest + metadata < rest + p + low + high ↔ metadata < p + low + high := by omega

/-- Fewer center products must pay for all constant maps including i, 2⁻¹
and any rescaling. In the two-prime case the cost is per field pass. -/
theorem arithmetic_break_even (bins mul maps pass crt gold : ℕ) (h : 0 < bins) :
    (bins*(4*mul+maps) < bins*(5*mul) ↔ maps < mul) ∧
    (2*pass+crt < gold ↔ crt < gold-2*pass) := by
  rw [Nat.mul_lt_mul_left h]
  omega

theorem short_break_even (nr : Bool) (s t price mac overhead : ℕ) :
    work nr s * price + products nr * Products.triangle t * mac + overhead <
        work nr (s+1) * price ↔
    products nr * Products.triangle t * mac + overhead <
      (work nr s + transforms nr * 2^s)*price := by
  rw [halve_stage, Nat.add_mul, Nat.mul_assoc 2 (work nr s), Nat.add_mul]
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule
