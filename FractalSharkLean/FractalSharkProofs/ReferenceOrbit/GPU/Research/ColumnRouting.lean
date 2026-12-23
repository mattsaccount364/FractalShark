module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnTrial

/-! Product selection for the two cooperative sessions. The prices
are hypotheses about a machine, not constants of the arithmetic.
All costs are integer nanoseconds; a limb is a 32-bit word. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRouting

inductive Solver where
  | render
  | newton
  deriving DecidableEq, Repr

def sustained : Solver → ℕ
  | .render => 2240
  | .newton => 2176

def slope : Solver → ℕ
  | .render => 16
  | .newton => 48

def credit := 40000000
def extra (s : Solver) (w : ℕ) := (w - sustained s) * slope s

/-- Width eligibility and the *prelaunch* division test used by
HpShark::DirectConvolution::Policy::Select. The caller also checks cooperative capacity.
A compatible table makes fresh false, including after a resume. -/
def direct (s : Solver) (w remaining : ℕ) (fresh : Bool) : Bool :=
  decide (129 ≤ w ∧ w ≤ 4096) &&
    (decide (w ≤ sustained s) ||
      (fresh && decide (remaining ≤ (credit-1) / extra s w)))

theorem eligible {s : Solver} {w n : ℕ} {fresh : Bool}
    (h : direct s w n fresh = true) : 129 ≤ w ∧ w ≤ 4096 := by
  simp only [direct, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1

theorem price_width (s : Solver) (w : ℕ) (ok : w ≤ 4096) :
    extra s w ≤ 92160 ∧ (sustained s < w → 0 < extra s w) := by
  cases s <;> simp only [extra, sustained, slope] <;> omega

/-- Charge no table credit for a prepared transform. Above the
sustained region the calculation never multiplies a 64-bit budget. -/
theorem threshold (s : Solver) (w n : ℕ) (fresh : Bool)
    (wide : sustained s < w) (ok : w ≤ 4096) :
    direct s w n fresh = true ↔ fresh = true ∧ n * extra s w < credit := by
  have lower : 129 ≤ w := by cases s <;> simp only [sustained] at wide <;> omega
  have pos := (price_width s w ok).2 wide
  simp only [direct, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq,
    lower, ok, Nat.not_le.mpr wide, Nat.le_div_iff_mul_le pos]
  simp [credit, Nat.lt_succ_iff]

/-- If the measured per-step excess is bounded by the price, then
paying the strict break-even bill gives a faster complete session.
The common scale lets a timing capture keep fractional step costs. -/
theorem fresh_wins (s : Solver) (w n scale : ℕ)
    (directRate nttRate : ColumnTrial.Rate)
    (positive : 0 < scale)
    (pick : direct s w n true = true)
    (saved : directRate.setup + credit * scale ≤ nttRate.setup)
    (rate : directRate.step ≤ nttRate.step + extra s w * scale) :
    ColumnTrial.elapsed directRate n < ColumnTrial.elapsed nttRate n := by
  have bill : n * extra s w < credit := by
    by_cases h : sustained s < w
    · exact ((threshold s w n true h (eligible pick).2).mp pick).2
    · simp [extra, Nat.sub_eq_zero_of_le (Nat.le_of_not_gt h), credit]
  have less := Nat.mul_lt_mul_of_pos_right bill positive
  have cost := Nat.mul_le_mul_left n rate
  rw [Nat.mul_add, ← Nat.mul_assoc] at cost
  unfold ColumnTrial.elapsed
  omega

theorem reused (s : Solver) (w n : ℕ) :
    direct s w n false = true ↔ 129 ≤ w ∧ w ≤ 4096 ∧ w ≤ sustained s := by
  simp [direct, and_assoc]

/-- Processor choice for an unpadded rendering request. By this width
the CPU branch can run dynamic MT9 whenever nine processors are available.
The GPU product quote above uses the separate, rounded working width. -/
def renderGpu (bits threads : ℕ) (available compatible : Bool) : Bool :=
  available && compatible &&
    decide ((if 9 ≤ threads then 448 else 384) * 32 ≤ bits ∧ bits ≤ 524288 * 32)

theorem render_dispatch (b t : ℕ) (a c : Bool) :
    renderGpu b t a c = true ↔ a = true ∧ c = true ∧
      12288 ≤ b ∧ b ≤ 16777216 ∧ (9 ≤ t → 14336 ≤ b) := by
  simp only [renderGpu, Bool.and_eq_true, decide_eq_true_eq]
  split <;> simp only [and_assoc] <;> grind

/-- Global Feature Finder Auto uses requested words, before the final
correction adds guard words. The CPU worker team needs three processors. -/
def words (bits : ℕ) := bits / 32 + if bits % 32 = 0 then 0 else 1

theorem rounding (bits : ℕ) :
    words bits * 32 ≥ bits ∧ words bits * 32 < bits + 32 := by
  unfold words
  split <;> omega

def gpu (w p threads : ℕ) (available : Bool) : Bool :=
  available && decide ((if 3 ≤ threads then 384 else 192) ≤ w ∧ w ≤ 524288) &&
    decide ((32000000 - 1) / (w*w) < p)

theorem dispatch (w p t : ℕ) (ready : Bool) :
    gpu w p t ready = true ↔ ready = true ∧ 192 ≤ w ∧ (3 ≤ t → 384 ≤ w) ∧ w ≤ 524288 ∧
      32000000 ≤ p * (w*w) := by
  simp only [gpu, Bool.and_eq_true, decide_eq_true_eq]
  by_cases low : 192 ≤ w
  · have pos : 0 < w := by omega
    rw [Nat.div_lt_iff_lt_mul (Nat.mul_pos pos pos)]
    have bound : 32000000 - 1 < p * (w*w) ↔ 32000000 ≤ p * (w*w) := by omega
    simp only [bound, and_assoc]
    split <;> grind
  · split <;> grind

/-- First qualifying bit of a partly occupied word. Newton rounds
upward before the test, while rendering compares the estimated bits. -/
theorem first_word (bits width : ℕ) (h : 0 < width) :
    width ≤ words bits ↔ (width - 1)*32 < bits := by
  have := rounding bits
  omega

theorem square_fits (w : ℕ) (capacity : w ≤ 524288) : w*w < 2^64 :=
  lt_of_le_of_lt (Nat.mul_le_mul capacity capacity) (by decide)

theorem final_width (bits : ℕ) :
    words bits + 4 ≤ 4096 ↔ bits ≤ 130944 := by
  have := rounding bits
  omega

/-- Boundary checks include the first/last supported widths, the last
profitable fresh length at 4096, table reuse, and both Auto thresholds. -/
theorem edges :
    direct .render 128 1 true = false ∧ direct .newton 129 1 false = true ∧
    direct .render 2240 (2^64-1) false = true ∧ direct .render 2241 1 false = false ∧
    direct .newton 2176 (2^64-1) false = true ∧ direct .newton 2177 1 false = false ∧
    direct .render 4096 1346 true = true ∧ direct .render 4096 1347 true = false ∧
    direct .newton 4096 434 true = true ∧ direct .newton 4096 435 true = false ∧
    direct .render 4097 1 true = false ∧
    renderGpu 12288 8 true true = true ∧ renderGpu 14335 9 true true = false ∧
    renderGpu 14336 9 true true = true ∧ renderGpu 14336 9 true false = false ∧
    gpu 191 (2^64-1) 2 true = false ∧ gpu 200 799 2 true = false ∧
    gpu 200 800 2 true = true ∧ gpu 200 800 3 true = false ∧
    gpu (words 12256) 2048 3 true = false ∧ gpu (words 12257) 2048 3 true = true ∧
    gpu 400 199 3 true = false ∧ gpu 400 200 3 true = true ∧
    gpu 524288 1 3 false = false := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRouting
