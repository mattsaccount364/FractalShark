module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dynamics
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Alternatives
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Portfolio
open Schedule

/-! Price equations for a persistent cooperative launch. Work counts are
    total lane operations unless marked as critical path. A rate must have
    the same units and residency as its workload. Unknown prices are exposed
    as break-even constraints, never silently replaced by zero. -/

structure PhaseCost where
  issue : ℕ
  memory : ℕ
  serial : ℕ
  grid : ℕ
  extra : ℕ
  overlap : ℕ
  bounded : overlap ≤ min issue memory

def PhaseCost.total (p : PhaseCost) :=
  p.serial + p.grid + p.extra + (p.issue + p.memory - p.overlap)

theorem roof (p : PhaseCost) :
    p.serial+p.grid+p.extra+max p.issue p.memory ≤ p.total ∧
    p.total ≤ p.serial+p.grid+p.extra+p.issue+p.memory := by
  have := p.bounded
  unfold PhaseCost.total
  omega

-- Sum costs of dependent phases. Concurrent branches join at the last
-- arrival. Empty branches do not incur a fictitious kernel launch.
inductive Graph
  | phase (cost : PhaseCost)
  | after (first second : Graph)
  | parallel (a b : Graph)

def time : Graph → ℕ
  | .phase p => p.total
  | .after a b => time a + time b
  | .parallel a b => max (time a) (time b)

def bounds (price : PhaseCost → ℕ) : Graph → ℕ
  | .phase p => price p
  | .after a b => bounds price a + bounds price b
  | .parallel a b => max (bounds price a) (bounds price b)

theorem monotone (g : Graph) (f h : PhaseCost → ℕ) (le : ∀ p, f p ≤ h p) :
    bounds f g ≤ bounds h g := by
  induction g with
  | phase p => exact le p
  | after _ _ a b => exact Nat.add_le_add a b
  | parallel _ _ a b => exact max_le_max a b

theorem calibrated (g : Graph) : bounds PhaseCost.total g = time g := by
  induction g <;> simp_all [bounds,time]

structure Run where
  setup : ℕ
  passes : List Graph
  publish : ℕ
  verify : ℕ
  rejected : ℕ

def elapsed (r : Run) :=
  r.setup + (r.passes.map time).sum + r.publish + r.verify + r.rejected

theorem break_even (a b : Run) :
    elapsed b < elapsed a ↔
    (b.passes.map time).sum < elapsed a - (b.setup+b.publish+b.verify+b.rejected) := by
  unfold elapsed
  omega

/-- A five percent improvement survives all calibration uncertainty. -/
theorem robust {low base high candidate : ℕ}
    (lo : low ≤ base) (hi : candidate ≤ high) (safe : 100*high ≤ 95*low) :
    100*candidate ≤ 95*base := by omega

/-- Maximum integer price for an unknown operation. Equality is a loss. -/
theorem threshold {count : ℕ} (h : 0 < count) (base fixed price : ℕ) :
    fixed + count*price < base ↔ fixed < base ∧ price ≤ (base-fixed-1)/count := by
  rw [Nat.le_div_iff_mul_le h,Nat.mul_comm price]
  omega

/-- If the synthesis, verification and repair charges exceed the whole
    baseline, no nonnegative arithmetic price rescues the candidate. -/
theorem impossible {base fixed : ℕ} (h : base ≤ fixed) (count price : ℕ) :
    ¬ fixed + count*price < base := by omega

def trialSize (limbs shiftZ shiftD : ℕ) (nr : Bool) :=
  let n := rounds (32*limbs) 20
  let z := n + rounds shiftZ 20
  let d := if nr then n + rounds shiftD 20 else 0
  2^Plan.stages 1 (Plan.required z d)

def eligible (l n : ℕ) : Bool := decide (1024 < n ∧ n ≤ 2^19 ∧ n < 4*l-1)

theorem full_reject {n : ℕ} (support : 52429 ≤ n)
    (power : ∃ k : ℕ, n = 2^k) : eligible 16384 n = false := by
  obtain ⟨k,rfl⟩ := power
  by_cases h : k ≤ 15
  · have := Nat.pow_le_pow_right (by decide : 0 < 2) h
    omega
  · have := Nat.pow_le_pow_right (by decide : 0 < 2) (show 16 ≤ k by omega)
    simp only [eligible,decide_eq_false_iff_not]
    omega

/-- Applies to nonzero matrix states. Derivative support can increase
    required length, never decrease it. -/
theorem full_trial (a b : ℕ) (nr : Bool) : eligible 16384 (trialSize 16384 a b nr) = false := by
  unfold trialSize
  dsimp only
  apply full_reject _ ⟨_,rfl⟩
  generalize hh : (if nr then rounds (32*16384) 20 + rounds b 20 else 0) = d
  have minimum := (Plan.fits 1 (rounds (32*16384) 20 + rounds a 20) d).2.1
  have l : rounds (32*16384) 20 = 26215 := by decide
  rw [l] at minimum ⊢
  omega

-- No pricing assumption enters the decision to discard this trial.
theorem duplicate (n plan narrow extra : ℕ) :
    n*(plan+narrow)+extra - (n*narrow+extra) = n*plan := by
  rw [Nat.mul_add]; omega

inductive Method
  | classic | wide | cyclic | split | residues | redundant | spectral | twoPrime
  | fft | byteDot | tensor | karatsuba | high | shooting | adaptive | frozen | jet | halley | secant
  deriving Repr, BEq, Inhabited

def methods : List Method :=
  [.classic,.wide,.cyclic,.split,.residues,.redundant,.spectral,.twoPrime,
   .fft,.byteDot,.tensor,.karatsuba,.high,.shooting,.adaptive,.frozen,.jet,.halley,.secant]

-- Units of work remain disjoint. For example, DP4A is a four-byte dot,
-- not a tensor-core MMA or a field multiply. Repair includes full fallback.
structure Bill where
  butterflies : ℕ := 0
  centers : ℕ := 0
  words : ℕ := 0
  calls : ℕ := 0
  special : ℕ := 0
  repairs : ℕ := 0
  scratch : ℕ := 0
  deriving Repr, Inhabited

def charge (q p : Bill) :=
  q.butterflies*p.butterflies + q.centers*p.centers + q.words*p.words +
    q.calls*p.calls + q.special*p.special + q.repairs*p.repairs + q.scratch*p.scratch

theorem linear (q p : Bill) (price : ℕ) :
    charge q {p with special := price} =
      charge q {p with special := 0} + q.special*price := by
  simp only [charge]; ring

-- A complete mixed-radix conversion by triangular elimination has
-- k-1 + k-2 + ... + 1 dependent modular digit updates.
def conversions : ℕ → ℕ
  | 0 => 0
  | k+1 => conversions k + k

theorem extension_count (k : ℕ) : 2*conversions k = k*(k-1) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [conversions,Nat.mul_add,ih,Nat.add_sub_cancel]
    cases k <;> simp
    ring

def levels (n : ℕ) := if n ≤ 32 then 0 else (rounds n 32 - 1).log2 + 1

-- The direct recurrence overflows the interpreter stack at the largest
-- supported precisions. Opportunities.exact_triangle proves equivalence.
def triangular (n : ℕ) := n*(n+1)/2

/-- Schedule counts for one steady update. RNS uses the concrete mixed-radix
    reconstruction at each rescale. Other RNS algorithms need new prices.
    The last six methods are pass components, combined by the driver. -/
def bill (m : Method) (nr : Bool) (n gap : ℕ) : Bill :=
  let p := products nr
  let outputs := if nr then 4 else 2
  let z := n*2 + rounds gap 16
  let s := Plan.stages 1 (2*z-1)
  let len := 2^s
  let w := words n gap 1
  let narrow : Bill := ⟨work nr s,p*len,exchange nr s (dims nr true s-1) + outputs*w,
    if s ≤ 10 then 0 else matrixBarriers (dims nr true s),0,0,outputs*len⟩
  match m with
  | .classic => narrow
  | .wide =>
    let size := trialSize n gap gap nr
    let k := size.log2
    if eligible n size then
      ⟨work nr k,p*size,exchange nr k (dims nr true k-1)+outputs*w,
        matrixBarriers (dims nr true k),outputs*w,0,outputs*size⟩
    else {narrow with special := 1}
  | .cyclic =>
    let t := 2*z-1-len/2
    {narrow with butterflies := work nr (s-1), centers := p*(len/2), special := p*triangular t}
  | .split => {narrow with centers := 4*len, special := 4*len}
  | .residues =>
    let k := rounds (64*n+2*gap+4) 31
    ⟨0,0,outputs*(2*k+w),k+2,p*k+outputs*(k*(k-1)/2+k),0,outputs*k⟩
  | .redundant => {narrow with special := 3*outputs*w,words := narrow.words+6*outputs*w}
  | .spectral => ⟨0,p*len,2*outputs*len,1,outputs*len,0,outputs*len⟩
  | .twoPrime => {narrow with butterflies := 2*narrow.butterflies, centers := 2*narrow.centers,special := outputs*len}
  | .fft => {narrow with butterflies := 0, centers := 0, special := work nr (s+1)+p*2*len, words := 2*narrow.words}
  | .byteDot => ⟨0,0,outputs*w,2,4*p*n*n,0,outputs*w⟩
  -- A 16 by 8 by 32 byte MMA has 4096 products. Only a lower bound
  -- before layout, diagonal extraction, carry and padding is known.
  | .tensor => ⟨0,0,outputs*w,2,rounds (16*p*n*n) 4096,0,outputs*w⟩
  | .karatsuba => ⟨0,0,outputs*w,2*levels n+2,p*3^levels n*(rounds n (2^levels n))^2,0,outputs*w⟩
  | .high => ⟨0,0,outputs*w,2,p*triangular n,0,outputs*w⟩
  | .shooting => {narrow with special := 1}
  | .adaptive => narrow
  | .frozen | .secant => ⟨work false s,2*len,exchange false s (dims false true s-1)+2*w,
      if s ≤ 10 then 0 else matrixBarriers (dims false true s),0,0,2*len⟩
  | .jet => {narrow with special := 6}
  | .halley =>
    -- Dense full-width reference path only. The six real streams share
    -- the same factorization and barriers. Mixed-width passes use Search.
    let cuts := dims true true s-1
    ⟨12*pairs s,10*len,24*len*cuts+6*w,narrow.calls,0,0,6*len⟩

-- The whole rejected band, independent of the exponent alignment. The
-- required B20 support exceeds 32768, while the acceptance gate excludes
-- 65536. A higher minimum transform size cannot rescue a rejected plan.
theorem rejected_band {l size : ℕ} (lo : 10241 ≤ l) (hi : l ≤ 16384)
    (support : rounds (32*l) 20 + (rounds (32*l) 20-1) ≤ size)
    (power : ∃ k : ℕ, size = 2^k) : eligible l size = false := by
  obtain ⟨k,rfl⟩ := power
  unfold rounds Protocol.ceilDiv at support
  by_cases h : k ≤ 15
  · have := Nat.pow_le_pow_right (by decide : 0 < 2) h
    omega
  · have := Nat.pow_le_pow_right (by decide : 0 < 2) (show 16 ≤ k by omega)
    simp only [eligible,decide_eq_false_iff_not]
    omega

theorem cliff :
    eligible 10000 (trialSize 10000 75 80 true) = true ∧
    eligible 10240 (trialSize 10240 0 0 true) = true ∧
    eligible 10240 (trialSize 10240 1 0 true) = false ∧
    eligible 10241 (trialSize 10241 0 0 true) = false := by decide +kernel

-- Fixed measured time is counted once, even for a verified baseline.
-- Fresh, reused and failed passes can have different lengths and prices.
structure Goal where
  setup : ℕ
  fresh : ℕ
  cheap : ℕ
  finish : ℕ
  checkCost : ℕ
  fallback : ℕ
  deriving Repr

def resultTime (g : Goal) (fresh cheap : ℕ) :=
  g.setup + g.fresh*fresh + g.cheap*cheap + g.finish + g.checkCost + g.fallback

theorem solve_threshold (g : Goal) (fresh cheap base : ℕ) (h : 0 < g.cheap) :
    resultTime g fresh cheap < base ↔
      resultTime g fresh 0 < base ∧ cheap ≤ (base-resultTime g fresh 0-1)/g.cheap := by
  rw [← threshold h]
  unfold resultTime
  rw [Nat.mul_zero]
  omega

-- Equal weights on fractional times. Keep the two component comparisons
-- in the report because a composite win can still regress one target.
theorem balanced (r n rb nb : ℕ) (hr : 0 < rb) (hn : 0 < nb) :
    ((r:ℚ)/rb+n/nb)/2 < 1 ↔ r*nb+n*rb < 2*rb*nb := by
  have hr' : (0:ℚ) < rb := by exact_mod_cast hr
  have hn' : (0:ℚ) < nb := by exact_mod_cast hn
  field_simp
  norm_cast
  constructor <;> intro h <;> nlinarith

-- The critical path for parallel shooting includes the longest slice,
-- full interface sweep and independent acceptance. Price a slice at its
-- reduced grid share, not at full occupancy.
def shoot (period pieces roundsUsed step boundary verify : ℕ) :=
  roundsUsed*(rounds period pieces*step + pieces*boundary)+verify

theorem shoot_break (period pieces r step boundary verify base : ℕ) :
    shoot period pieces r step boundary verify < base ↔
    r*(rounds period pieces*step)+r*(pieces*boundary)+verify < base := by
  unfold shoot
  rw [Nat.mul_add]

-- A counter delta is evidence about pressure, not a sum of stall costs.
-- H is the combined wide policy and E the pipelined control. Figures are
-- per 1000 iterations. Derive two-sided integer relative error bands.
def covers (observed predicted bp : ℕ) :=
  10000*observed ≤ (10000+bp)*predicted ∧
    10000*predicted ≤ 10000*observed+bp*predicted

instance (a b c : ℕ) : Decidable (covers a b c) := by unfold covers; infer_instance

theorem matched :
    covers 169008650 174070000 300 ∧ covers 216421206 220870000 300 ∧
    covers 323158389 338250000 450 ∧
    169008650 < 204599457 ∧ 216421206 > 204261605 ∧ 323158389 > 308975951 ∧
    165742751+96103432 > 153577464+69107303 ∧
    17818204457 < 18416848900 := by decide

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Portfolio
