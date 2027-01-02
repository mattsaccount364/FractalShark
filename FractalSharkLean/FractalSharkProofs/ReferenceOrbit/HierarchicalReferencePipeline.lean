module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalReferenceContinuation
public import FractalSharkProofs.ReferenceOrbit.HybridPipeline
public import FractalSharkProofs.ReferenceOrbit.ReturnMapDelayed
import Mathlib.Data.Nat.Size
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Carry a checked Hierarchical trajectory through the existing actual
stopping rule, representation choice, upload and renderer. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalReference

noncomputable section
open HierarchicalEngines ReturnMapChain
open HierarchicalReturnMap (spacing)
open InterpolatedReturnMap (Published)
open HybridPublication (Driver Publication)
open HybridDelivery (Packet Upload)

variable {choice : Choice}

/-- The renderer can stop inside either kind of block. For a sparse
interpolation the generator already checked the endpoint before issuing
the first interior. Keep it private when the renderer stops early. -/
inductive Fragment (t : FullReference) (fmt : SampleConversion.Format) (w : ℕ → ℂ)
    (a : Point) (i : ℕ) : Prop where
  | polynomial (row : Protected fmt t.z i (w i))
  | interpolation {b : Point} {p : ℕ}
      (jump : Jump fmt t.c.value t.z w t.noise a b p)
      (safe : jump.inBounds) (room : b.index ≤ t.last) (inside : i < b.index)

theorem Fragment.publish {t : FullReference} {fmt : SampleConversion.Format} {w : ℕ → ℂ}
    {a : Point} {i : ℕ} (frag : Fragment t fmt w a i) (earlier : a.index < i)
    (valid : a.valid t.z) : Published fmt t.z i (w i) := by
  cases frag with
  | polynomial row => exact row.sound.2
  | interpolation jump safe room inside =>
    have before := t.before (earlier.le.trans (inside.le.trans room))
      ((from_center valid).trans safe.1)
    have trace := jump.extend safe t.source before room valid
    exact (jump.certify trace le_rfl valid).2.1 i earlier inside.le

/-- The driver stops on the checked rounded pair, including inside a
proposed jump. An unpublished suffix need never be encoded or drawn. -/
structure Completed (choice : Choice) where
  t : FullReference
  d : Driver
  w : ℕ → ℂ
  zero : w 0 = 0
  finalPoint : Point
  engines : List Engine
  mapped : ℕ
  path : Path choice t d.format w finalPoint engines mapped
  last : finalPoint.index ≤ t.last
  through : (d.bounded w).entered ≤ t.last
  -- The period or cap can occur before a proposed endpoint is needed.
  -- In that case only the intervening protected words are committed.
  fragment : ∀ i, finalPoint.index < i → i ≤ (d.bounded w).entered →
    Fragment t d.format w finalPoint i
  live : (d.bounded w).reason ≠ .cancelled

theorem Completed.rows (a : Completed choice) (i : ℕ) (hi : i ≤ (a.d.bounded a.w).entered) :
    Published a.d.format a.t.z i (a.w i) := by
  rcases Nat.eq_zero_or_pos i with rfl | pos
  · rw [a.zero]
    exact .checked (.ordinary (.mapped (.record (h := 0) (E := 0) (by simp [a.t.source.start])))
      (.zero rfl rfl rfl) (.zero rfl rfl rfl))
  have valid := a.path.valid a.last
  rcases le_or_gt i a.finalPoint.index with past | current
  · exact valid.checked i pos past
  · exact (a.fragment i current hi).publish current valid.center

/-- Convert the comparison engine's Euclidean step estimates to the
renderer's component sum. Include the initial precision copy on every
edge. At index zero only the engine-specific parameter load is needed. -/
def FullReference.reference (t : FullReference) {n : ℕ} (last : n ≤ t.last) :
    HybridPublication.Reference n where
  anchor := ⟨t.inputX.value,t.inputY.value⟩
  state := t.z
  zero := t.zero
  errors := by
    let c : ℂ := ⟨t.inputX.value,t.inputY.value⟩
    let cost := fun i : ℕ => if i = 0 then 16*t.p.errorUnit else
      (64*‖t.z i‖^2 + 24)*t.p.errorUnit
    refine ⟨fun i => 2*cost i.val + t.p.errorUnit * norm1 c,fun i => ?_⟩
    have h : ‖t.z (i.val+1) - (t.z i.val ^ 2 + t.c.value)‖ ≤ cost i.val := by
      by_cases h : i.val = 0
      · simpa [h,t.zero,cost] using t.first.error t.size
      · simpa only [cost,ite_eq_right h,HybridReturnMap.unitAt_host] using
          (t.steps i.val (Nat.one_le_iff_ne_zero.mpr h) (i.isLt.trans_le last)).error t.size
    change norm1 (t.z (i.val+1) - (t.z i.val ^ 2 + c)) ≤ _
    refine (norm1_sub_triangle _ (t.z i.val ^ 2 + t.c.value) _).trans (add_le_add ?_ ?_)
    · rw [norm1,two_mul]
      exact add_le_add ((Complex.abs_re_le_norm _).trans h) ((Complex.abs_im_le_norm _).trans h)
    · rw [add_sub_add_left_eq_sub]
      exact parameterCopy_error t.copyX t.copyY

/-- Supply the finite target, original coordinate, conversion allowance
and stopping decision to the common numeric rendering pipeline. -/
def Completed.publish (a : Completed choice) : Publication where
  driver := a.d
  method := .hierarchical
  stop := a.d.bounded a.w
  reference := a.t.reference a.through
  word := a.w
  accepted := .hierarchical fun i hi => a.rows i (HybridPublication.member.mp hi)
  commit := a.live

def Respects (choice : Choice) (es : List Engine) : Prop :=
  ∀ requested, choice = .pin requested → ∀ actual ∈ es, actual = requested

theorem Completed.respects (a : Completed choice) : Respects choice a.engines := by
  intro expected h
  subst choice
  exact a.path.manual

def Contract (a : Completed choice) : Prop :=
  Respects choice a.engines ∧ a.engines.getLast? = some a.t.engine ∧
  a.finalPoint.index = a.engines.length + a.mapped ∧
  a.publish.stop = a.d.bounded a.w ∧
  (∀ i ≤ a.publish.stop.entered,
    |(a.w i).re-(a.t.z i).re| < spacing a.d.format (a.t.z i).re ∧
    |(a.w i).im-(a.t.z i).im| < spacing a.d.format (a.t.z i).im)

theorem contract (a : Completed choice) : Contract a :=
  ⟨a.respects,a.path.target,a.path.counts.2,rfl,fun i hi => (a.rows i hi).bound⟩

/-- At any published row compare with conversion of the same starting
engine at full width. No equality of stopping decisions is assumed.
A comparison with a differently rounded engine has no such guarantee. -/
theorem Completed.comparison (a : Completed choice) {i : ℕ}
    (entered : i ≤ a.publish.stop.entered) {plain : ℂ}
    (realPart : SampleConversion.convert a.d.format (a.t.z i).re = some plain.re)
    (imagPart : SampleConversion.convert a.d.format (a.t.z i).im = some plain.im) :
    |(a.w i).re - plain.re| <
      (1+projectionFactor a.d.format)*spacing a.d.format (a.t.z i).re ∧
    |(a.w i).im - plain.im| <
      (1+projectionFactor a.d.format)*spacing a.d.format (a.t.z i).im := by
  have h := (a.rows i entered).bound
  exact ⟨comparison_gap h.1 realPart,comparison_gap h.2 imagPart⟩

/-- The last observed sample can be inside a final block. If the
completed path ends at or before that stop, only its observed suffix
earns skip credit. Extra ordinary work includes lookahead, replays
and recapture. Fit work must be priced separately. -/
theorem Completed.net (a : Completed choice)
    (through : a.finalPoint.index ≤ a.publish.stop.entered)
    {extra actual : ℕ} (charge : actual = a.engines.length + extra) :
    let mapped := a.mapped + (a.publish.stop.entered - a.finalPoint.index)
    a.publish.stop.entered = a.engines.length + mapped ∧
    (actual < a.publish.stop.entered ↔ extra < mapped) := by
  have count := a.path.counts.2
  dsimp only
  constructor <;> omega

/-- With three products per MT3 update the initial parameter load
must be excluded on both sides. This is an exact break-even test
for numbers of real multiplies, with no assertion about time. -/
theorem Completed.mt3_cost (a : Completed (.pin .team))
    (through : a.finalPoint.index ≤ a.publish.stop.entered) (extra training : ℕ) :
    3 * (a.engines.length - 1 + extra) + training < 3 * (a.publish.stop.entered - 1) ↔
      3 * extra + training < 3 * (a.mapped + (a.publish.stop.entered - a.finalPoint.index)) := by
  have count := a.path.counts.2
  have live := a.path.target
  have pos : 0 < a.engines.length := by
    cases e : a.engines <;> simp_all only [List.getLast?_nil, List.length_cons,
      Nat.zero_lt_succ, reduceCtorEq]
  omega

/-- Cost of a completed run with a reconstructed prefix. Each of the
s nonempty intervals supplies its own seed, so p captured rows charge
p-s recurrence updates. Count the fragment up to the actual stop, even
when the proposed endpoint is never consumed. The common weight is
a per-update accounting unit (for example three CPU scalar products),
not a claim of uniform latency across precisions or arithmetic engines.
Charge training and any other overhead separately in those units. -/
theorem Completed.discovery_cost (a : Completed choice)
    (through : a.finalPoint.index ≤ a.publish.stop.entered)
    {p s : ℕ} (cover : s ≤ p) (extra overhead : ℕ)
    (weight : ℕ) :
    let covered := a.mapped + (a.publish.stop.entered - a.finalPoint.index)
    weight * (a.engines.length-1 + (p-s) + extra) + overhead <
        weight * (a.publish.stop.entered-1) ↔
      weight * (p + extra) + overhead < weight * (covered + s) := by
  have count := a.path.counts.2
  have live := a.path.target
  have seed : 0 < a.engines.length := by
    cases e : a.engines <;> simp_all only [List.getLast?_nil, List.length_cons,
      Nat.zero_lt_succ, reduceCtorEq]
  intro covered
  have parts : a.publish.stop.entered-1 = a.engines.length-1 + covered := by
    dsimp only [covered]
    omega
  have rebuild : p + extra = p-s + extra + s := by omega
  rw [parts, rebuild, Nat.add_assoc (a.engines.length-1)]
  simp only [Nat.mul_add]
  omega

/-- All six menu options deliver the same *kind* of guarantee. The
actual words and actual period of different attempts need not agree. -/
theorem auto (a : Completed .auto) : Contract a := contract a
theorem st (a : Completed (.pin .st)) : Contract a := contract a
theorem mt2 (a : Completed (.pin .mt2)) : Contract a := contract a
theorem mt3 (a : Completed (.pin .team)) : Contract a := contract a
theorem direct (a : Completed (.pin .gpuDirect)) : Contract a := contract a
theorem ntt (a : Completed (.pin .ntt)) : Contract a := contract a

/-- The optional GPU reserve is rounded up once, in MPIR limbs.
It budgets two input limbs, binary64 projection, the shared arithmetic
charge, inverse-square allocation and two interpolation limbs. -/
def guardBits (n : ℕ) : ℕ := (128+53+12+2*n.size+128+63)/64*64

theorem guard_size (n : ℕ) :
    64 ∣ guardBits n ∧ 128+53+12+2*n.size+128 ≤ guardBits n ∧
    guardBits n < 128+53+12+2*n.size+128+64 := by
  unfold guardBits
  exact ⟨dvd_mul_left _ _,by omega,by omega⟩

/-- Evaluate the proposal on the entire uint64 range without computing
n+1 in a machine word. The rendering limits themselves stop at 2^31-2
and 2^63-2. Eligibility and allocation checks run separately. -/
theorem guard_u64 (n : ℕ) (fits : n < 2^64) :
    guardBits n = if n < 2^31 then 384 else if n < 2^63 then 448 else 512 := by
  have lo : n.size ≤ 31 ↔ n < 2^31 := Nat.size_le
  have hi : n.size ≤ 63 ↔ n < 2^63 := Nat.size_le
  have cap : n.size ≤ 64 := Nat.size_le.mpr fits
  unfold guardBits
  split_ifs <;> omega

/-- Separate the guarded recurrence's allowance from the extra room for
new endpoint error. The latter is capped even when a large custom reserve
is supplied. Saturating subtraction is essential for Off and small inputs. -/
def recurrenceBits (n : ℕ) : ℕ := 128+53+12+2*n.size

def interpolationBits (n extra : ℕ) : ℕ := min 128 (extra - recurrenceBits n)

def limbCeil (bits : ℕ) : ℕ := (bits+63)/64*64

theorem limbCeil_spec (bits : ℕ) :
    64 ∣ limbCeil bits ∧ bits ≤ limbCeil bits ∧ limbCeil bits < bits+64 := by
  unfold limbCeil
  exact ⟨dvd_mul_left _ _,by omega,by omega⟩

theorem interpolation_spend (n extra : ℕ) :
    interpolationBits n extra ≤ 128 ∧
    interpolationBits n extra ≤ extra ∧
    (extra ≤ recurrenceBits n → interpolationBits n extra = 0) ∧
    (recurrenceBits n ≤ extra → recurrenceBits n + interpolationBits n extra ≤ extra) := by
  unfold interpolationBits
  omega

theorem auto_spend (n : ℕ) : interpolationBits n (guardBits n) = 128 := by
  have := (guard_size n).2.1
  unfold interpolationBits recurrenceBits
  omega

inductive GuardMode where
  | auto | off | custom (bits : ℕ)
  deriving DecidableEq

/-- Start is the product already chosen at the base width. The caller
supplies hardware availability and the planner's product and transform
compatibility. We model a valid base before deciding whether to add bits. -/
structure GuardRequest where
  base : ℕ
  iterations : ℕ
  start : Engine
  manualBase : Bool
  sameProduct : Bool
  sameTransform : Bool

def fitsStart (e : Engine) (width : ℕ) : Bool :=
  match e with
  | .gpuDirect => decide (width ≤ 4096*32)
  | .ntt => decide (width ≤ 524288*32)
  | _ => decide (width ≤ 64000000)

def GuardRequest.canWiden (r : GuardRequest) : Bool :=
  let width := r.base + guardBits r.iterations
  !r.manualBase && (r.start == .gpuDirect || r.start == .ntt) &&
    decide (12288 ≤ r.base ∧ 49152 ≤ r.iterations) &&
    fitsStart r.start width && r.sameProduct &&
    decide (storageWords r.base = storageWords width) &&
    (r.start != .ntt || r.sameTransform)

def GuardRequest.plan (r : GuardRequest) (mode : GuardMode) : Option (Engine × ℕ) :=
  match mode with
  | .off => some (r.start,r.base)
  | .auto => some (r.start,r.base + if r.canWiden then guardBits r.iterations else 0)
  | .custom bits =>
    let width := r.base + limbCeil bits
    if bits != 0 && fitsStart r.start width then some (r.start,width) else none

theorem start_preserved {r : GuardRequest} {mode : GuardMode} {e : Engine} {w : ℕ}
    (valid : r.plan mode = some (e,w)) : e = r.start ∧ r.base ≤ w := by
  cases mode <;> simp [GuardRequest.plan] at valid <;> grind

theorem auto_manual (r : GuardRequest) (manual : r.manualBase = true) :
    r.plan .auto = some (r.start,r.base) := by
  simp [GuardRequest.plan,GuardRequest.canWiden,manual]

theorem auto_geometry (r : GuardRequest) {w : ℕ}
    (chosen : r.plan .auto = some (r.start,w)) (wider : r.base < w) :
    w = r.base + guardBits r.iterations ∧
    fitsStart r.start w = true ∧ r.sameProduct = true ∧
    storageWords r.base = storageWords w ∧ (r.start = .ntt → r.sameTransform = true) := by
  by_cases enabled : r.canWiden = true
  · simp [GuardRequest.plan,enabled] at chosen
    subst w
    simp [GuardRequest.canWiden] at enabled
    grind
  · simp [GuardRequest.plan,enabled] at chosen
    omega

/-- A large custom value can cross a workspace or transform boundary.
An unsupported start has no plan, even if another product could fit. -/
theorem custom_plan (r : GuardRequest) (b : ℕ) (pos : 0 < b) :
    r.plan (.custom b) = some (r.start,r.base + limbCeil b) ↔
      fitsStart r.start (r.base + limbCeil b) = true := by
  simp [GuardRequest.plan, Nat.ne_of_gt pos]

/-- Even a partial reserve cannot increase the local noise charge over
the base grid. Only a sufficient reserve yields the stronger bound below. -/
theorem spend_monotone (p n b : ℕ) :
    (2:ℝ)^(interpolationBits n b) * ReturnMapAccuracy.noise (p+b) (p+b) ≤
      ReturnMapAccuracy.noise p p := by
  have := (interpolation_spend n b).2.1
  unfold ReturnMapAccuracy.noise
  rw [← zpow_natCast, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0),
    zpow_le_zpow_iff_right₀ (by norm_num : (1:ℝ) < 2)]
  omega

/-- The constant part of a new error allowance. The *actual* transport
through the disk, earlier data errors, and rounding in the bounds still
have to be accounted for separately. Here a is a spend, not a width. -/
def guardCharge (p b a : ℕ) : ℝ :=
  (2:ℝ)^a * ReturnMapAccuracy.noise (p+b) (p+b)

theorem guardCharge_pos (p b a : ℕ) : 0 < guardCharge p b a := by
  unfold guardCharge ReturnMapAccuracy.noise
  positivity

/-- Exact cost of the stated local target. Its 128 input bits, 53
projection bits and the choice of inverse-square allocation are inputs
to the analysis, not necessary conditions for a particular orbit. -/
theorem guard_charge_iff (p n b a : ℕ) :
    guardCharge p b a ≤ (2:ℝ)^(-((p:ℤ)+128+53+2*n.size)) ↔
      recurrenceBits n + a ≤ b := by
  unfold guardCharge recurrenceBits ReturnMapAccuracy.noise
  rw [← zpow_natCast, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0),
    zpow_le_zpow_iff_right₀ (by norm_num : (1:ℝ) < 2)]
  omega

theorem reserve_noise (p n b : ℕ) (sufficient : recurrenceBits n ≤ b) :
    (2:ℝ)^(interpolationBits n b) * ReturnMapAccuracy.noise (p+b) (p+b) ≤
      (2:ℝ)^(-((p:ℤ)+128+53+2*n.size)) := by
  exact (guard_charge_iff p n b _).mpr ((interpolation_spend n b).2.2.2 sufficient)

/-- Among whole-limb reserves the automatic proposal is the smallest
one that can fund the entire interpolation allowance at this target. -/
theorem guard_minimal (p n b : ℕ) (aligned : 64 ∣ b) :
    guardCharge p b 128 ≤ (2:ℝ)^(-((p:ℤ)+128+53+2*n.size)) ↔
      guardBits n ≤ b := by
  obtain ⟨k,rfl⟩ := aligned
  rw [guard_charge_iff]
  unfold recurrenceBits guardBits
  omega

theorem spend_maximal (p n b a : ℕ) (enough : recurrenceBits n ≤ b) :
    a ≤ 128 ∧ guardCharge p b a ≤ (2:ℝ)^(-((p:ℤ)+128+53+2*n.size)) ↔
      a ≤ interpolationBits n b := by
  rw [guard_charge_iff]
  unfold interpolationBits
  omega

/-- The extra logarithm buys a remaining factor of at least N+1
after N errors, each transported to a common sensitivity envelope. -/
theorem charge_sum (p n b a k : ℕ) (funded : recurrenceBits n + a ≤ b) (count : k ≤ n) :
    (k:ℝ) * guardCharge p b a ≤ (2:ℝ)^(-((p:ℤ)+128+53)) / ((n:ℝ)+1) := by
  have lo : (n:ℝ) + 1 ≤ (2:ℝ)^n.size := by
    exact_mod_cast Nat.succ_le_of_lt (Nat.lt_size_self n)
  have small : (k:ℝ) ≤ (2:ℝ)^n.size :=
    (show (k:ℝ) ≤ n by exact_mod_cast count).trans ((le_add_of_nonneg_right zero_le_one).trans lo)
  have pos := (guardCharge_pos p b a).le
  rw [le_div_iff₀ (by positivity), mul_right_comm]
  calc
    _ ≤ ((2:ℝ)^n.size * 2^n.size) * (2:ℝ)^(-((p:ℤ)+128+53+2*n.size)) :=
      mul_le_mul (mul_le_mul small lo (by positivity) (by positivity))
        ((guard_charge_iff p n b a).mpr funded) pos (by positivity)
    _ = _ := by
      rw [← pow_add, ← zpow_natCast, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
      congr 1
      omega

/-- How conservative is rounding N+1 to a power of two? Keeping the
same full interpolation spend and final margin, the exact summed
test is an integer product against a power of two. It never needs
to be evaluated in a machine word by the renderer. -/
theorem summed_charge_iff (p n b : ℕ) :
    (n:ℝ) * guardCharge p b 128 ≤ (2:ℝ)^(-((p:ℤ)+128+53)) / ((n:ℝ)+1) ↔
      (n:ℝ) * ((n:ℝ)+1) ≤ (2:ℝ)^((b:ℤ)-321) := by
  rw [le_div_iff₀ (by positivity), mul_right_comm, ← le_div_iff₀ (guardCharge_pos p b 128)]
  unfold guardCharge ReturnMapAccuracy.noise
  rw [← zpow_natCast, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0),
    ← zpow_sub₀ (by norm_num : (2:ℝ) ≠ 0)]
  rw [min_self, show -((p:ℤ)+128+53) - (↑(128:ℕ)+(12-↑(p+b))) = (b:ℤ)-321 by omega]

/-- With N positive the rounded proposal before limb alignment wastes
at most one bit compared to funding the exact sum. The division into
input, projection, noise and interpolation bits is held fixed. -/
theorem guard_bit_slack {p n b : ℕ} (live : 0 < n)
    (paid : (n:ℝ) * guardCharge p b 128 ≤ (2:ℝ)^(-((p:ℤ)+128+53)) / ((n:ℝ)+1)) :
    recurrenceBits n + 128 ≤ b + 1 := by
  have width : 0 < n.size := by
    by_contra! h
    have := Nat.size_le.mp h
    norm_num at this
    omega
  have low : 2^(n.size-1) ≤ n := by
    by_contra! h
    have := Nat.size_le.mpr h
    omega
  have bound : (2:ℝ)^(n.size-1) ≤ n := by exact_mod_cast low
  have strict : (2:ℝ)^(n.size-1) * 2^(n.size-1) < 2^((b:ℤ)-321) := by
    apply lt_of_lt_of_le _ ((summed_charge_iff p n b).mp paid)
    exact (mul_self_le_mul_self (by positivity) bound).trans_lt
      (mul_lt_mul_of_pos_left (by linarith) (by positivity))
  rw [← pow_add, ← zpow_natCast, zpow_lt_zpow_iff_right₀ (by norm_num : (1:ℝ) < 2)] at strict
  unfold recurrenceBits
  omega

/-- In the uint64 range, the one-bit slack can cost an additional
limb only at bit widths 32 and 64. In particular, neither renderer
ceiling can be funded with a smaller aligned reserve. -/
theorem guard_limb_slack {p n b : ℕ} (live : 0 < n) (fits : n < 2^64) (aligned : 64 ∣ b)
    (paid : (n:ℝ) * guardCharge p b 128 ≤ (2:ℝ)^(-((p:ℤ)+128+53)) / ((n:ℝ)+1)) :
    guardBits n ≤ b ∨ (guardBits n = b + 64 ∧ (n.size = 32 ∨ n.size = 64)) := by
  have limit := guard_bit_slack live paid
  have cap : n.size ≤ 64 := Nat.size_le.mpr fits
  have width : 0 < n.size := by
    by_contra! h
    have := Nat.size_le.mp h
    norm_num at this
    omega
  unfold recurrenceBits at limit
  unfold guardBits
  omega

/-- If the transported scale fits the actual component binade (with the
two input limbs), the *new* error after all k stages occupies at most
one (N+1)-st of that component's ULP. Neither the conversion error nor
the independent losses are included. Tiny components need not qualify. -/
theorem charge_spacing {p n b a k : ℕ} {g y : ℝ} (fmt : SampleConversion.Format)
    (funded : recurrenceBits n + a ≤ b) (count : k ≤ n)
    (scale : g ≤ (2:ℝ)^((p:ℤ)+128+SampleConversion.exponent y)) :
    g * ((k:ℝ) * guardCharge p b a) ≤ spacing fmt y / ((n:ℝ)+1) := by
  have pos := guardCharge_pos p b a
  refine (mul_le_mul scale (charge_sum p n b a k funded count) (by positivity)
    (by positivity)).trans ?_
  rw [← mul_div_assoc, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
  apply div_le_div_of_nonneg_right _ (by positivity)
  refine le_trans ?_ (HierarchicalReturnMap.spacing_lower (le_refl (SampleConversion.exponent y)))
  apply zpow_le_zpow_right₀ (by norm_num)
  unfold HierarchicalReturnMap.digits
  split <;> omega

/-- A guarded stage separates the unscaled loss (including floors and
outward rounding) from the new interpolation error. For an interpolated
jump the scale bounds prefix gain times disk sensitivity. An ordinary
stage can put its entire local loss on the unscaled side. -/
structure GuardStage where
  stage : ReturnMapHorizon.Stage
  scale : ℝ
  scale_nonneg : 0 ≤ scale

namespace GuardStage

def charged (p b a : ℕ) (s : GuardStage) : ReturnMapHorizon.Stage :=
  { s.stage with
    loss := s.stage.loss + s.scale * guardCharge p b a
    loss_nonneg := add_nonneg s.stage.loss_nonneg
      (mul_nonneg s.scale_nonneg (guardCharge_pos p b a).le) }

/-- Split one affine push into inherited cost and sensitivity to the
fixed charge. The unscaled loss is paid even when the scale vanishes. -/
theorem split_push (p b a : ℕ) (s : GuardStage) (base w : ℝ) :
    (charged p b a s).push (base + w * guardCharge p b a) =
      s.stage.push base + (s.stage.gain*w + s.scale) * guardCharge p b a := by
  unfold ReturnMapHorizon.Stage.push charged
  ring

/-- Invert the strict test without dividing by a sensitivity, which
may be zero. A cancellation with no remaining room stays inadmissible. -/
theorem room_iff (p b a : ℕ) (base weight cap : ℝ) :
    base + weight * guardCharge p b a < cap ↔
      weight < (cap-base) * (2:ℝ)^((p:ℤ)+b-12-a) := by
  have eq : guardCharge p b a = ((2:ℝ)^((p:ℤ)+b-12-a))⁻¹ := by
    unfold guardCharge ReturnMapAccuracy.noise
    rw [← zpow_natCast, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), ← zpow_neg]
    congr 1
    omega
  rw [eq, add_comm, ← lt_sub_iff_add_lt, ← div_eq_mul_inv, div_lt_iff₀ (by positivity)]

/-- These two degenerate cases cannot be tested by taking a logarithm.
An uncharged row checks only the unscaled radius. No finite width can
undo an exhausted margin while that radius is held fixed. -/
theorem uncharged_iff (bits : ℤ) (base cap : ℝ) :
    0 < (cap-base) * (2:ℝ)^bits ↔ base < cap := by
  rw [mul_pos_iff_of_pos_right (by positivity), sub_pos]

theorem exhausted (bits : ℤ) {base weight cap : ℝ} (used : cap ≤ base) (pos : 0 ≤ weight) :
    ¬ weight < (cap-base) * (2:ℝ)^bits :=
  not_lt.mpr ((mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr used) (by positivity)).trans pos)

/-- Exact bit threshold at any one row with a positive remaining
margin and a nonzero transported weight. The strict inequality needs
the next integer even at an exact power of two. -/
theorem required_bits (bits : ℤ) {base weight cap : ℝ} (room : base < cap) (pos : 0 < weight) :
    weight < (cap-base) * (2:ℝ)^bits ↔ Int.log 2 (weight / (cap-base)) + 1 ≤ bits := by
  have hp := sub_pos.mpr room
  rw [mul_comm, ← div_lt_iff₀ hp, ← not_le]
  have log := Int.zpow_le_iff_le_log (x := bits) (by decide : (1:ℕ) < 2) (div_pos pos hp)
  norm_num at log
  rw [log]
  omega

/-- Propagate two scalar recurrences along the *same* sequence of
ordinary rows and jumps. The weight includes every previous charge,
even where the current projected word has a comfortable margin. -/
def Fits (bits : ℤ) (limit : ℝ) : List GuardStage → ℝ → ℝ → Prop
  | [], base, w => w < (limit-base) * (2:ℝ)^bits
  | s::ss, base, w =>
    w < (s.stage.cap-base) * (2:ℝ)^bits ∧
    Fits bits limit ss (s.stage.push base) (s.stage.gain*w + s.scale)

/-- Necessary and sufficient for this fixed affine envelope, with all
intermediate tests. Changing arithmetic width can itself change the
envelopes, so the equivalence is for a supplied path. -/
theorem fits_iff (p b a : ℕ) (path : List GuardStage) (base w limit : ℝ) :
    ReturnMapHorizon.Admits (path.map (charged p b a)) (base + w * guardCharge p b a) limit ↔
      Fits ((p:ℤ)+b-12-a) limit path base w := by
  induction path generalizing base w with
  | nil => exact room_iff p b a base w limit
  | cons s ss ih =>
    rw [List.map_cons, ReturnMapHorizon.Admits, split_push, ih, Fits, room_iff]
    rfl

/-- The exact path test also applies with zero extra bits and to a
partial reserve. At zero initial weight it reproduces the backward
budget for the charged path. -/
theorem budget_iff (p b a : ℕ) (path : List GuardStage) (seed limit : ℝ) (pos : 0 ≤ seed) :
    seed < ReturnMapHorizon.backward (path.map (charged p b a)) limit ↔
      Fits ((p:ℤ)+b-12-a) limit path seed 0 := by
  rw [ReturnMapHorizon.budget_iff _ pos]
  simpa using fits_iff p b a path seed 0 limit

/-- Use the computed bit thresholds and the actual component gates to
certify the final word, retaining every earlier guard in the passage. -/
theorem checked_chain {p b a i : ℕ} {path : List GuardStage} {limit seed : ℝ}
    {x z word : ℂ} {ok : Prop} {st : ℕ → ℂ} {fmt : SampleConversion.Format}
    (input : ‖x‖ ≤ seed)
    (room : Fits ((p:ℤ)+b-12-a) limit path seed 0)
    (trace : ReturnMapHorizon.Passage (path.map (charged p b a)) x (z - st i) ok)
    (real : HierarchicalReturnMap.Bounded fmt z.re limit word.re)
    (imag : HierarchicalReturnMap.Bounded fmt z.im limit word.im) :
    Published fmt st i word ∧ ok := by
  have pass := (budget_iff p b a path seed limit ((norm_nonneg _).trans input)).mpr room
  obtain ⟨_,err,guards⟩ := trace.complete input pass
  exact ⟨.checked (.ordinary (.mapped (.record err.le)) real imag),guards⟩

/-- A simpler sufficient condition uses the largest single charge
transported to the current row. The max recurrence needs no forecast
of subsequent returns, and handles zero gain without an inverse. -/
def Headroom (allowance limit : ℝ) : List GuardStage → ℝ → ℝ → Prop
  | [], base, g => base + g * allowance < limit
  | s::ss, base, g => base + g * allowance < s.stage.cap ∧
    Headroom allowance limit ss (s.stage.push base) (max (s.stage.gain*g) s.scale)

theorem headroom_admits {p n b a : ℕ} (funded : recurrenceBits n + a ≤ b)
    {path : List GuardStage} {limit base w g : ℝ} {k : ℕ}
    (length : k + path.length ≤ n) (nonneg : 0 ≤ g) (prior : w ≤ (k:ℝ) * g)
    (room : Headroom ((2:ℝ)^(-((p:ℤ)+128+53))/((n:ℝ)+1)) limit path base g) :
    ReturnMapHorizon.Admits (path.map (charged p b a)) (base + w * guardCharge p b a) limit := by
  have paid (k : ℕ) (w g : ℝ) (le : k ≤ n) (pos : 0 ≤ g) (hw : w ≤ (k:ℝ)*g) :
      w * guardCharge p b a ≤ g * ((2:ℝ)^(-((p:ℤ)+128+53))/((n:ℝ)+1)) := by
    refine (mul_le_mul_of_nonneg_right hw (guardCharge_pos p b a).le).trans ?_
    rw [mul_comm (k:ℝ), mul_assoc]
    exact mul_le_mul_of_nonneg_left (charge_sum p n b a k funded le) pos
  induction path generalizing k base w g with
  | nil =>
    exact (add_le_add_right (paid k w g (by omega) nonneg prior) base).trans_lt room
  | cons s ss ih =>
    rw [Headroom] at room
    rw [List.map_cons, ReturnMapHorizon.Admits]
    refine ⟨(add_le_add_right (paid k w g (by omega) nonneg prior) base).trans_lt room.1, ?_⟩
    rw [split_push]
    refine ih (k := k+1) (by simp only [List.length_cons] at length; omega)
      (s.scale_nonneg.trans (le_max_right _ _)) ?_ room.2
    rw [Nat.cast_add, Nat.cast_one, add_mul, one_mul]
    refine add_le_add ?_ (le_max_right _ _)
    refine (mul_le_mul_of_nonneg_left prior s.stage.gain_nonneg).trans ?_
    rw [mul_left_comm]
    exact mul_le_mul_of_nonneg_left (le_max_left _ _) (Nat.cast_nonneg _)

/-- Apply the reserve to a trace of checked ordinary steps and map
passages, including all their interior and stopping obligations.
Uncharged errors and the true margins still belong to that trace. -/
theorem guarded_chain {p n b : ℕ} {path : List GuardStage} {limit seed : ℝ}
    {x y : ℂ} {ok : Prop} (enough : recurrenceBits n ≤ b) (length : path.length ≤ n)
    (input : ‖x‖ ≤ seed)
    (room : Headroom ((2:ℝ)^(-((p:ℤ)+128+53))/((n:ℝ)+1)) limit path seed 0)
    (trace : ReturnMapHorizon.Passage (path.map (charged p b (interpolationBits n b))) x y ok) :
    ‖y‖ < limit ∧ ok := by
  have safe := headroom_admits (p := p) (k := 0) (w := 0) (path := path)
    ((interpolation_spend n b).2.2.2 enough) (by simpa using length) le_rfl (by simp) room
  rw [zero_mul, add_zero] at safe
  exact (trace.complete input
    ((ReturnMapHorizon.budget_iff _ ((norm_nonneg _).trans input)).mpr safe)).2

end GuardStage

/-- A width alone cannot guarantee publication. Even *below* the
unspent local error bound one can inject a perturbation at the repelling
fixed point of c = -2 which reaches two HDR64 spacings after n more
exact steps. This tests the limits of the bound, not the actual rounding
of the exactly representable orbit. The hypothetical error is positive. -/
theorem guard_obstruction (p b n : ℕ) (long : p+b ≤ 2*n+61) :
    ∃ e : ℝ, 0 < e ∧ e < guardCharge p b 0 ∧
      ∀ word : ℝ, |word - (2 + ReturnMapDelayed.delta e n)| < ReturnMapDelayed.spacing →
        ReturnMapDelayed.spacing < |word - 2| := by
  let e : ℝ := 2^(-((2:ℤ)*n+50))
  have pos : 0 < e := by unfold e; positivity
  refine ⟨e,pos,?_,?_⟩
  · unfold e guardCharge ReturnMapAccuracy.noise
    rw [pow_zero, one_mul, zpow_lt_zpow_iff_right₀ (by norm_num : (1:ℝ)<2)]
    omega
  · have final : (4:ℝ)^n * e = 2 * ReturnMapDelayed.spacing := by
      unfold e
      rw [show (4:ℝ) = 2^2 by norm_num, ← pow_mul, ← zpow_natCast,
        ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0),
        show ((↑(2*n):ℤ) + -((2:ℤ)*n+50)) = -50 by omega]
      norm_num [ReturnMapDelayed.spacing]
    have reach := (ReturnMapDelayed.bracket pos.le n
      (by rw [final]; norm_num [ReturnMapDelayed.spacing])).1
    rw [final] at reach
    intro word close
    exact lt_of_lt_of_le (by linarith only [(abs_lt.mp close).1, reach]) (le_abs_self _)

/-- Consider the analytic term in log₂ units in the selection model.
At any proposed order k, the j-th closest observation is at least as
close as the j-th closest member of a particular k-subset. Consequently
the screen may rule out all orders through a ceiling without evaluating
their denominators. This is an exact-real comparison of the *estimates*.
It makes no claim that the floating forecasts are directed bounds. -/
theorem nearest_screen {cap : ℕ} {near : ℕ → ℝ}
    {initial limb limit : ℝ} (available : ℕ → Prop)
    (short : ∀ k ≤ cap, available k →
      limit ≤ initial + (∑ j ∈ Finset.range k, near j) + limb)
    (k : ℕ) (le : k ≤ cap) (ok : available k)
    (proposal : ℕ → ℝ) (ordered : ∀ j < k, near j ≤ proposal j)
    (data : ℝ) :
    ¬ max (initial + ∑ j ∈ Finset.range k, proposal j) data + limb < limit := by
  have rows : (∑ j ∈ Finset.range k, near j) ≤ ∑ j ∈ Finset.range k, proposal j :=
    Finset.sum_le_sum fun j hj => ordered j (Finset.mem_range.mp hj)
  exact not_lt.mpr ((short k le ok).trans
    (add_le_add_left ((add_le_add_right rows initial).trans (le_max_left _ _)) limb))

/-- A fit has one observation at zero and k nonzero observations. Every
nonzero term multiplies both a numerator and a denominator by k factors.
A higher search ceiling adds no factors to a previously selected fit. -/
def endpointProducts (k : ℕ) : ℕ := 2 * k * k

theorem endpoint_work {k : ℕ} (cap : k ≤ 32) :
    endpointProducts k ≤ 2048 ∧
    (k ≤ 16 → endpointProducts k ≤ 512) ∧ (k ≤ 8 → endpointProducts k ≤ 128) := by
  have grow : ∀ b, k ≤ b → endpointProducts k ≤ 2*b*b :=
    fun b h => Nat.mul_le_mul (Nat.mul_le_mul_left 2 h) h
  exact ⟨grow 32 cap,grow 16,grow 8⟩

/-- A successful small proposal keeps priority when fallback tiers are
enabled. This assertion concerns proposal order, not numerical acceptance. -/
def tiered {α : Type} (small medium large : Option α) : Option α :=
  small.or (medium.or large)

theorem earlier_first {α : Type} (a : α) (b c : Option α) :
    tiered (some a) b c = some a ∧ tiered none (some a) c = some a := by
  simp [tiered]

/-- Independent of completion order, a stride partitions all term indices
between the participating workers, including the calling thread. -/
theorem worker_partition (i workers : ℕ) (pos : 0 < workers) :
    i % workers < workers ∧ i % workers + workers * (i / workers) = i ∧
    ∀ lane step, lane < workers → lane + workers*step = i → lane = i % workers := by
  refine ⟨Nat.mod_lt i pos,Nat.mod_add_div i workers,?_⟩
  intro lane step lt h
  rw [← h, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt]

/-- Even after allocating all 128 interpolation bits, the full-grid
noise charge fits the input, projection and inverse-square reserves.
This is an allowance, not a lower bound on the actual terminal value. -/
theorem guarded_noise (p n : ℕ) :
    (2:ℝ)^128 * ReturnMapAccuracy.noise (p+guardBits n) (p+guardBits n) ≤
      (2:ℝ)^(-((p:ℤ)+128+53+2*n.size)) := by
  exact (guard_minimal p n _ (guard_size n).1).mpr le_rfl

/-- The two node pools are untrusted. Either can supply the actual
nodes and arithmetic enclosures below. The *measured* extra radius,
including the analytic remainder, must fit the accommodation. A
successful projection alone does not discharge the continuation. -/
theorem guarded_interpolation {p n i b : ℕ} {s : Finset ℂ} {f : ℂ → ℂ}
    {trajectory : ℕ → ℂ} {fmt : SampleConversion.Format} {t h z word y : ℂ}
    {R D A B e r extra scale limit : ℝ} {path : List ReturnMapHorizon.Stage} {ok : Prop}
    (zero : (0:ℂ) ∈ s) (pos : 0 < R) (target : ‖t‖ ≤ R)
    (nodes : ∀ j ∈ s, ‖j‖ ≤ R/2)
    (disk : InterpolatedReturnMap.Disk R f h (trajectory i) t D A B e)
    (data : InterpolatedReturnMap.Accumulate f s t (s.erase 0) z r)
    (analytic : r + D * ∏ j ∈ s, (2*‖t-j‖/R) ≤ extra)
    (nonneg : 0 ≤ scale)
    (sufficient : recurrenceBits n ≤ b)
    (fits : extra ≤ scale * (2^(interpolationBits n b) * ReturnMapAccuracy.noise (p+b) (p+b)))
    (real : HierarchicalReturnMap.Bounded fmt z.re (extra + (A*e+B)) word.re)
    (imag : HierarchicalReturnMap.Bounded fmt z.im (extra + (A*e+B)) word.im)
    (room : scale * (2:ℝ)^(-((p:ℤ)+128+53+2*n.size)) + (A*e+B) <
      ReturnMapHorizon.backward path limit)
    (suffix : ReturnMapHorizon.Passage path (z-trajectory i) y ok) :
    Published fmt trajectory i word ∧ ‖y‖ < limit ∧ ok := by
  obtain ⟨err,pub⟩ := InterpolatedReturnMap.endpoint zero pos target nodes disk data
    analytic le_rfl real imag
  have spend := fits.trans (mul_le_mul_of_nonneg_left (reserve_noise p n b sufficient) nonneg)
  exact ⟨pub,(suffix.complete err ((add_le_add_left spend _).trans_lt room)).2⟩

/-- Copy the already represented input into the wider state, keeping
the starting engine. The word and stopping contract compares against
the widened ordinary recurrence. It asserts no identity with the old
narrow recurrence at a cancellation. -/
theorem guarded_contract (a : Completed choice) (original : FullReference)
    (wide : original.p.limbs ≤ a.t.p.limbs)
    (x : a.t.inputX = original.c.x.val) (y : a.t.inputY = original.c.y.val)
    (engine : a.t.engine = original.engine) :
    a.t.c.value = original.c.value ∧
    a.engines.getLast? = some original.engine ∧ Contract a := by
  refine ⟨?_,a.path.target.trans (congrArg some engine),contract a⟩
  apply Complex.ext
  · exact MPIR.set_exact_of_fits (by have := original.c.x.property; omega) (x ▸ a.t.copyX)
  · exact MPIR.set_exact_of_fits (by have := original.c.y.property; omega) (y ▸ a.t.copyY)


/-- This theorem continues the very same path through the storage plan,
upload and LA row reader to each counter. The evidence in Plane concerns
the control calculation on the delivered samples, never the packed output. -/
theorem end_to_end (a : Completed choice) {b : ℕ} {p : Packet a.publish b} {d : Upload p}
    {route : PixelRoutes.Route} {v : Viewport} {cap stride : ℕ}
    (plane : HybridPipeline.Plane d route v cap)
    (rows : Lossless.Storage b route.bits) (wide : v.columns ≤ stride) (buffer : ℕ → ℕ)
    (write : ∀ (x : Fin v.columns) (y : Fin v.rows),
      buffer (GPU.Raster.index stride y x) = (plane.atSample rows x y).toNat) :
    Contract a ∧
    (∀ j : Fin (a.publish.stop.entered+1),
      ((OrbitStorage.readers p.plan d.send (HybridPipeline.storage route)).pixel j.val).map
        d.decode = some ((d.numeric (HybridPipeline.storage route)).data.sample j)) ∧
    plane.output rows = HybridDelivery.control p plane.renderer plane.config
      (HybridPipeline.storage route) ∧
    HybridPipeline.Result route v stride cap plane.flags buffer :=
  ⟨contract a,d.reader _,(plane.complete rows).1,plane.stored rows wide buffer write⟩

end
end FractalSharkProofs.ReferenceOrbit.HierarchicalReference
