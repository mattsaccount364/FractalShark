module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Packing
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Evidence
import Mathlib.Tactic.Ring

/-! Independent model of the cooperative planner. Separate storage, effective
words, packed digits and the FFT length. Widths above the production choice
are research candidates only. All exponents below are measured in bits. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Production
open Schedule FusedCarry ParallelCarry Spectral Products
open Montgomery (prime)

def active (storage goal : ℕ) := min storage (max (storage/2+1) (rounds goal 32))

theorem covers (s p : ℕ) (fit : p ≤ s*32) : p ≤ active s p * 32 ∧ active s p ≤ s := by
  have h := (rounds_le (by decide : 0 < 32)).mp (le_refl (rounds p 32))
  unfold active
  omega

-- Equal effective widths for both components. A zero component contributes
-- no exponent shift. A residual shift adds a full coefficient in the planner.
def span (w l gap : ℕ) := rounds (32*l) w + rounds gap w

theorem alignment (w l gap : ℕ) (pos : 0 < w) :
    span w l gap = rounds (32*l) w + gap/w + if gap%w = 0 then 0 else 1 := by
  have h := Nat.mod_add_div gap w
  have small := Nat.mod_lt gap pos
  have eq : rounds gap w = gap/w + if gap%w = 0 then 0 else 1 := by
    split
    · rw [Nat.add_zero]
      apply le_antisymm
      · rw [rounds_le pos,Nat.mul_comm]; omega
      · have e := (rounds_le pos).mp (le_refl (rounds gap w))
        rw [Nat.mul_comm (rounds gap w)] at e
        apply Nat.le_of_mul_le_mul_left _ pos
        omega
    · apply le_antisymm
      · rw [rounds_le pos, Nat.succ_mul, Nat.mul_comm]; omega
      · have e := (rounds_le pos).mp (le_refl (rounds gap w))
        rw [Nat.mul_comm (rounds gap w)] at e
        exact Nat.lt_of_mul_lt_mul_left (by omega : w*(gap/w) < w*rounds gap w)
  rw [span,eq,Nat.add_assoc]

-- For two nonzero components one gap is zero. The imaginary cross term
-- needs no more space than the larger of the two squares.
theorem support (x y : ℕ) : x+y-1 ≤ 2*max x y-1 := by omega

def tokens (limbs threads : ℕ) :=
  let parts := rounds limbs threads
  parts * (if threads/32 = 1 then 1 else rounds parts (threads/32*32))

structure Space where
  storage : ℕ
  limbs : ℕ
  gap : ℕ
  productOffset : ℕ := 0
  linearEnd : ℕ := 0
  threads : ℕ := 256
  maxStage : ℕ := 25
  valid : ℕ → Bool := fun _ => true

structure Shape where
  width : ℕ
  stage : ℕ
  words : ℕ
  deriving Repr, BEq

def trial (a : Space) (w : ℕ) : Option Shape :=
  let r := 2*span w a.limbs a.gap-1
  let s := Plan.stages (2*a.storage).log2 r
  let k := rounds (max (a.productOffset+r*w) a.linearEnd) 32 + 2
  if s ≤ a.maxStage && a.valid s && k ≤ 2^a.maxStage/2+4 &&
      tokens k a.threads ≤ 2^30 then some ⟨w,s,k⟩ else none

def select (a : Space) (w : ℕ) (enable : Bool) :=
  if enable && 1024 < 2*a.storage && 2*a.storage < 4*a.limbs-1 &&
      2*span w a.limbs a.gap-1 ≤ 2*a.storage then
    (trial a w).or (trial a 16)
  else trial a 16

-- The unsigned subplanner is retained for larger storage and for
-- comparison with the original rendering schedule.
def unsignedPlan (a : Space) :=
  let n := 2*a.storage
  let w := Packing.width n
  select a w (n ≤ Packing.limit w)

-- The terminal digit is present even when the final sign bit is zero.
-- The leader checks the last coefficient index, before centering either
-- product. A rejected trial has made no arithmetic state transition.
def balancedBucket (s : ℕ) := decide (1024 < 2*s ∧ 2*s ≤ 32768)
def balancedLimit := (prime-1)/(4*(2^24)*(2^24))
def balancedSlots (a : Space) := span 25 a.limbs a.gap

def balancedTrial (a : Space) : Option Shape :=
  let m := balancedSlots a
  let minN := 2*a.storage
  let stage := minN.log2
  let k := rounds (max (a.productOffset+(2*m+1)*25) a.linearEnd) 32 + 2
  if 2*a.storage < 4*a.limbs-1 ∧ 2*m+1 ≤ minN ∧ m < balancedLimit ∧
      stage ≤ a.maxStage ∧ a.valid stage ∧ k ≤ 2^a.maxStage/2+4 ∧
      tokens k a.threads ≤ 2^30 then some ⟨25,stage,k⟩ else none

def unguarded (a : Space) :=
  if balancedBucket a.storage then (balancedTrial a).or (trial a 16)
  else unsignedPlan a

-- One row covers the complete two-way transform up through 11 stages.
-- Wide trials can win the strict length test only at the minimum length.
-- Apply the shape guard before allocating any output or reading cache tags.
def singleBlockLimit : ℕ := 2^11

def current (a : Space) :=
  if 2*a.storage ≤ singleBlockLimit then trial a 16 else unguarded a

theorem fallback (a : Space) (w : ℕ) (on : Bool) (failure : trial a w = none) :
    select a w on = trial a 16 := by
  unfold select
  split <;> simp [failure,Option.or]

theorem planned {a : Space} {w : ℕ} {p : Shape} (ok : trial a w = some p) :
    2*span w a.limbs a.gap-1 ≤ 2^p.stage ∧ p.stage ≤ a.maxStage ∧ a.valid p.stage ∧
    p.words ≤ 2^a.maxStage/2+4 ∧ tokens p.words a.threads ≤ 2^30 := by
  unfold trial at ok
  dsimp only at ok
  split at ok
  · rename_i h
    simp only [Bool.and_eq_true,decide_eq_true_eq] at h
    cases ok
    exact ⟨((Plan.minimal _ _ _).mp le_rfl).2,h.1.1.1,h.1.1.2,h.1.2,h.2⟩
  · contradiction

/-- A linear-only step bypasses the NTT even when the cache is empty. -/
inductive Path | zero | linear | transform (shape : Shape) | rejected
  deriving Repr, BEq

def route (a : Space) (zZero cZero : Bool) :=
  if zZero then if cZero then Path.zero else .linear
  else match current a with | none => .rejected | some p => .transform p

-- Only two products can contribute at a given real index. At length 2S
-- at most S digits per input are present, including alignment padding.
def bound (s w : ℕ) := 2*s*(2^w-1)^2
def liftable (s w : ℕ) := decide (bound s w ≤ (prime-1)/2)
def candidate (s : ℕ) := [26,25,24,23,22,21,20].find? (liftable s)

theorem extremal (s w : ℕ) :
    liftable s w = true ↔ ∀ x : ℤ, x.natAbs ≤ bound s w → x.natAbs ≤ (prime-1)/2 := by
  simp only [liftable,decide_eq_true_eq]
  constructor
  · exact fun h _ hx => hx.trans h
  · intro h
    simpa using h (bound s w) (by simp)

-- The middle coefficient of twice an all-maximum digit product attains
-- the envelope. It is a worst case for unrestricted padded digits.
theorem middle (s w : ℕ) :
    2*(List.replicate s ((2^w-1)^2 : ℕ)).sum = bound s w := by
  simp [List.sum_replicate,bound,mul_assoc]

theorem boundary :
    candidate 16384 = some 24 ∧ candidate 65536 = some 23 ∧
    candidate 524288 = some 21 ∧ liftable 16384 25 = false ∧
    span 24 12288 0 = 16384 ∧ span 24 12288 1 = 16385 := by decide +kernel

/-- Substitute the stream-specific bound for the generic twelve-product
envelope. The transform must compute the stipulated scaled spectrum. -/
theorem recoverStream {s w m : ℕ} (lo : 1 ≤ s) (cap : s ≤ 25)
    (ok : liftable m w = true) (xs : List ℤ) (f : ℕ → K)
    (spec : ∀ k, f k = factor s * atRoot (root s ^ k) xs)
    (fits : xs.length ≤ 2^s) (small : Bounded xs (bound m w)) :
    recover s xs.length f = xs := by
  rw [funext spec,recover]
  apply List.ext_getElem
  · simp
  intro i _ h
  rw [List.getElem_ofFn,Layout.inversePlan_eq _ _ _ cap]
  apply lift
  · rw [inverse_scaled lo cap xs fits (h.trans_le fits),List.getElem?_eq_getElem h,Option.getD_some]
  · exact (extremal m w).mp ok _ (small _ (List.getElem_mem _))

theorem assemble {w m : ℕ} (hw : Packing.Gather w) (ok : liftable m w = true)
    (xs linear : List ℤ) (o : ℕ) (small : Bounded xs (bound m w))
    (hl : ∀ i, (word linear i).natAbs ≤ 4294967295)
    (parts : List (List ℤ)) (layout : parts.flatten = addLimbs (Packing.limbs w o xs) linear) :
    value (emit 0 parts).1 + base^parts.flatten.length * (emit 0 parts).2 =
      decode (2^w) xs * 2^o + value linear := by
  have h : ∀ x ∈ xs, x.natAbs < 2^64 := fun x hx =>
    lt_of_le_of_lt ((extremal m w).mp ok x (small x hx)) (by decide)
  rw [segmented parts (by rw [layout]; exact Packing.safe hw _ _ _ h hl) 0 (by decide),
    layout,carryAll_value,value_add,Packing.exact,add_zero]

-- Signed normalization bins require both the same sign and the same
-- exponent. Maximal cancellation is repaired even if the products fit.
def normalize (bits : ℕ) (x : ℤ) :=
  let shift := x.natAbs.log2+1-bits
  Dispatch.chop x (2^shift) * 2^shift

theorem repaired (bits : ℕ) (x : ℤ) (head error : ℤ) (h : |x-head| ≤ error) :
    let u := 2^(x.natAbs.log2+1-bits)
    (Dispatch.cell u (2^(bits-1)) head error).getD (Dispatch.chop x u) * (u : ℤ)
      = normalize bits x := by
  dsimp only
  rw [Dispatch.normalized (by positivity) (by positivity) h]
  simp [normalize]

-- Count a single collective for the chunk entry. The independent
-- derivative kernel retains the classic schedule.
def joins (nr : Bool) (dims steps : ℕ) :=
  if steps = 0 then 0 else if nr then matrixBarriers dims * steps
  else (matrixBarriers dims-3)*steps+1

theorem difference (dims n : ℕ) (d : 0 < dims) (p : 0 < n) :
    joins false dims n + (3*n-1) = joins true dims n := by
  simp only [joins, ite_eq_right p.ne',Bool.false_eq_true,ite_false,ite_true,matrix_count d]
  rw [show 2*dims+4-3 = 2*dims+1 by omega, Nat.add_mul, Nat.add_mul]
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Production
