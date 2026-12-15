module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Production
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Recovery
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ResidueTree
import Mathlib.Tactic.Ring

/-! Work ledgers for one resident grid. A row reports counts, never an
assumed conversion from instructions or stall samples to nanoseconds.
The work units of the last column are specific to each method. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Architectures
open Schedule Portfolio

-- One cooperative update. Global exchange is counted
-- in 64-bit field elements, separate from 32-bit carry words.
structure Work where
  butterflies : ℕ := 0
  products : ℕ := 0
  exchanges : ℕ := 0
  carry : ℕ := 0
  sync : ℕ := 0
  entry : ℕ := 0
  scratchBytes : ℕ := 0
  units : ℕ := 0
  gather : ℕ := 0
  widen : ℕ := 0
  deriving Inhabited, Repr

def ntt (nr : Bool) (p : Production.Shape) : Work :=
  let n := 2^p.stage
  let d := dims nr true p.stage
  let streams := if nr then 4 else 2
  let matrix := p.stage > 10
  ⟨work nr p.stage,products nr*n,exchange nr p.stage (d-1),streams*p.words,
    if matrix then matrixBarriers d - (if nr then 0 else 3) else 0,
    if matrix && !nr then 1 else 0,8*streams*n,0,if p.width > 16 then streams*p.words else 0,0⟩

-- For nonzero symmetric supports. The smaller fused paths require
-- separate prices and synchronization. Their matrix join field is zero.
def base (nr : Bool) (storage n gap : ℕ) : Option (Production.Shape × Work) := do
  let a : Production.Space := {storage,limbs := n,gap}
  let shape ← if nr then Production.trial a 16 else Production.current a
  return (shape,ntt nr shape)

-- Prices are integer femtoseconds. A makespan bound for the critical
-- instruction chain is independent from total arithmetic throughput.
structure Card where
  butterfly : ℕ
  product : ℕ
  field : ℕ
  limb : ℕ
  sync : ℕ
  special : ℕ
  gather : ℕ
  widen : ℕ
  chain : ℕ
  skew : ℕ
  spill : ℕ
  deriving Repr

def arithmetic (w : Work) (p : Card) :=
  w.butterflies*p.butterfly+w.products*p.product+w.units*p.special+
    w.gather*p.gather+w.widen*p.widen

def traffic (w : Work) (p : Card) := w.exchanges*p.field+w.carry*p.limb+p.spill

def lower (w : Work) (p : Card) :=
  max (max (arithmetic w p) (traffic w p)) p.chain + w.sync*p.sync+p.skew
def upper (w : Work) (p : Card) :=
  arithmetic w p + traffic w p + p.chain + w.sync*p.sync+p.skew

structure Batch where
  steps : ℕ
  chunks : ℕ
  setup : ℕ
  convert : ℕ
  publish : ℕ
  certify : ℕ
  failed : ℕ
  replay : ℕ
  deriving Repr

def elapsed (b : Batch) (w : Work) (p : Card) (ticks : ℕ) :=
  b.setup+b.convert+b.steps*ticks + b.chunks*w.entry*p.sync+
    b.publish+b.certify+b.failed*b.replay

theorem bracket (b : Batch) (w : Work) (p : Card) (t : ℕ)
    (h : lower w p ≤ t ∧ t ≤ upper w p) :
    elapsed b w p (lower w p) ≤ elapsed b w p t ∧
    elapsed b w p t ≤ elapsed b w p (upper w p) := by
  have := Nat.mul_le_mul_left b.steps h.1
  have := Nat.mul_le_mul_left b.steps h.2
  unfold elapsed
  omega

-- The maximum is shared by all blocks of a single compiled kernel.
-- Splitting ownership by itself cannot improve a register ceiling.
theorem resource (z d h threads budget : ℕ) :
    max z (max d h)*threads ≤ budget ↔
    z*threads ≤ budget ∧ d*threads ≤ budget ∧ h*threads ≤ budget := by
  have dist (a b : ℕ) : max a b*threads = max (a*threads) (b*threads) := by
    rcases le_total a b with h|h
    · rw [max_eq_right h,max_eq_right (Nat.mul_le_mul_right threads h)]
    · rw [max_eq_left h,max_eq_left (Nat.mul_le_mul_right threads h)]
  rw [dist,dist,max_le_iff,max_le_iff]

-- Exact robust decision under independently bounded complete result
-- times. Cross multiplication avoids rounding near the 5% boundary.
theorem balanced (r n a b R N A B : ℕ) (hr : 0 < r) (hn : 0 < n)
    (ra : r ≤ R) (nb : n ≤ N) (aa : A ≤ a) (bb : B ≤ b)
    (ok : Packing.qualifies r a n b) : Packing.qualifies R A N B := by
  have h := (of_decide_eq_true ok).2.2
  apply decide_eq_true
  refine ⟨by omega,by omega,?_⟩
  apply Nat.le_of_mul_le_mul_right _ (Nat.mul_pos hr hn)
  calc
    _ = 100*((A*r)*(N*n)+(B*n)*(R*r)) := by ring
    _ ≤ 100*((a*R)*(N*n)+(b*N)*(R*r)) := by gcongr
    _ = 100*(a*n+b*r)*(R*N) := by ring
    _ ≤ 190*r*n*(R*N) := Nat.mul_le_mul_right _ h
    _ = _ := by ring

-- Exact matrix proxy for an alternative packing experiment. Check the
-- signed bound again at the actual padded support, never at a benchmark.
def packed (a : Production.Space) : Option Production.Shape := do
  let w ← Production.candidate a.storage
  Production.select a w true

-- Conventional CRT reconstruction at level j combines two roughly
-- 2^j-word values. The direct schoolbook implementation performs width²
-- products per merge. Arithmetic over the large nodes cannot be billed
-- as one 31-bit instruction.
def treeMul : ℕ → ℕ
  | 0 => 0
  | k+1 => 2*treeMul k + (2^k)^2

theorem tree_count (k : ℕ) : 2*treeMul k + 2^k = (2^k)^2 := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [treeMul,pow_succ 2 k]
    nlinarith

def tree (bits streams : ℕ) (dual : Bool) : Work :=
  let k := rounds bits 31
  let d := Nat.clog 2 k
  let padded := 2^d
  let banks := if dual then 2 else 1
  -- Two sweeps (merge then redistribute); a dual base adds two
  -- cross-bank extensions. Leaves are padded for the allocation model.
  let stages := if dual then 4 else 2
  { sync := stages*d+2
    exchanges := streams*stages*d*padded
    units := streams*(banks*treeMul d + (if dual then 2*k*k else k))
    scratchBytes := 4*streams*banks*padded*(d+1) }

-- Tensor dot tiling by strips of 128 consecutive output diagonals.
-- For each k-slice a block computes a rectangular Toeplitz product.
-- Flatten rows as offsets 8*i, columns as j, so output 8*i+j shares
-- the same input factorization. A K=32 tile advances by 32 input bytes.
-- Include t=-120..-1 for the last row, and zero-pad both operands.
def strips (bytes : ℕ) := rounds (2*bytes-1) 128 * rounds (bytes+120) 32

theorem unfoldDot (bin i j t : ℤ) :
    (8*i+t)+(bin+j-t) = bin+8*i+j := by ring

theorem dotPacking (bytes : ℕ) :
    (2*bytes-1)*bytes ≤ strips bytes * 4096 := by
  have a := (rounds_le (by decide : 0 < 128)).mp (le_refl (rounds (2*bytes-1) 128))
  have b := (rounds_le (by decide : 0 < 32)).mp (le_refl (rounds (bytes+120) 32))
  exact (Nat.mul_le_mul a ((Nat.le_add_right bytes 120).trans b)).trans (by unfold strips; ring_nf; omega)

-- Each variant has one resident grid. These are explicit construction
-- schedules or optimistic floors, distinguished by the consumer.
inductive Kind where
  | crtTree | dualRns | sequential | byteMma | byteDot | cyclic | complementary
  | high | karatsuba | toom | redundant | spectral | split | complexFFT
  deriving Repr, BEq

def methods : List Kind :=
  [.crtTree,.dualRns,.sequential,.byteMma,.byteDot,.cyclic,.complementary,.high,
   .karatsuba,.toom,.redundant,.spectral,.split,.complexFFT]

def alternative (nr : Bool) (n gap : ℕ) (p : Production.Shape) (w : Work) (kind : Kind) : Work :=
  let outputs := if nr then 4 else 2
  -- Conventional real streams x²,y²,xy and (for Newton) four z*d products.
  let count := if nr then 7 else 3
  let bytes := 4*n
  let k := rounds (64*n+2*gap+4) 31
  let bare : Work := { carry := w.carry, sync := 2, scratchBytes := 4*w.carry }
  let half := p.stage-1
  let tail := Opportunities.wrapped n gap p.width (2^half)
  let short := ntt nr {p with stage := half}
  match kind with
  | .crtTree | .dualRns =>
    let layout := tree (64*n+2*gap+4) outputs (kind == .dualRns)
    {layout with carry := w.carry, products := count*k}
  | .sequential => {bare with sync := k+2, units := outputs*(k*(k-1)/2+k)+count*k}
  | .byteMma =>
    -- A fan-in of 1032 full K tiles fits a signed accumulator for
    -- unsigned bytes. Include the padded K range even for edge tiles.
    let partials := rounds (rounds (bytes+120) 32) 1032
    let lanes := 128*rounds (2*bytes-1) 128
    {bare with
      units := count*strips bytes
      exchanges := count*strips bytes*128
      widen := count*lanes*partials
      scratchBytes := 8*count*lanes}
  | .byteDot =>
    {bare with
      units := count*rounds (bytes*bytes) 4
      widen := count*(2*bytes-1)*Opportunities.accumulatorGroups n}
  | .cyclic => {short with units := count*triangular tail}
  | .complementary => {short with butterflies := 2*short.butterflies, products := 2*short.products, exchanges := 2*short.exchanges, sync := 2*short.sync+1, units := outputs*2^half, scratchBytes := 2*short.scratchBytes}
  | .high => {bare with units := count*(n*n-triangular (n-3))}
  | .karatsuba => {bare with units := count*3^(levels n)*(rounds n (2^levels n))^2, sync := 2*levels n+2}
  | .toom =>
    let d := Nat.clog 3 (rounds n 32)
    {bare with units := count*5^d*(rounds n (3^d))^2, sync := 2*d+2}
  | .redundant => {w with units := 3*w.carry, exchanges := w.exchanges+3*w.carry}
  | .spectral => {bare with products := w.products, units := outputs*2^p.stage}
  | .split => {w with products := (if nr then 4 else 2)*2^p.stage, units := outputs*2^p.stage}
  | .complexFFT =>
    let s := Plan.stages 1 (2*Production.span 8 n gap-1)
    {bare with units := work nr s + count*2^s, exchanges := 2*exchange nr s (dims nr true s-1), sync := matrixBarriers (dims nr true s), scratchBytes := 16*outputs*2^s}

theorem byteTileLimit (tiles : ℕ) :
    (32*tiles)*255^2 < 2^31 ↔ tiles ≤ 1032 := by omega

-- Emit a ceiling only when there is slack and work. This is a
-- necessary condition assuming all the remaining unpriced work is free.
def ceiling (budget fixed count : ℕ) : Option ℕ :=
  if count = 0 ∨ budget ≤ fixed then none else some ((budget-fixed-1)/count)

theorem ceiling_exact (budget fixed count rate : ℕ) (positive : 0 < count) :
    fixed+count*rate < budget ↔ ∃ cap, ceiling budget fixed count = some cap ∧ rate ≤ cap := by
  rw [threshold positive]
  unfold ceiling
  split
  · have : ¬ fixed < budget := by omega
    simp [this]
  · simp; omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Architectures
