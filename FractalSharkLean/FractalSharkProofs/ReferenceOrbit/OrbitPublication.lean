module

public import FractalSharkProofs.ReferenceOrbit.LAv3Publication
public import FractalSharkProofs.ReferenceOrbit.LAv3ATContract
public import FractalSharkProofs.ReferenceOrbit.SampleConversion
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Rounding at publication, independently of the periodicity probe.

The integer being rounded is the finite, normalized magnitude of this
particular recurrence, including *stored* low words. Bits discarded by
the arithmetic before normalization are outside this contract. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.OrbitPublication

open GPU.Research.WindowPublication LAv3.Publication

/-- Normalize an MPIR magnitude using its two leading occupied limbs.
The limb radix is s*d, s is the left-shift factor, and b the radix of
all the lower limbs. Only the remainder of the partially consumed limb
and the occupied suffix may contribute to the sticky test. -/
theorem leading_words (a z r s d b : ℕ) (hd : 0 < d) (hr : r < b) :
    let x := (a * (s*d) + z) * b + r
    x / (d*b) = a*s + z/d ∧
    x % (d*b) = (z%d)*b + r ∧
    (0 < x % (d*b) ↔ 0 < z%d ∨ 0 < r) := by
  have hb : 0 < b := by omega
  have h : (z%d)*b+r < d*b := by
    have h₁ := Nat.mul_le_mul_right b (Nat.mod_lt z hd)
    simp only [Nat.succ_mul] at h₁
    omega
  dsimp only
  rw [show (a*(s*d)+z)*b+r = (z%d*b+r) + d*b*(a*s+z/d) from by
    calc
      _ = (a*(s*d)+(z%d+d*(z/d)))*b+r := by rw [Nat.mod_add_div]
      _ = _ := by ring]
  rw [Nat.add_mul_div_left _ _ (Nat.mul_pos hd hb), Nat.div_eq_of_lt h, zero_add,
      Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h]
  simp [Nat.mul_pos_iff_of_pos_right hb]

/-- The final binary64 grid can be coarser at gradual underflow. With
a retained magnitude q and a residual h in a cell of size 2*m,
the suffix only changes the answer at a half-cell. -/
theorem half_grid (q h r m b : ℕ) (hr : r < b) :
    (m < h ∨ (m = h ∧ (q%2 = 1 ∨ 0 < r))) ↔
    (m*b < h*b+r ∨ (m*b = h*b+r ∧ q%2 = 1)) := by
  rcases lt_trichotomy m h with lt|eq|gt
  · have := Nat.mul_le_mul_right b lt
    rw [Nat.succ_mul] at this
    omega
  · subst h; omega
  · have := Nat.mul_le_mul_right b gt
    rw [Nat.succ_mul] at this
    omega

/-- Each lane inspects one word per stripe from the most significant
omitted word downward. Exit at the first nonempty ballot. -/
def anyStripe (word : ℕ → ℕ) (n : ℕ) :=
  ∃ stripe lane : ℕ, lane < 32 ∧ 32*stripe + lane < n ∧
    word (32*stripe + lane) ≠ 0

theorem stripes (word : ℕ → ℕ) (n : ℕ) :
    anyStripe word n ↔ ∃ i < n, word i ≠ 0 := by
  constructor
  · rintro ⟨s,l,_,h,w⟩
    exact ⟨_,h,w⟩
  · rintro ⟨i,h,w⟩
    refine ⟨i/32,i%32,by omega,?_,?_⟩ <;> rw [Nat.div_add_mod] <;> assumption

/-- Mathematical interpretation of a suffix in little-endian order. -/
def words (digit : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | n+1 => words digit n + digit n * 2^(32*n)

theorem suffix (digit : ℕ → ℕ) (n : ℕ) :
    0 < words digit n ↔ anyStripe (fun i => digit (n-1-i)) n := by
  rw [stripes]
  have h : 0 < words digit n ↔ ∃ i < n, digit i ≠ 0 := by
    induction n with
    | zero => simp [words]
    | succ k ih =>
      rw [words, Nat.add_pos_iff_pos_or_pos, ih, Nat.mul_pos_iff_of_pos_right (by positivity)]
      constructor
      · rintro (⟨i,lt,p⟩ | p)
        · exact ⟨i,by omega,p⟩
        · exact ⟨k,by omega,by omega⟩
      · rintro ⟨i,lt,p⟩
        by_cases e : i = k
        · subst i; right; omega
        · exact .inl ⟨i,by omega,p⟩
  rw [h]
  constructor
  · rintro ⟨i,hi,ne⟩
    exact ⟨n-1-i,by omega,by rw [show n-1-(n-1-i) = i by omega]; exact ne⟩
  · rintro ⟨i,hi,ne⟩
    exact ⟨n-1-i,by omega,ne⟩

def candidate (w : ℕ) : Prop := w%4096 = 1024
instance (w : ℕ) : Decidable (candidate w) := by unfold candidate; infer_instance

/-- The guard needs just the second leading 32-bit limb. -/
theorem low_word (hi lo : ℕ) : candidate (hi*2^32+lo) ↔ candidate lo := by
  unfold candidate
  omega

/-- The two-step implementation never carries to a new binade on the
repair path. Incrementing the stored magnitude by one unit is exact. -/
theorem patch (q k r : ℕ) (bin : k < 2048) (hi : q < 2^53) :
    (if candidate (2048*q+k) ∧ 0 < r then window q k + 1 else window q k) =
      nearest q k r ∧
    (candidate (2048*q+k) → window q k = q ∧ q+1 < 2^53) := by
  simp only [candidate, mask q k bin, window, nearest, up]
  split_ifs <;> omega

/-- Direct normally writes only the active prefix. For a midpoint the
additional stores start at zero and stop before the active region.
A full checkpoint always covers the same logical magnitude. -/
def emitted (storage required w i : ℕ) :=
  i < storage ∧ (storage-required ≤ i ∨ (candidate w ∧ i < storage-required))

instance (s n w i : ℕ) : Decidable (emitted s n w i) := by unfold emitted; infer_instance

theorem partial_stores (storage required w i : ℕ) (size : 2 ≤ required)
    (valid : required ≤ storage) (index : i < storage) :
    (storage-2 ≤ i → emitted storage required w i) ∧
    (candidate w → emitted storage required w i) ∧
    ¬ (storage-required ≤ i ∧ i < storage-required) := by
  unfold emitted
  grind

/-- In the render loop a step probes either in the previous matrix
finalization or at its own entry. Both paths join at the boundary just
before testing status. A continuing nonzero state has an input-consumption
barrier before any in-place arithmetic store. A stopping step has no
successor write, except Direct checkpoint replay with that same barrier. -/
inductive Route where
  | direct | matrix | ordinary | stop
  deriving DecidableEq

def probePhase (i : ℕ) (r : Route) := if r = .matrix then 4*i else 4*i+1
def ready (i : ℕ) := 4*i+2
def consume (i : ℕ) := 4*i+3

/-- Phase numbers represent barriers, not clocks. The matrix leader
and the suffix writers may proceed in either order. Their results are
jointly visible before the repair warp reads or modifies either one. -/
theorem ordered (i : ℕ) (r : Route) :
    probePhase i r < ready i ∧ 4*i+1 < ready i ∧ ready i < consume i ∧
    (∀ next, consume i < probePhase (i+1) next) := by
  unfold probePhase ready consume
  split <;> refine ⟨by omega,by omega,by omega,?_⟩ <;> intro next <;> split <;> omega

/-- At a barrier a word is visible if its writer has finished in a
preceding phase and no subsequent writer has reached the same location.
The contents of unread or overwritten locations are unconstrained. -/
def readAt (old new stale written next now : ℕ) :=
  if now ≤ written then old else if next ≤ now then stale else new

/-- The preplanned probe may run before its suffix is complete. Even
with arbitrary previous contents, completion at the shared barrier
and exclusive read access until the arithmetic consumes Z suffice to
repair the actual provisional value. Unwritten digits cannot affect
the result. The state being read is never an input to a second probe. -/
theorem observed (i storage required q k : ℕ) (r : Route)
    (digits old stale : ℕ → ℕ) (written : ℕ → ℕ) (prior future next : ℕ)
    (size : 2 ≤ required) (fits : required ≤ storage)
    (bin : k < 2048) (hi : q < 2^53)
    (finished : ∀ j < storage, written j ≤ 4*i+1)
    (consumed : consume i ≤ next) :
    let w := 2048*q+k
    let seen := fun j => if emitted storage required w j then
      readAt (old j) (digits j) (stale j) (written j) next (ready i) else old j
    let sample := readAt prior (window q k) future (probePhase i r) next (ready i)
    (if candidate w ∧ 0 < words seen (storage-2) then sample+1 else sample) =
      nearest q k (words digits (storage-2)) := by
  classical
  obtain ⟨hp,hz,hn,_⟩ := ordered i r
  have no := not_le.mpr (hn.trans_le consumed)
  dsimp only
  rw [show readAt prior (window q k) future (probePhase i r) next (ready i) =
    window q k by simp [readAt, not_le.mpr hp,no], ← (patch q k _ bin hi).1]
  by_cases check : candidate (2048*q+k)
  · simp only [check,true_and]
    congr 1
    apply propext
    rw [suffix,suffix]
    unfold anyStripe
    apply exists_congr
    intro stripe
    apply exists_congr
    intro lane
    apply and_congr_right
    intro _
    apply and_congr_right
    intro within
    let j := storage-2-1-(32*stripe+lane)
    have hj : j < storage := by unfold j; omega
    have write := (partial_stores storage required _ j size fits hj).2.1 check
    have before := not_le.mpr ((finished j hj).trans_lt hz)
    simp only [j] at write before
    simp [write, readAt, before, no]
  · simp [check]

/-- A valid explicit launch may consist of just one warp. Otherwise
warp one, distinct from the periodicity leader, owns both corrections. -/
def owner (warps : ℕ) := if 1 < warps then 1 else 0

theorem exclusive (warps : ℕ) (valid : 0 < warps) :
    owner warps < warps ∧ (1 < warps → owner warps ≠ 0) ∧
    ∃! rank, rank < 32*warps ∧ rank/32 = owner warps ∧ rank%32 = 0 := by
  refine ⟨by unfold owner; split <;> omega,by unfold owner; split <;> omega,
    32*owner warps,?_,?_⟩
  · unfold owner; split <;> omega
  · intro rank h; omega

/-- Relate the integral quotient test to the real-valued grid used by the
CPU sample-delivery bounds. A cell is two half-widths, indexed from zero.
In particular q can vanish in the bottom subnormal cell. -/
theorem nearest_grid (q k s : ℕ) (hk : k < 2*s) :
    SampleConversion.nearestEven ((q:ℝ)*(2*s)+k) (2*s) =
      ((if s < k ∨ (s = k ∧ q%2 = 1) then q+1 else q : ℕ) : ℝ) * (2*s) := by
  have hk' : (k:ℝ) < 2*s := by exact_mod_cast hk
  have hp : (0:ℝ) < 2*s := lt_of_le_of_lt (Nat.cast_nonneg k) hk'
  have hf : ⌊((q:ℝ)*(2*s)+k)/(2*s)⌋ = (q:ℤ) := by
    apply Int.floor_eq_iff.mpr
    push_cast
    rw [le_div_iff₀ hp,div_lt_iff₀ hp]
    constructor <;> linarith [Nat.cast_nonneg (α := ℝ) k]
  have hlo : ((q:ℝ)*(2*s)+k)/(2*s) < q+1/2 ↔ k < s := by
    rw [div_lt_iff₀ hp,← Nat.cast_lt (α := ℝ)]
    constructor <;> intro h <;> linarith
  have he : ((q:ℝ)*(2*s)+k)/(2*s) = q+1/2 ↔ s = k := by
    rw [div_eq_iff hp.ne',← Nat.cast_inj (R := ℝ)]
    constructor <;> intro h <;> linarith
  simp only [SampleConversion.nearestEven,hf,Int.cast_natCast,hlo,he]
  split_ifs <;> first | omega | rfl | push_cast; rfl

/-- The CPU guard/round/sticky decision on a normalized window followed by
a partial or complete suffix rounds the full magnitude once, even if the
unit is rescaled by a physical power of two. -/
theorem scaled_grid (q h r m b : ℕ) (hh : h < 2*m) (hr : r < b)
    (scale : ℝ) (positive : 0 < scale) :
    let units := if m < h ∨ (m = h ∧ (q%2 = 1 ∨ 0 < r)) then q+1 else q
    let x : ℝ := q*(2*(m*b : ℕ)) + (h*b+r : ℕ)
    let unit : ℝ := 2*(m*b : ℕ)
    SampleConversion.nearestEven (x*scale) (unit*scale) = (units:ℝ)*(unit*scale) := by
  have hlim := Nat.mul_le_mul_right b hh
  rw [Nat.succ_mul, Nat.mul_assoc] at hlim
  have hgrid : h*b+r < 2*(m*b) := by omega
  dsimp only
  rw [SampleConversion.nearestEven_scale _ _ _ positive,nearest_grid q _ _ hgrid,mul_assoc]
  simp only [← half_grid q h r m b hr]

/-- For the paired path forcing the least-significant window bit at an
even midpoint places the converted value strictly above the tie. The
correction precedes splitting the result into its two float words. -/
theorem pair_repair (q k r : ℕ) (bin : k < 2048)
    (check : candidate (2048*q+k)) (sticky : 0 < r) :
    k = 1024 ∧ window q (k+1) = nearest q k r := by
  unfold candidate at check
  simp only [window,up,nearest]
  split_ifs <;> omega

/-- A continued nonzero NTT consumes Z before the next count store.
The zero shortcuts can replace Z immediately and never need a correction.
An invalid plan returns no sample, whereas both successful stopping
probes have counted their terminal sample already. -/
inductive Step where
  | transform | shortcut | escaped | period | invalid
  deriving DecidableEq

def countAfterProbe (before : ℕ) : Step → ℕ
  | .escaped | .period => before + 1
  | _ => before

def repairIndex (visible : ℕ) : Step → Option ℕ
  | .transform => some visible
  | .escaped | .period => some (visible-1)
  | _ => none

/-- The leader starts a chunk at count zero and advances once per
completed recurrence. During both fused and ordinary iterations the
owner may recover that chunk-relative index from the barrier snapshot.
Two arbitrary counts model the preceding and following writes. -/
theorem visible_index (i old future next : ℕ) (schedule : Route) (step : Step)
    (stable : consume i ≤ next) :
    let count := readAt old (countAfterProbe i step) future (probePhase i schedule) next (ready i)
    repairIndex count step =
      if step = .shortcut ∨ step = .invalid then none else some i := by
  obtain ⟨hp,_,hn,_⟩ := ordered i schedule
  have no := not_le.mpr (hn.trans_le stable)
  cases step <;> simp [readAt,not_le.mpr hp,no,countAfterProbe,repairIndex]

/-- The CPU starts with an exponent e and a frexp mantissa, the GPU
with exponent e-1 and a significand in [1,2). When the exponent fits,
canonicalizing the rounded CPU significand produces precisely the same
integer and exponent as the GPU, including a carry across the binade. -/
theorem stored_encoding (q : ℕ) (e : ℤ) (lo : 2^52 ≤ q) (hi : q ≤ 2^53) :
    let stored := if q < 2^53 then (q,e-1) else ((2:ℕ)^52,e)
    stored = LAv3.Publication.normalize q (e-1) ∧ unpack stored = (q:ℚ)/2^53 * 2^e := by
  have eq : (if q < 2^53 then (q,e-1) else ((2:ℕ)^52,e)) =
      LAv3.Publication.normalize q (e-1) := by
    unfold LAv3.Publication.normalize
    split_ifs <;> first | rfl | omega | simp
  dsimp only
  rw [eq]
  exact ⟨rfl, by simpa using (encoding q (e-1) lo hi).2.2⟩

open DirectPrecision GPU.Research.DoubleFloat

/-- Form the uint64-to-double input for the paired store. Only a tied
low word with an even retained integer can be patched. Such a word has
bit zero clear, so setting its low bit adds exactly one. -/
theorem pair_window (q k r : ℕ) (bin : k < 2048) (hi : q < 2^53) :
    let flag := candidate (2048*q+k) ∧ 0 < r
    (flag → (2048*q+k)%2 = 0 ∧ 2048*q+k+1 < 2^64) ∧
    window q (if flag then k+1 else k) = nearest q k r := by
  dsimp only
  by_cases h : candidate (2048*q+k) ∧ 0 < r
  · obtain ⟨eq,hp⟩ := pair_repair q k r bin h.1 h.2
    rw [ite_eq_left h]
    exact ⟨fun _ => by omega,hp⟩
  · rw [ite_eq_right h]
    exact ⟨fun z => False.elim (h z),by simpa only [ite_eq_right h] using (patch q k r bin hi).1⟩

/-- The normalized magnitude after window repair has 53 significant
bits. A signed mantissa on this grid is a binary64 word. Consequently
explicit binary64 subtraction of the head and two binary32 roundings
followed by TwoSum match the host constructor at either sign. -/
theorem device_pair (m : ℕ) (lo : 2^52 ≤ m) (hi : m < 2^53)
    (x : ℚ) (mag : |x| = (m:ℚ)/2^52) (e : ℤ) :
    convert x = some (ATGrid.pair x) ∧
    sum2 false (ATGrid.head x) (ATGrid.tail x) = some (ATGrid.pair x) ∧
    |value (ATGrid.pair x)*pow2 e - x*pow2 e| ≤ pow2 (-49)*pow2 e := by
  have low : 1 ≤ |x| := by
    rw [mag,le_div_iff₀ (by norm_num),one_mul]
    exact_mod_cast lo
  have high : |x| < 2 := by
    rw [mag,div_lt_iff₀ (by norm_num),show (2:ℚ)*2^52 = 2^53 by norm_num]
    exact_mod_cast hi
  have ix : ATGrid.index double x ≤ -52 := by
    have h : Int.log 2 |x| < 1 :=
      (Int.lt_zpow_iff_log_lt (by decide) (by linarith : 0 < |x|)).mp (by simpa using high)
    unfold ATGrid.index ATGrid.bin
    have p : double.mantissaBits = 53 := rfl
    have emin : double.emin = -1022 := rfl
    omega
  have grid : ATGrid.Grid (-52) |x| := by
    refine ⟨m,?_⟩
    rw [mag,pow2]
    push_cast
    norm_num [div_eq_mul_inv]
  have wd : ATGrid.Word double x := (ATGrid.Grid.of_abs grid).finer ix
  have fit := ATGrid.hdr_fits high.le
  have ok := (ATGrid.total wd (high.le.trans (by decide +kernel)) fit).1
  have sep : 4*|ATGrid.tail x| ≤ |ATGrid.head x| := ATGrid.separated x
  have sum := ATGrid.renormalize (a := ATGrid.head x) (b := ATGrid.tail x)
    (ATGrid.word _ (by decide) _) (ATGrid.word _ (by decide) _) sep fit.1 fit.2
  exact ⟨ok,sum.1,(ATGrid.bound x e).trans
    (mul_le_mul_of_nonneg_right (ATGrid.small_radius high) (pow2_pos _).le)⟩

set_option maxHeartbeats 3000000 in
/-- The first binary64 successor of one made the old implicit narrowing
observable. The second case needs a negative residual after rounding
the head upward, with no tied window or sticky scan. -/
theorem pair_witness :
    let x : ℚ := 1 + 1/2^52
    let y : ℚ := 1 + 1/2^24 + 1/2^48
    ATGrid.head x = 1 ∧ convert x = some ⟨1,1/2^52⟩ ∧
    convert (-x) = some ⟨-1,-1/2^52⟩ ∧
    convert y = some ⟨1+1/2^23,-1/2^24+1/2^48⟩ := by
  decide +kernel

/-- Both device paths agree with the real-valued CPU rounding grid.
Here scale is the weight of the lowest stored bit, b the radix of
the words below the 64-bit window and s the sign. The error is relative
to this recurrence's stored value, before the paired split. -/
theorem publication_grid (q k r b : ℕ) (bin : k < 2048) (hi : q < 2^53) (hr : r < b)
    (scale s : ℝ) (positive : 0 < scale) (sign : |s| = 1) :
    let flag := candidate (2048*q+k) ∧ 0 < r
    let patched := if flag then window q k + 1 else window q k
    let splitInput := window q (if flag then k+1 else k)
    let unit : ℝ := 2*(1024*b : ℕ)*scale
    let mag : ℝ := ((q:ℝ)*(2*(1024*b : ℕ)) + (k*b+r : ℕ))*scale
    patched = splitInput ∧
      SampleConversion.nearestEven mag unit = (patched:ℝ)*unit ∧
      |s*((splitInput:ℝ)*unit)-s*mag| ≤ unit/2 := by
  have grid := scaled_grid q k r 1024 b bin hr scale positive
  have choice : (if 1024 < k ∨ (1024 = k ∧ (q%2 = 1 ∨ 0 < r)) then q+1 else q) =
      nearest q k r := by unfold nearest; split_ifs <;> omega
  have pos : (0:ℝ) < 2*(1024*b : ℕ)*scale := by
    have hb : 0 < b := by omega
    exact mul_pos (mul_pos (by norm_num) (Nat.cast_pos.mpr (Nat.mul_pos (by decide) hb))) positive
  dsimp only at grid ⊢
  rw [choice] at grid
  rw [(patch q k r bin hi).1,(pair_window q k r bin hi).2]
  refine ⟨rfl,grid,?_⟩
  rw [← mul_sub,abs_mul,sign,one_mul,← grid]
  exact SampleConversion.nearestEven_error _ pos

end FractalSharkProofs.ReferenceOrbit.OrbitPublication
