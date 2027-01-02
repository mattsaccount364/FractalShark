module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalReferencePath
import FractalSharkProofs.MPIRLimbBounds
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! # Continuation and training after a checked prefix

Exact CPU publication uses the finite target, including its MPIR rounding.
Ordinary steps after a fitted endpoint instead carry the entire incoming
disk. The training tape may be reconstructed in independent intervals,
but a reconstruction is never a live checkpoint or a published sample. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalReference
noncomputable section

open HierarchicalEngines HierarchicalReturnMap ReturnMapChain

/-- Lower range checks for the native formats. The upper range and HDR
exponent tests are needed for the conversion to succeed. Zero is handled
separately. -/
def normal (f : SampleConversion.Format) (e : ℤ) : Prop :=
  f.isHdr = true ∨ (if f.narrows then -125 else -1021) ≤ e

theorem normal_of_limb {f : SampleConversion.Format} {limb e : ℤ}
    (occupied : 64*(limb-1) < e)
    (range : f.isHdr = true ∨ (if f.narrows then 0 else -14) ≤ limb) :
    normal f e := by
  rcases range with hdr | native
  · exact .inl hdr
  right
  split at native <;> simp_all <;> omega

/-- For a 24-bit sample, account for the earlier 53-bit truncation.
This is strictly less than 5/8 of a spacing, the guard used for reporting
headroom. A 53-bit sample has only the last nearest-even rounding. -/
theorem normal_allowance (f : SampleConversion.Format) {x : ℝ} (nz : x ≠ 0)
    (range : normal f (SampleConversion.exponent x)) :
    SampleConversion.allowance f x ≤
      (1/2 + 1/2^29) * (2:ℝ)^(SampleConversion.exponent x - digits f) := by
  let e := SampleConversion.exponent x
  have extraction : f.extractionUnit e = (2:ℝ)^(e-53) := by
    unfold SampleConversion.Format.extractionUnit SampleConversion.Format.extractionShift
    split
    · rfl
    · congr 1
      apply max_eq_left
      rcases range with hdr | lower
      · contradiction
      change (if f.narrows then -125 else -1021) ≤ e at lower
      split at lower <;> omega
  rw [SampleConversion.allowance, ite_eq_right nz]
  change (if f.narrows then f.extractionUnit e + f.narrowingUnit e / 2
          else f.extractionUnit e / 2) ≤ (1/2 + 1/2^29) * (2:ℝ)^(e - digits f)
  rw [extraction]
  by_cases narrows : f.narrows = true
  · have narrow : f.narrowingUnit e = (2:ℝ)^(e-24) := by
      unfold SampleConversion.Format.narrowingUnit SampleConversion.Format.narrowingShift
      split
      · rfl
      · congr 1
        apply max_eq_left
        rcases range with hdr | lower
        · contradiction
        change (if f.narrows then -125 else -1021) ≤ e at lower
        rw [ite_eq_left narrows] at lower
        omega
    simp only [narrows, ite_true, digits, narrow]
    rw [show e-53 = e-24-29 by omega, zpow_sub₀ (by norm_num : (2:ℝ) ≠ 0)]
    norm_num
    linarith
  · simp only [narrows, Bool.false_eq_true, ite_false, digits]
    linarith only [zpow_pos (by norm_num : (0:ℝ) < 2) (e-53)]

/-- Build the very same renderer gate that a full radius check would
supply. Only the conversion and range test are needed for an exact row.
There is no assumption about the distance to a binade boundary. -/
theorem exact_gate {f : SampleConversion.Format} {x word : ℝ}
    (stored : SampleConversion.convert f x = some word)
    (range : x ≠ 0 → normal f (SampleConversion.exponent x)) :
    Bounded f x 0 word := by
  by_cases nz : x = 0
  · rw [nz, SampleConversion.convert_zero] at stored
    exact .zero nz rfl (Option.some.inj stored).symm
  let e := SampleConversion.exponent x
  have floor : (2:ℝ)^(e-1) ≤ |x| := by
    simp only [e, SampleConversion.exponent, add_sub_cancel_right]
    exact Int.zpow_log_le_self (by decide) (abs_pos.mpr nz)
  refine .finite ⟨e,e,stored,floor,le_rfl,.inr ⟨rfl,by simpa using floor⟩,?_⟩
  rw [add_zero]
  have h := (SampleConversion.convert_error stored).trans (normal_allowance f nz (range nz))
  exact h.trans_lt (mul_lt_of_lt_one_left (zpow_pos (by norm_num) _) (by norm_num))

/-- Apply the fast path only after an exact seed, a deterministic step
or a two-component rejoin. A zero reported radius by itself is not
sufficient to construct the preceding path. -/
theorem Path.exact_cpu {t : FullReference} {f : SampleConversion.Format} {w : ℕ → ℂ}
    {a b : Point} {choice : Choice} {es : List Engine} {k : ℕ} {e : Engine}
    (prev : Path choice t f w a es k) (op : Transition choice t.c e a b)
    (guard : StepGuard t op) (zero : b.error = 0)
    (rx : b.value.re ≠ 0 → normal f (SampleConversion.exponent b.value.re))
    (ry : b.value.im ≠ 0 → normal f (SampleConversion.exponent b.value.im))
    (x : SampleConversion.convert f b.value.re = some (w b.index).re)
    (y : SampleConversion.convert f b.value.im = some (w b.index).im) :
    Path choice t f w b (e :: es) k := by
  refine .ordinary prev op guard (.project ?_ ?_) <;> rw [zero]
  · exact exact_gate x rx
  · exact exact_gate y ry

/-- A training interval owns rows starting at `first` and extending up to
but excluding `first + rows`. The initial error includes alignment to the
training width. An interval need not be the bitwise continuation of its
predecessor. The premises refer only to the saved anchor, center updates
and available budgets, never to the errors at later target rows. -/
structure Reconstruction (t : FullReference) where
  first : ℕ
  rows : ℕ
  available : first + rows ≤ t.last + 1
  h : ℕ → ℂ
  radius : ℕ → ℝ
  initial : History t.z first (h 0) (radius 0)
  safety : ∀ i < rows, ‖h i‖ + radius i ≤ 4
  localError : ℕ → ℝ
  update : ∀ i, i+1 < rows → ‖h (i+1) - (h i * h i + t.c.value)‖ ≤ localError i
  charge : ∀ i, i+1 < rows →
    (2*‖h i‖ + radius i)*radius i + (localError i + t.noise) ≤ radius (i+1)

/-- The reference is a finite recurrence, so charge its step noise as
well as the independent MPIR reconstruction. -/
theorem Reconstruction.valid {t : FullReference} (r : Reconstruction t) (i : ℕ)
    (hi : i < r.rows) : History t.z (r.first+i) (r.h i) (r.radius i) := by
  induction i with
  | zero => exact r.initial
  | succ i ih =>
    have prior := Nat.lt_of_succ_lt hi
    have d := nested_disk (ih prior)
    have safe : ‖t.z (r.first+i)‖ ≤ ‖r.h i‖ + r.radius i := by
      have sum := norm_sub_le (r.h i) (r.h i - t.z (r.first+i))
      rw [sub_sub_cancel] at sum
      exact sum.trans (add_le_add le_rfl d)
    have step := t.stepBound (i := r.first+i) (by have := r.available; omega)
      (safe.trans (r.safety i prior))
    have amp : ‖r.h i + t.z (r.first+i)‖ ≤ 2*‖r.h i‖ + r.radius i := by
      refine (norm_add_le _ _).trans ?_
      linarith only [safe]
    have prod := mul_le_mul amp d (norm_nonneg _) ((norm_nonneg _).trans amp)
    rw [← norm_mul] at prod
    have exact := (norm_add_le _ _).trans (add_le_add (r.update i hi) step)
    have noise : 0 ≤ t.noise := mul_nonneg (by norm_num) t.p.errorUnit_pos.le
    apply History.record
    rw [← Nat.add_assoc r.first i 1, show r.h (i+1) - t.z (r.first+i+1) =
        (r.h i+t.z (r.first+i))*(r.h i-t.z (r.first+i)) +
        ((r.h (i+1)-(r.h i*r.h i+t.c.value)) +
         (t.z (r.first+i)*t.z (r.first+i)+t.c.value-t.z (r.first+i+1))) by ring]
    exact (norm_add_le _ _).trans ((add_le_add prod exact).trans
      (by linarith only [r.charge i hi, noise]))

/-- Selecting any covering interval after the workers join is sound.
A missing interval cannot establish the premise. Matching a renderer
word alone is deliberately insufficient to supply a radius. -/
theorem training_tape {t : FullReference} {n : ℕ} {h : ℕ → ℂ} {radius : ℕ → ℝ}
    (cover : ∀ i < n, ∃ (r : Reconstruction t) (j : ℕ), j < r.rows ∧
      r.first+j = i ∧ r.h j = h i ∧ r.radius j ≤ radius i) :
    ∀ i < n, ‖t.z i - h i‖ ≤ radius i := by
  intro i hi
  obtain ⟨r,j,hj,eq,val,up⟩ := cover i hi
  have cert := nested_disk (r.valid j hj)
  rw [eq,val,norm_sub_rev] at cert
  exact cert.trans up

/-- Cutting a training trace at a coefficient checkpoint preserves its
entire past. No assumptions about the contents of the later rows are
needed to evaluate the shorter polynomial. -/
def Training.prefix {domain : ℝ} (fit : Training domain) (n : ℕ) (le : n ≤ fit.rows) :
    Training domain where
  rows := n
  s := fit.s
  h := fit.h
  coeff := fit.coeff
  z := fit.z
  slope := fit.slope
  scaled := fit.scaled
  floor := fit.floor
  ε := fit.ε
  σ := fit.σ
  ρ := fit.ρ
  size i hi := fit.size i (hi.trans_le le)
  terms := fit.terms
  row i hi := fit.row i (hi.trans_le le)
  positive i hi := fit.positive i (hi.trans le)
  base i hi := fit.base i (hi.trans_le le)
  scaledUp i hi := fit.scaledUp i (hi.trans_le le)
  floorUp i hi := fit.floorUp i (hi.trans_le le)

/-- A fresh application of the snapshot must be valid on its own
domain and at the current source and destination. The endpoint error
refers to the finite target and includes the inherited uncertainty. -/
theorem Training.reuse_prefix {t : FullReference} {domain : ℝ}
    (fit : Training domain) (a b n : ℕ) (le : n ≤ fit.rows)
    (old : a+n ≤ t.last) (new : b+n ≤ t.last)
    (base : ∀ i < n, fit.s i = t.z (a+i))
    (u : ℂ) (inside : ‖u‖ ≤ domain)
    (initial : ‖t.z b-t.z a-fit.atInput u 0‖ ≤ fit.scaled 0*‖u‖+fit.floor 0)
    (room : ∀ i < n, fit.z i + ((fit.slope i+fit.scaled i)*domain + fit.floor i) ≤ 4)
    (budget : ∀ i < n, t.noise ≤ fit.σ i) :
    (∀ i < n, ‖t.z (b+i)-t.z (a+i)‖ ≤ (fit.slope i+fit.scaled i)*domain + fit.floor i) ∧
    ‖t.z (b+n)-t.z (a+n)-fit.atInput u n‖ ≤ fit.scaled n*‖u‖+fit.floor n :=
  t.visit (fit.prefix n le) a b old new base u inside initial room budget

/-- Accounting for the two nearby return lengths in the delayed-error
prefix example. Sharing only saves training rows when the shorter disk
can actually be reused. There is no elapsed-time conclusion. -/
theorem shared_prefix_count (short long : ℕ) (h : 1 ≤ short) (h' : short ≤ long) :
    (long-1) + (short-1) - (long-1) = short-1 ∧
    (long-1) ≤ (long-1) + (short-1) ∧ short-1 ≤ long-1 := by omega

theorem two_lengths :
    Nat.log2 1058 = Nat.log2 1901 ∧ (1901-1)+(1058-1) = 2957 ∧
    (1901-1) = 1900 ∧ 3*1901 + 1058 = 6761 := by decide

/-- Relate the occupied-limb test directly to MPIR's normalized representation.
The top exponent in the file is a limb exponent, not a bit exponent. -/
theorem normal_mpir {f : SampleConversion.Format} (a : MPIR.Limbs)
    (nz : a.value ≠ 0)
    (range : f.isHdr = true ∨ (if f.narrows then 0 else -14) ≤ a.top) :
    normal f (SampleConversion.exponent a.value) := by
  apply normal_of_limb _ range
  have low := a.grid_top_le nz
  have radix : (MPIR.radix : ℝ) = (2 : ℝ) ^ (64 : ℤ) := by norm_num [MPIR.radix]
  rw [MPIR.grid, radix, ← zpow_mul] at low
  have lg := (Int.zpow_le_iff_le_log (by decide : (1:ℕ) < 2) (abs_pos.mpr nz)).mp low
  unfold SampleConversion.exponent
  omega

/-- Sufficient range using only the top MPIR limb index. These thresholds
are the signed integer quotients used by the exact CPU cursor. HDR keeps
room for the normalized exponent to stay above the zero sentinel. -/
def fastRange (f : SampleConversion.Format) (a : MPIR.Limbs) : Prop :=
  a.value = 0 ∨ match f with
  | .float32 => 0 ≤ a.top ∧ a.top ≤ 1
  | .float64 => -14 ≤ a.top ∧ a.top ≤ 15
  | .hdr32 | .hdr64 => -4194302 ≤ a.top ∧ a.top ≤ 33554430

theorem mpir_bin (a : MPIR.Limbs) (nz : a.value ≠ 0) :
    64*(a.top-1) < SampleConversion.exponent a.value ∧
    SampleConversion.exponent a.value ≤ 64*a.top := by
  have low := a.grid_top_le nz
  have high := MPIR.abs_lt_top a
  have radix : (MPIR.radix : ℝ) = (2 : ℝ) ^ (64 : ℤ) := by norm_num [MPIR.radix]
  rw [MPIR.grid, radix, ← zpow_mul] at low high
  have lo := (Int.zpow_le_iff_le_log (by decide : (1:ℕ) < 2) (abs_pos.mpr nz)).mp low
  have hi : ¬ 64*a.top ≤ Int.log 2 |a.value| := fun h => high.not_ge
    ((Int.zpow_le_iff_le_log (by decide : (1:ℕ) < 2) (abs_pos.mpr nz)).mpr h)
  unfold SampleConversion.exponent
  omega

/-- A fast operand always has a defined conversion, including the rounded
native formats. No hypothesis that conversion succeeded is needed here. -/
theorem fast_conversion {f : SampleConversion.Format} (a : MPIR.Limbs)
    (fast : fastRange f a) :
    ∃ word, SampleConversion.convert f a.value = some word ∧ Bounded f a.value 0 word := by
  have normalRange : a.value ≠ 0 → normal f (SampleConversion.exponent a.value) := by
    intro nz
    apply normal_mpir _ nz
    cases f <;> simp [fastRange,nz,SampleConversion.Format.narrows,
      SampleConversion.Format.isHdr] at fast ⊢ <;> omega
  suffices step : ∃ word, SampleConversion.convert f a.value = some word by
    obtain ⟨word,h⟩ := step
    exact ⟨word,h,exact_gate h normalRange⟩
  by_cases nz : a.value = 0
  · exact ⟨0, by rw [nz,SampleConversion.convert_zero]⟩
  have bounds := mpir_bin a nz
  have top := MPIR.abs_lt_top a
  rw [SampleConversion.convert, ite_eq_right nz]
  cases f <;> simp only [fastRange,nz,false_or] at fast
  · simp [SampleConversion.finish, show -268435454 ≤ SampleConversion.exponent a.value by omega,
      show SampleConversion.exponent a.value ≤ 2147483646 by omega]
  · simp [SampleConversion.finish, show -268435454 ≤ SampleConversion.exponent a.value by omega,
      show SampleConversion.exponent a.value ≤ 2147483646 by omega]
  · let e := SampleConversion.exponent a.value
    let u := SampleConversion.Format.float32.narrowingUnit e
    let v := SampleConversion.extract .float32 e a.value
    have small := top.trans_le (MPIR.grid_mono fast.2)
    have clip : |v| ≤ |a.value| :=
      (MPIR.truncate_bounds a.value (SampleConversion.Format.extractionUnit_pos .float32 e)).1
    have scale : u ≤ (2:ℝ)^(64:ℤ) := by
      apply zpow_le_zpow_right₀ (by norm_num)
      simp [SampleConversion.Format.narrowingShift, SampleConversion.Format.isHdr,e]
      omega
    have up := SampleConversion.nearestEven_error v
      (SampleConversion.Format.narrowingUnit_pos .float32 e)
    have one := abs_sub_le (SampleConversion.nearestEven v u) v 0
    simp only [sub_zero] at one
    have limit : |SampleConversion.nearestEven v u| ≤ (2:ℝ)^(128:ℕ)-2^(104:ℕ) := by
      change |SampleConversion.nearestEven v u - v| ≤ u/2 at up
      norm_num [MPIR.grid,MPIR.radix] at small scale ⊢
      linarith only [clip,one,up,small,scale]
    exact ⟨_, ite_eq_left ⟨by omega, limit⟩⟩
  · let e := SampleConversion.exponent a.value
    let u := SampleConversion.Format.float64.extractionUnit e
    let v := SampleConversion.extract .float64 e a.value
    have small := top.trans_le (MPIR.grid_mono fast.2)
    have scale : u ≤ (2:ℝ)^(960:ℤ) := by
      apply zpow_le_zpow_right₀ (by norm_num)
      simp [SampleConversion.Format.extractionShift, SampleConversion.Format.isHdr,e]
      omega
    have error : |v-a.value| ≤ u/2 := SampleConversion.rounded_error a.value
      (SampleConversion.Format.extractionUnit_pos .float64 e)
    have one := abs_sub_le v a.value 0
    simp only [sub_zero] at one
    have limit : |v| < (2:ℝ)^(1024:ℕ) := by
      have radix : (MPIR.radix : ℝ) = (2 : ℝ) ^ (64 : ℤ) := by norm_num [MPIR.radix]
      rw [MPIR.grid,radix,← zpow_mul,show (64:ℤ)*15=960 by norm_num] at small
      have lt : |v| < (2:ℝ)^(961:ℤ) := by
        rw [show (961:ℤ) = 960+1 by norm_num,zpow_add₀ (by norm_num : (2:ℝ) ≠ 0),zpow_one]
        rw [mul_two]
        have half : u / 2 ≤ u := half_le_self (SampleConversion.Format.extractionUnit_pos .float64 e).le
        exact one.trans_lt (add_lt_add_of_le_of_lt (error.trans (half.trans scale)) small)
      apply lt.trans_le
      rw [← zpow_natCast]
      exact zpow_le_zpow_right₀ (by norm_num) (by norm_num)
    exact ⟨_, ite_eq_left ⟨by omega, limit⟩⟩

/-- The cursor reads the live MPIR operand, checks its inexpensive limb
range, then hands the converted component to the stopping driver. The
fallback of getD is unreachable by fast_conversion. -/
def FastOperand (f : SampleConversion.Format) (value word : ℝ) : Prop :=
  ∃ a : MPIR.Limbs, value = a.value ∧ fastRange f a ∧
    word = (SampleConversion.convert f a.value).getD 0

theorem FastOperand.bound {f : SampleConversion.Format} {x word : ℝ}
    (op : FastOperand f x word) : Bounded f x 0 word := by
  obtain ⟨a,rfl,range,rfl⟩ := op
  obtain ⟨v,hv,good⟩ := fast_conversion a range
  rw [hv]
  exact good

/-- StreamCpuRange can hand control back after any number m of published
rows, including none. The first row needing scalar review is outside that
prefix. For each consumed step assume the full-width operation agrees on
the two inputs with the starting engine's deterministic operation, and
that the callback uses the actual converted operands. No accepted-word
or projection-error hypothesis is needed. The fast path keeps the same
mapped count and advances the ordinary engine list once per owned row. -/
theorem Path.stream {t : FullReference} {f : SampleConversion.Format} {w : ℕ → ℂ}
    {a : ℕ → Point} {choice : Choice} {es : List Engine} {k n : ℕ} {e : Engine}
    (prev : Path choice t f w (a 0) es k)
    (same : formula e = formula t.engine)
    (zero : ∀ i ≤ n, (a i).error = 0)
    (steps : ∀ i < n, ∃ op : Transition choice t.c e (a i) (a (i+1)),
      op.bits = t.p.bits ∧ ∃ run : ℂ → ℂ, (a (i+1)).value = run (a i).value ∧
        t.z (a (i+1)).index = run (t.z (a i).index))
    (sent : ∀ i, 0 < i → i ≤ n →
      FastOperand f (a i).value.re (w (a i).index).re ∧
      FastOperand f (a i).value.im (w (a i).index).im)
    (m : ℕ) (consumed : m ≤ n) :
    (a m).index = (a 0).index + m ∧
    Path choice t f w (a m) (List.replicate m e ++ es) k := by
  induction m with
  | zero => exact ⟨rfl,prev⟩
  | succ i ih =>
    obtain ⟨index,path⟩ := ih (by omega)
    obtain ⟨op,bits,run,live,target⟩ := steps i consumed
    obtain ⟨x,y⟩ := sent (i+1) (by omega) consumed
    refine ⟨by rw [op.index,index,Nat.add_assoc],?_⟩
    rw [List.replicate_succ,List.cons_append]
    refine .ordinary path op (.same same bits (zero i (by omega)) run live target
      (zero _ consumed).ge) (.project ?_ ?_) <;> rw [zero _ consumed]
    · exact x.bound
    · exact y.bound

/-- The high limb of the absolute mantissa, with its sign handled by MPIR's
size field. At limb exponent zero the boundary is 2^(64-53). -/
def discoveryComponent (a : MPIR.Limbs) : Prop :=
  a.used = 0 ∨ a.top < 0 ∨
  a.top = 0 ∧ |a.mantissa| / (MPIR.radix : ℤ)^(a.used-1) < 2048

/-- A component below the return threshold cannot be lost by inspecting
only the leading limb. This is a necessary test. It grants no permission
to substitute a single renderer word. -/
theorem discovery_necessary (a : MPIR.Limbs) (tiny : |a.value| < (2:ℝ)^(-53:ℤ)) :
    discoveryComponent a := by
  by_cases nz : a.value = 0
  · exact .inl (MPIR.used_eq_zero_of_value_eq_zero a nz)
  right
  rcases lt_or_ge a.top 0 with lt | ge
  · exact .inl lt
  have top : a.top = 0 := by
    by_contra h
    have lo := (MPIR.grid_mono (show 0 ≤ a.top - 1 by omega)).trans (a.grid_top_le nz)
    norm_num [MPIR.grid] at lo tiny
    linarith
  refine .inr ⟨top, ?_⟩
  have pos : 0 < a.used := by
    rcases a.normalized with ⟨zero,_⟩ | h
    · exact (nz (by simp [MPIR.Limbs.value,zero])).elim
    exact h.1
  have dpos : (0:ℤ) < (MPIR.radix:ℤ)^(a.used-1) := pow_pos (by norm_num [MPIR.radix]) _
  rw [Int.ediv_lt_iff_lt_mul dpos]
  by_contra! high
  have realHigh : (2048:ℝ)*(MPIR.radix:ℝ)^(a.used-1) ≤ |(a.mantissa:ℝ)| := by
    exact_mod_cast high
  rw [MPIR.Limbs.value, top, abs_mul, abs_of_pos (MPIR.grid_pos _)] at tiny
  have bad := (mul_le_mul_of_nonneg_right realHigh (MPIR.grid_pos (0-a.used)).le).trans_lt tiny
  rw [mul_assoc, show (MPIR.radix:ℝ)^(a.used-1) = MPIR.grid (↑(a.used-1:ℕ)) by
    simp [MPIR.grid], ← MPIR.grid_add, show (↑(a.used-1:ℕ):ℤ)+(0-↑a.used) = -1 by omega] at bad
  norm_num [MPIR.grid, MPIR.radix] at bad

/-- Even when there are ties or zeros on one axis, every eligible complex
magnitude passes the two necessary component probes. -/
theorem discovery_pair (x y : MPIR.Limbs) {z : ℂ} {upper : ℝ}
    (re : z.re = x.value) (im : z.im = y.value)
    (encloses : ‖z‖ ≤ upper) (eligible : upper < (2:ℝ)^(-53:ℤ)) :
    discoveryComponent x ∧ discoveryComponent y := by
  have h := encloses.trans_lt eligible
  constructor
  · apply discovery_necessary
    rw [← re]
    exact (Complex.abs_re_le_norm z).trans_lt h
  · apply discovery_necessary
    rw [← im]
    exact (Complex.abs_im_le_norm z).trans_lt h

/-- Replay a complete set of disjoint or overlapping intervals on the
chosen finite grid. The row at index one uses the original parameter.
Later interval seeds are exact checkpoints. No rounding-grid conversion,
lookahead or assumption about equality of stored words is involved. -/
theorem exact_training {z h : ℕ → ℂ} {count : ℕ}
    (run : ℕ → ℂ → ℂ)
    (full : ∀ i, 1 ≤ i → i < count → run i (z i) = z (i+1))
    (cover : ∀ j, 1 ≤ j → j ≤ count →
      ∃ (a : ℕ) (u : ℂ) (r : ℕ), a+r = j ∧
        ((a = 1 ∧ u = z 1) ∨ Checkpoint z a u) ∧ h j = replayFrom run a u r) :
    ∀ j, 1 ≤ j → j ≤ count → h j = z j := by
  intro j lo hi
  obtain ⟨a,u,r,rfl,anchor,eq⟩ := cover j lo hi
  rw [eq]
  have start : 1 ≤ a ∧ u = z a := by
    rcases anchor with ⟨rfl,seed⟩ | c
    · exact ⟨le_rfl,seed⟩
    exact ⟨c.start.1.le,c.start.2⟩
  clear eq anchor lo
  induction r with
  | zero => exact start.2
  | succ r ih =>
    rw [replayFrom,ih (by omega),full _ (by omega) (by omega),Nat.add_assoc]

/-- Compare actual recurrence *products*, excluding Z1 in both runs.
For an exact prefix of p rows in s nonempty intervals, each interval
saves its starting product. Count replay and speculative work separately.
Coefficient update rows are not assumed to cost a recurrence. -/
theorem Path.discovery_saving {t : FullReference} {fmt : SampleConversion.Format}
    {w : ℕ → ℂ} {choice : Choice} {a : Point} {es : List Engine} {k : ℕ}
    (path : Path choice t fmt w a es k) (seed : 0 < es.length)
    {p s extra : ℕ} (cover : s ≤ p) :
    es.length-1 + (p-s) + extra < a.index-1 ↔ p + extra < k + s := by
  have := path.counts
  omega

/-- Model the degree proposal with exact natural division. Zero contraction
has no available degree. The proposal is separate from the actual Taylor
remainder and projection tests in `Training.reuse_prefix`. -/
def fitsTerms (bits contraction terms : ℕ) : Prop :=
  0 < contraction ∧ (bits + contraction - 1) / contraction ≤ terms

theorem fitsTerms_iff {bits contraction terms : ℕ} (pos : 0 < contraction) :
    fitsTerms bits contraction terms ↔ bits ≤ terms*contraction := by
  rw [fitsTerms, and_iff_right pos, ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul pos,
    Nat.succ_mul]
  omega

/-- The native series stores at most four powers of the squared
argument. A request for more terms gets all four, and still needs an
independent remainder bound. These statements concern only planning. -/
def proposedTerms (bits contraction : ℕ) : ℕ :=
  min 4 (max 1 ((bits + contraction - 1) / contraction))

theorem proposedTerms_mono {p q contraction : ℕ} (h : p ≤ q) :
    proposedTerms p contraction ≤ proposedTerms q contraction := by
  exact min_le_min le_rfl (max_le_max le_rfl (Nat.div_le_div_right (by omega)))

theorem proposedTerms_cap {bits contraction : ℕ} (pos : 0 < contraction) :
    let n := proposedTerms bits contraction
    1 ≤ n ∧ n ≤ 4 ∧ (fitsTerms bits contraction n ↔ bits ≤ 4*contraction) ∧
      (4*contraction < bits → n = 4) ∧
      ∀ m, 0 < m → fitsTerms bits contraction m → n ≤ m := by
  have eq := fitsTerms_iff (bits := bits) (terms := 4) pos
  simp only [proposedTerms, fitsTerms, pos, true_and] at eq ⊢
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro m hm h
  omega

/-- A larger number of predicted bits per term weakly expands the affordable
set, even for two lengths in the same binary size class. -/
theorem fitsTerms_shorter {bits first second terms : ℕ}
    (less : first ≤ second) (fits : fitsTerms bits first terms) :
    fitsTerms bits second terms := by
  have h := fits.1
  exact (fitsTerms_iff (h.trans_le less)).mpr
    (((fitsTerms_iff h).mp fits).trans (Nat.mul_le_mul_left terms less))

/-- The numerical example concerns proposals only. It establishes neither
the return sizes nor accuracy of either actual continuation. -/
theorem same_scale_difference :
    ¬ fitsTerms 5952 828 4 ∧ fitsTerms 5952 828 8 ∧
    ¬ fitsTerms 5952 1499 3 ∧ fitsTerms 5952 1499 4 := by
  unfold fitsTerms
  decide

/-- A forecast can change the order of attempts but cannot create a
publication. Any successful proposal from the same cursor must supply
the complete guard for that cursor, even after other trials failed. -/
theorem shorter_continuation {t : FullReference} {fmt : SampleConversion.Format}
    {w : ℕ → ℂ} {choice : Choice} {a : Point} {es : List Engine} {k : ℕ}
    (path : Path choice t fmt w a es k)
    {b : Point} (fit : Fit t.z a b) (safe : ‖a.value‖ + a.error ≤ 4)
    (rows : ∀ i, a.index < i → i < b.index → TrainedCopy t fmt w i)
    (issued : Output fmt b (w b.index)) (last : b.index ≤ t.last)
    {tried : ℕ} (shorter : fit.length < tried) :
    Valid t fmt w b ∧ b.index = a.index + fit.length ∧ b.index < a.index + tried := by
  have more := path.trained fit safe rows issued
  have first := path.counts
  have second := more.counts
  exact ⟨more.valid last, by omega, by omega⟩

/-- The leading approximation to a return is u ↦ h + A u². In coordinates
v = A u, its critical orbit is a quadratic with parameter A h. The
identity does not require division, even if the linear coefficient
vanishes. -/
theorem scaled_return (A h u : ℂ) :
    A * (h + A * u^2) = (A*u)^2 + A*h := by ring

/-- At the next visit an endpoint remainder and an inherited state error
are both needed to transfer the forecast. A fast preflight does *not*
calculate these bounds and must not be used to admit an endpoint. -/
theorem forecast_error (A h u v next : ℂ) {r s : ℝ}
    (state : ‖A*u - v‖ ≤ r) (remainder : ‖next - (h + A*u^2)‖ ≤ s) :
    ‖A*next - (v^2 + A*h)‖ ≤ ‖A‖*s + (2*‖v‖ + r)*r := by
  have triangle : ‖A*u‖ ≤ r + ‖v‖ := by
    have h₁ := norm_add_le (A*u - v) v
    rw [sub_add_cancel] at h₁
    exact h₁.trans (add_le_add state le_rfl)
  have plus : ‖A*u + v‖ ≤ 2*‖v‖ + r :=
    (norm_add_le _ _).trans (by linarith)
  rw [show A*next - (v^2+A*h) =
      A*(next - (h + A*u^2)) + (A*u+v)*(A*u-v) by ring]
  apply (norm_add_le _ _).trans
  rw [norm_mul, norm_mul (A*u+v)]
  exact add_le_add (mul_le_mul_of_nonneg_left remainder (norm_nonneg _))
    (mul_le_mul plus state (norm_nonneg _) ((norm_nonneg _).trans plus))

/-- Escape of the scaled *model*. Once outside both the radius-two disk
and the starting magnitude, each subsequent model radius increases.
The statement says nothing about escape in the actual finite reference. -/
theorem model_escape (a v : ℂ) (outside : 2 < ‖v‖) (larger : ‖a‖ ≤ ‖v‖) :
    ‖v‖ < ‖v^2 + a‖ := by
  have tri := norm_sub_le (v^2+a) a
  rw [add_sub_cancel_right, norm_pow] at tri
  have pos : 0 < ‖v‖ := lt_trans (by norm_num) outside
  nlinarith [mul_pos (sub_pos.mpr outside) pos]

/-- Compare a sequence of approximate previews to the actual full-width
returns, including the local error of evaluating the preview itself.
The scheduler need not compute any of these three error budgets. Only
an independent check can turn a prediction into a published sample. -/
theorem forecast_chain (A h : ℂ) (z v : ℕ → ℂ) (r s rounding : ℕ → ℝ) (n : ℕ)
    (start : ‖A*z 0 - v 0‖ ≤ r 0)
    (actual : ∀ i, i < n → ‖z (i+1) - (h + A*(z i)^2)‖ ≤ s i)
    (model : ∀ i, i < n → ‖(v i)^2 + A*h - v (i+1)‖ ≤ rounding i)
    (budget : ∀ i, i < n →
      ‖A‖*s i + (2*‖v i‖ + r i)*r i + rounding i ≤ r (i+1)) :
    ‖A*z n - v n‖ ≤ r n := by
  induction n with
  | zero => exact start
  | succ n ih =>
    have earlier := ih (fun i hi => actual i (by omega))
      (fun i hi => model i (by omega)) (fun i hi => budget i (by omega))
    have here := forecast_error A h (z n) (v n) (z (n+1)) earlier (actual n (by omega))
    exact (norm_sub_le_norm_sub_add_norm_sub _ ((v n)^2 + A*h) _).trans
      ((add_le_add here (model n (by omega))).trans (budget n (by omega)))

/-- A stable disk for a cluster of returns. A bound on the parameter in
the scaled plane alone would omit the nonlinearity and finite-grid error.
Their combined allowance must also fit inside the available slack. -/
theorem return_disk (A h : ℂ) (z : ℕ → ℂ) (R ε : ℝ) (n : ℕ)
    (start : ‖A*z 0‖ ≤ R)
    (slack : R^2 + ‖A*h‖ + ε ≤ R)
    (localError : ∀ i, i < n → ‖A*(z (i+1) - (h + A*(z i)^2))‖ ≤ ε) :
    ‖A*z n‖ ≤ R := by
  induction n with
  | zero => exact start
  | succ n ih =>
    have prev := ih (fun i hi => localError i (by omega))
    have e := localError n (by omega)
    rw [mul_sub, scaled_return] at e
    have tri := norm_add_le ((A*z n)^2 + A*h) (A*z (n+1) - ((A*z n)^2 + A*h))
    rw [add_sub_cancel] at tri
    have sq := (norm_add_le ((A*z n)^2) (A*h))
    rw [norm_pow] at sq
    exact tri.trans ((add_le_add (sq.trans
      (add_le_add (pow_le_pow_left₀ (norm_nonneg _) prev 2) le_rfl)) e).trans slack)

/-- A zero-based training row belongs to exactly one interval. The
last interval is allowed to end before the next anchor. Consequently
two workers claiming different jobs cannot write the same logical row. -/
theorem interval_writer {i count stride : ℕ} (row : i < count) (positive : 0 < stride) :
    ∃! job : ℕ, job * stride ≤ i ∧ i < min count ((job + 1) * stride) := by
  refine ⟨i / stride, ⟨Nat.div_mul_le_self _ _, lt_min row ?_⟩, ?_⟩
  · exact (Nat.div_lt_iff_lt_mul positive).mp (by omega)
  · rintro k ⟨lo,hi⟩
    have low := (Nat.le_div_iff_mul_le positive).mpr lo
    have high := (Nat.div_lt_iff_lt_mul positive).mpr (lt_of_lt_of_le hi (min_le_right _ _))
    omega

/-- The expression used by the parallel reconstruction, including the
one-based offset of Z1. Nonzero jobs load the complete saved MPIR state.
With the original finite update schedule the training tape is identical
to the full trace, for any positive interval size and any execution order. -/
theorem exact_intervals {z h : ℕ → ℂ} {count stride : ℕ} (positive : 0 < stride)
    (run : ℕ → ℂ → ℂ)
    (full : ∀ i, 1 ≤ i → i < count → run i (z i) = z (i+1))
    (seed : ℕ → ℂ) (initial : seed 0 = z 1)
    (anchors : ∀ k, 0 < k → k * stride < count → Checkpoint z (k * stride + 1) (seed k))
    (write : ∀ k i, k * stride ≤ i → i < min count ((k+1) * stride) →
      h (i+1) = replayFrom run (k * stride + 1) (seed k) (i - k * stride)) :
    ∀ j, 1 ≤ j → j ≤ count → h j = z j := by
  apply exact_training run full
  rintro (_ | i) lo hi
  · omega
  obtain ⟨k,⟨lower,upper⟩,_⟩ := interval_writer (i := i) (count := count) (by omega) positive
  refine ⟨k * stride + 1, seed k, i - k * stride, by omega, ?_, write k i lower upper⟩
  by_cases zero : k = 0
  · exact .inl (by simp [zero,initial])
  exact .inr (anchors k (by omega) (by omega))

/-- An interval writes its initial row for free and advances once per
remaining row. The last interval can have just one row. The native loop
counts updates from the occupied slots, without inspecting the order
in which the lanes finish. -/
theorem interval_updates {p stride b : ℕ} (positive : 0 < stride)
    (stored : b*stride < p) (next : p ≤ (b+1)*stride) :
    ∑ k ∈ Finset.range (b+1), (min p ((k+1)*stride) - (k*stride+1)) = p-(b+1) := by
  have regular : ∀ k ∈ Finset.range b,
      min p ((k+1)*stride) - (k*stride+1) = stride-1 := by
    intro k hk
    have le := (Nat.mul_le_mul_right stride
      (show k+1 ≤ b from Finset.mem_range.mp hk)).trans stored.le
    rw [min_eq_right le, Nat.succ_mul]
    omega
  rw [Finset.sum_range_succ,min_eq_left next,Finset.sum_congr rfl regular,
    Finset.sum_const,Finset.card_range,smul_eq_mul,Nat.mul_sub,Nat.mul_one]
  have lower := Nat.mul_le_mul_left b positive
  omega

/-- The cost comparison for a completed prefix can use the actual sum
of interval lengths less one, including the incomplete final interval. -/
theorem Path.interval_saving {t : FullReference} {fmt : SampleConversion.Format}
    {w : ℕ → ℂ} {choice : Choice} {a : Point} {es : List Engine} {k : ℕ}
    (path : Path choice t fmt w a es k) (seed : 0 < es.length)
    {p stride b extra : ℕ} (positive : 0 < stride)
    (stored : b*stride < p) (next : p ≤ (b+1)*stride) :
    es.length-1 + (∑ j ∈ Finset.range (b+1),
      (min p ((j+1)*stride) - (j*stride+1))) + extra < a.index-1 ↔
      p + extra < k + (b+1) := by
  rw [interval_updates positive stored next]
  have lower := Nat.mul_le_mul_left b positive
  exact path.discovery_saving seed (by omega)

/-- The row and product totals are observations, not consequences of
the coordinates. On the stated MT3 schedule the additional prefix
reconstruction reverses the unweighted comparison in view35_work. -/
theorem discovery_examples :
    1+(16045-1)/1024 = (16 : ℕ) ∧
    (16045-1)+(16045-16) = (32073 : ℕ) ∧
    55*16045 = (882475 : ℕ) ∧
    1+(52859-1)/2048 = (26 : ℕ) ∧
    (147354-1)+(52859-26) = (200186 : ℕ) ∧
    891846 + 3*200186 = 3*(452276-1 : ℕ) + 135579 := by decide

/-- If a map covers the equivalent of two prefix traversals and other
recovery and speculative work does not exceed one traversal, reconstruction
still leaves a strict reduction in ordinary products. This says nothing
about the wall time of fitting, storage, or publication. -/
theorem Path.twice_reused {t : FullReference} {fmt : SampleConversion.Format}
    {w : ℕ → ℂ} {choice : Choice} {a : Point} {es : List Engine} {k : ℕ}
    (path : Path choice t fmt w a es k) (seed : 0 < es.length)
    {p s extra : ℕ} (intervals : 0 < s) (cover : s ≤ p)
    (reused : 2 * p ≤ k) (paid : extra ≤ p) :
    es.length-1 + (p-s) + extra < a.index-1 :=
  (path.discovery_saving seed cover).mpr (by omega)

/-- Slots hold Z_(1+stride), Z_(1+2*stride), ... . At the next full
boundary the in-place pass exchanges slot j with slot 2*j+1 in ascending
order. Neither index of an earlier swap can touch an unread source. -/
theorem thinning_slots {j k lanes : ℕ} (earlier : j < k) (slot : k+1 < lanes) :
    j < 2*k+1 ∧ 2*j+1 < 2*k+1 ∧ 2*k+1 < 2*lanes-1 := by omega

/-- A full checkpoint table is compacted by dropping odd boundaries.
The arriving boundary fills the final new slot. These are still checkpoints
on the original target arithmetic, with exactly twice the stride. -/
theorem thin_intervals {z : ℕ → ℂ} {s lanes : ℕ} (old : ℕ → ℂ) (now : ℂ)
    (check : ∀ j, j+1 < 2*lanes → Checkpoint z ((j+1)*s + 1) (old j))
    (input : Checkpoint z ((2*lanes)*s + 1) now)
    (k : ℕ) (kept : k < lanes) :
    Checkpoint z ((k+1)*(2*s)+1) (if k+1 < lanes then old (2*k+1) else now) := by
  split
  · rw [show (k+1)*(2*s)+1 = (2*k+1+1)*s+1 by ring]
    exact check _ (by omega)
  · rw [show k+1 = lanes by omega, ← Nat.mul_assoc, Nat.mul_comm lanes 2]
    exact input

/-- At most two intervals per lane, including the partial last interval
and the one starting at Z1. The next uncaptured boundary is outside the
requested tape, so every writer can read its own saved input. -/
theorem bounded_writers {i count stride lanes saved : ℕ} (row : i < count)
    (positive : 0 < stride) (fits : saved < 2*lanes)
    (next : count ≤ (saved+1)*stride) :
    i/stride ≤ saved ∧ i/stride < 2*lanes ∧ i-i/stride*stride < stride := by
  have hi := (Nat.div_lt_iff_lt_mul positive).mpr (row.trans_le next)
  have partition := Nat.mod_add_div i stride
  rw [Nat.mul_comm stride] at partition
  have last := Nat.mod_lt i positive
  omega

/-- Growth data used only to propose precision and further fits. A row
of magnitude z has a=2z and b=2^(-1-floor(log₂ z)). The latter is
the power-of-two estimate used by the implementation. -/
structure Forecast where
  gain : ℝ
  slope : ℝ
  nonlinear : ℝ

def Forecast.step (q : Forecast) (row : ℝ × ℝ) : Forecast :=
  ⟨1 + row.1*q.gain, row.1*q.slope, q.nonlinear + row.2*q.slope⟩

def Forecast.identity : Forecast := ⟨0,1,0⟩

def Forecast.append (q piece : Forecast) : Forecast :=
  ⟨piece.slope*q.gain + piece.gain, piece.slope*q.slope,
    q.nonlinear + piece.nonlinear*q.slope⟩

/-- Folding one summary is algebraically equivalent to processing the
interior row by row. Finite forecasts may round in a different order.
No forecast participates in an accepted sample's enclosure. -/
theorem Forecast.fold_summary (q chunk : Forecast) (rows : List (ℝ × ℝ)) :
    rows.foldl step (q.append chunk) = q.append (rows.foldl step chunk) := by
  induction rows generalizing chunk with
  | nil => rfl
  | cons row rows ih =>
    simp only [List.foldl_cons]
    have one : (q.append chunk).step row = q.append (chunk.step row) := by
      simp only [step,append,mk.injEq]
      constructor
      · ring
      constructor <;> ring
    rw [one, ih]

theorem Forecast.reuse (q : Forecast) (rows : List (ℝ × ℝ)) :
    q.append (rows.foldl step identity) = rows.foldl step q := by
  rw [← fold_summary]
  have : q.append identity = q := by simp [append, identity]
  rw [this]

/-- A run stores its endpoints and can share one frozen interior.
Only when another fit actually consumes history are the widened rows
inserted before each endpoint. Ordinary rows retain their order. -/
def materialize {α : Type} (interior : List α) (ends tail : List α) : List α :=
  ends.flatMap (fun x => interior ++ [x]) ++ tail

theorem materialize_count {α : Type} (rows ends tail : List α) :
    (materialize rows ends tail).length = ends.length*(rows.length+1) + tail.length := by
  induction ends with
  | nil => simp [materialize]
  | cons z rest ih =>
    simp only [materialize, List.flatMap_cons, List.length_append,
      List.length_cons, List.length_nil, Nat.succ_mul] at ih ⊢
    omega

theorem Forecast.run (q : Forecast) (rows ends tail : List (ℝ × ℝ)) :
    (materialize rows ends tail).foldl step q =
      tail.foldl step (ends.foldl
        (fun s endpoint => (s.append (rows.foldl step identity)).step endpoint) q) := by
  induction ends generalizing q with
  | nil => simp [materialize]
  | cons z rest ih =>
    rw [List.foldl_cons, Forecast.reuse, ← ih]
    simp [materialize, List.foldl_append]

/-- Preparing the interior once and applying a summary once per
application has a strict arithmetic saving after the second use if
counting each application as one update and there are at least three
interior rows. The common endpoint work cancels. -/
theorem summary_saving {length uses : ℕ} (wide : 3 ≤ length) (many : 2 ≤ uses) :
    length + uses < length*uses := by
  have bound := Nat.mul_le_mul_left (length-1) many
  rw [Nat.sub_mul, Nat.sub_mul] at bound
  have le : uses ≤ length*uses := by
    simpa using Nat.mul_le_mul_right uses (show 1 ≤ length by omega)
  omega

/-- A materialized history is suitable for another fit when its stored
centers and enlarged radii are valid at their actual logical indices. -/
def Tape (z : ℕ → ℂ) (first : ℕ) (rows : List (ℂ × ℝ)) : Prop :=
  ∀ i (hi : i < rows.length), History z (first+i) rows[i].1 rows[i].2

theorem Tape.append {z : ℕ → ℂ} {first : ℕ} {xs ys : List (ℂ × ℝ)}
    (left : Tape z first xs) (right : Tape z (first+xs.length) ys) :
    Tape z first (xs ++ ys) := by
  intro i hi
  by_cases h : i < xs.length
  · rw [List.getElem_append_left h]
    exact left i h
  simp only [List.length_append] at hi
  rw [List.getElem_append_right (by omega : xs.length ≤ i),
    show first+i = first+xs.length+(i-xs.length) by omega]
  exact right _ (by omega)

/-- Restore the same interior before every endpoint. Each application
needs its own trained-copy evidence, even though the center and enlarged
radius are shared. A bound proved for the original traversal alone is
insufficient. The ordinary suffix starts at the exact resulting index. -/
theorem materialize_valid {t : FullReference} {fmt : SampleConversion.Format}
    {w : ℕ → ℂ} (first : ℕ) (rows ends tail : List (ℂ × ℝ))
    (copies : ∀ j, j < ends.length → ∀ i (hi : i < rows.length),
      ∃ c : TrainedCopy t fmt w (first+j*(rows.length+1)+i),
        c.fit.h c.offset = rows[i].1 ∧ c.radius = rows[i].2)
    (endpoints : ∀ j (hj : j < ends.length),
      History t.z (first+j*(rows.length+1)+rows.length) ends[j].1 ends[j].2)
    (suffix : Tape t.z (first+ends.length*(rows.length+1)) tail) :
    Tape t.z first (materialize rows ends tail) := by
  induction ends generalizing first with
  | nil => simpa [materialize] using suffix
  | cons e es ih =>
    have interior : Tape t.z first rows := by
      intro i hi
      obtain ⟨c,center,radius⟩ := copies 0 (by simp) i hi
      let p := c.protect
      have h := History.repeatRow p.past p.row p.changed p.up
      change History t.z (first+0*(rows.length+1)+i) (c.fit.h c.offset) c.radius at h
      simpa [center,radius] using h
    have last : Tape t.z (first+rows.length) [e] := by
      intro i hi
      have : i = 0 := by simpa using hi
      subst i
      simpa using! endpoints 0 (by simp)
    have rest : Tape t.z (first+(rows.length+1)) (materialize rows es tail) := by
      apply ih
      · intro j hj i hi
        rw [show first+(rows.length+1)+j*(rows.length+1) =
          first+(j+1)*(rows.length+1) by ring]
        exact copies (j+1) (by simpa using hj) i hi
      · intro j hj
        rw [show first+(rows.length+1)+j*(rows.length+1) =
          first+(j+1)*(rows.length+1) by ring]
        exact endpoints (j+1) (by simpa using hj)
      · rw [List.length_cons,Nat.succ_mul] at suffix
        rwa [show first+(rows.length+1)+es.length*(rows.length+1) =
          first+(es.length*(rows.length+1)+(rows.length+1)) by omega]
    rw [show materialize rows (e::es) tail = rows ++ [e] ++ materialize rows es tail by
      simp [materialize]]
    exact (interior.append last).append (by simpa using rest)

/-- Every closed run freezes the enlarged radius of each interior.
A subsequent fit may overwrite the mutable variations used to derive
those radii. Expansion only uses the frozen rows and immutable centers.
Each component tape is supplied by materialize_valid, including ordinary
states retained after its last completed endpoint. -/
def closedRuns (z : ℕ → ℂ) (first : ℕ) : List (List (ℂ × ℝ)) → Prop
  | [] => True
  | xs :: rest => Tape z first xs ∧ closedRuns z (first+xs.length) rest

theorem closedRuns.restore {z : ℕ → ℂ} {first : ℕ} {runs : List (List (ℂ × ℝ))}
    (valid : closedRuns z first runs) : Tape z first runs.flatten := by
  induction runs generalizing first with
  | nil => intro i hi; simp at hi
  | cons xs rest ih =>
    rw [closedRuns] at valid
    exact valid.1.append (ih valid.2)

/-- With a fit length no greater than the materialized prefix, the
fitter reads only the original prefix and the latest saved state. The
logical starting index still includes all completed copies. -/
theorem shorter_reads {α : Type} (baseRows middle : List α) (last : α)
    {n : ℕ} (short : n ≤ baseRows.length) :
    (baseRows ++ middle ++ [last]).take n = baseRows.take n ∧
    (baseRows ++ middle ++ [last]).getLast? = some last ∧
    (baseRows ++ middle ++ [last]).length = baseRows.length + middle.length + 1 := by
  rw [List.append_assoc,List.take_append_of_le_length short]
  simp [Nat.add_assoc]

/-- A frozen run with at least one complete block stores one radius
per interior position, one state per endpoint, and the ordinary suffix.
Count logical entries only, without assuming identical byte widths. -/
theorem frozen_saving (interior blocks suffix : ℕ) (live : 1 ≤ blocks) :
    interior + blocks + suffix + (blocks-1)*interior =
      blocks*(interior+1) + suffix := by
  rw [Nat.sub_mul,Nat.mul_add,Nat.one_mul,Nat.mul_one]
  have h := Nat.mul_le_mul_right interior live
  omega

/-- At a protected map boundary a failed rejoin leaves the last exact
checkpoint behind the current row. Repairing immediately preserves the
published path. If a later repair would still use that checkpoint after
crossing the protected prefix, the extra replay alone can cover every
possible skip in this block. No prediction of failure or timing is implied. -/
theorem Path.protected_repair {t : FullReference} {fmt : SampleConversion.Format}
    {w : ℕ → ℂ} {choice : Choice} {a : Point} {es : List Engine} {k : ℕ}
    {i n shift length : ℕ} {u : ℂ}
    (path : Path choice t fmt w a es k) (anchor : Checkpoint t.z i u)
    (run : ℕ → ℂ → ℂ) (endAt : a.index = i+n)
    (full : ∀ j < n, run (i+j) (t.z (i+j)) = t.z (i+j+1))
    (guard : length-shift ≤ shift) :
    Path choice t fmt w ⟨a.index,t.z a.index,0⟩ es k ∧ n < a.index-1 ∧
    ∀ later, a.index + shift ≤ later → n + (length-shift) ≤ later-i := by
  obtain ⟨less,repaired⟩ := path.repair anchor run n endAt full
  rw [anchor.replay run n full, ← endAt] at repaired
  exact ⟨repaired, less, by intro later crosses; omega⟩

/-- Compare a successful run to a second, ordinary projection of its own
finite target. Binary32 publication can have both extraction and narrowing
error. The estimate includes native subnormal grids. -/
def projectionFactor (f : SampleConversion.Format) : ℝ :=
  if f.narrows then 1/2 + 1/2^29 else 1/2

theorem projection_allowance (f : SampleConversion.Format) (x : ℝ) :
    SampleConversion.allowance f x ≤ projectionFactor f * spacing f x := by
  let e := SampleConversion.exponent x
  have finer : f.extractionUnit e ≤ f.narrowingUnit e / 2^29 := by
    have shifts : f.extractionShift e ≤ f.narrowingShift e - 29 := by
      unfold SampleConversion.Format.extractionShift SampleConversion.Format.narrowingShift
      split <;> omega
    calc
      _ ≤ (2 : ℝ) ^ (f.narrowingShift e - 29) :=
        zpow_le_zpow_right₀ (by norm_num) shifts
      _ = _ := by
        rw [zpow_sub₀ (by norm_num : (2:ℝ) ≠ 0)]
        unfold SampleConversion.Format.narrowingUnit
        norm_num
  have pos := f.extractionUnit_pos e
  have npos := f.narrowingUnit_pos e
  unfold projectionFactor SampleConversion.allowance spacing
  by_cases small : f.narrows = true
  · simp only [ite_eq_left small]
    split <;> linarith! only [finer, npos]
  · simp only [ite_eq_right small]
    split <;> linarith! only [pos]

theorem comparison_gap {f : SampleConversion.Format} {x a b : ℝ}
    (checked : |a-x| < spacing f x) (plain : SampleConversion.convert f x = some b) :
    |a-b| < (1+projectionFactor f) * spacing f x := by
  have ordinary := (SampleConversion.convert_error plain).trans (projection_allowance f x)
  rw [abs_sub_comm] at ordinary
  exact (abs_sub_le a x b).trans_lt
    ((add_lt_add_of_lt_of_le checked ordinary).trans_eq (by ring))

/-- On a common grid, neighboring words are the only possible mismatch.
The same-grid premise matters near a change of binade. -/
theorem common_grid {f : SampleConversion.Format} {x a b : ℝ} {i j : ℤ}
    (checked : |a-x| < spacing f x) (plain : SampleConversion.convert f x = some b)
    (left : a = (i:ℝ) * spacing f x) (right : b = (j:ℝ) * spacing f x) :
    i = j ∨ i+1 = j ∨ j+1 = i := by
  have positive := (abs_nonneg _).trans_lt checked
  have small : 1+projectionFactor f < 2 := by
    unfold projectionFactor
    split <;> norm_num
  have gap := (comparison_gap checked plain).trans
    (mul_lt_mul_of_pos_right small positive)
  rw [left,right,← sub_mul,abs_mul,abs_of_pos positive] at gap
  have two := abs_lt.mp (lt_of_mul_lt_mul_right gap positive.le)
  have lo : (-2:ℤ) < i-j := by exact_mod_cast two.1
  have hi : i-j < (2:ℤ) := by exact_mod_cast two.2
  omega

end
end FractalSharkProofs.ReferenceOrbit.HierarchicalReference
