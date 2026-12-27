module

public import FractalSharkProofs.ReferenceOrbit.LAv3Execute
public import FractalSharkProofs.ReferenceOrbit.LAv3Mantissa
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The integer test in LAv3Step.h and the operations bypassed by ScalarTail.
The recurrence and the successor load are shared by both loops. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.ScalarScreen
open CpuArithmetic LAv2Handoff ScalarRebase FastTail

/-- Raw exponent field after stripping the sign and fraction. -/
structure Field where
  stored : ℤ
  raw : ℤ

def bias : Mantissa → ℤ
  | .binary32 => 127
  | .binary64 => 1023

def Field.bin (w : Field) (f : Mantissa) := w.stored + (w.raw - bias f)

def valid (f : Mantissa) (w : Field) (lower : ℤ) : Bool :=
  decide (-67108864 ≤ w.stored ∧ w.stored ≤ 3 ∧ lower ≤ w.raw - bias f ∧ w.raw ≤ bias f)

structure Pair where
  x : Field
  y : Field

def Pair.bin (p : Pair) (f : Mantissa) := max (p.x.bin f) (p.y.bin f)

def accept (f : Mantissa) (z d : Pair) (cursor last : ℕ) : Bool :=
  decide (cursor + 1 < last) && valid f z.x (-1) && valid f z.y (-1) &&
  valid f d.x 0 && valid f d.y 0 && decide (z.bin f ≤ -1 ∧ d.bin f + 3 ≤ z.bin f)

theorem range {f : Mantissa} {w : Field} {l : ℤ} (ok : valid f w l) (hl : -1 ≤ l) :
    0 < w.raw ∧ w.raw < 2*bias f+1 ∧ -67108865 ≤ w.bin f ∧ w.bin f ≤ 3 ∧
    ∀ k : ℤ, -126 ≤ k → k ≤ 6 → inRange (2*w.stored+k) := by
  simp only [valid,decide_eq_true_iff] at ok
  have b : 127 ≤ bias f := by cases f <;> decide
  unfold Field.bin inRange
  refine ⟨by omega,by omega,by omega,by omega,?_⟩
  intro k lo hi
  omega

noncomputable section

/-- IEEE normal decoding contract, with unrestricted sign. The implementation
rejects every nonnormal field before using this interpretation. -/
def Decode (f : Mantissa) (w : Field) (v : ℝ) : Prop :=
  0 < w.raw → w.raw < 2*bias f+1 →
    ∃ m : ℝ, 1 ≤ |m| ∧ |m| < 2 ∧ v = (m * pow2 (w.raw - bias f)) * pow2 w.stored

def Represents (f : Mantissa) (w : Pair) (v : ℂ) : Prop :=
  Decode f w.x v.re ∧ Decode f w.y v.im

theorem component {f : Mantissa} {w : Field} {v : ℝ} {l : ℤ}
    (decode : Decode f w v) (ok : valid f w l) (hl : -1 ≤ l) :
    pow2 (w.bin f) ≤ |v| ∧ |v| < 2 * pow2 (w.bin f) := by
  obtain ⟨a,b,_⟩ := range ok hl
  obtain ⟨m,lo,hi,rfl⟩ := decode a b
  rw [mul_assoc, mul_comm (pow2 _), ← pow2_add, abs_mul, abs_of_pos (pow2_pos _)]
  exact ⟨le_mul_of_one_le_left (pow2_pos _).le lo, mul_lt_mul_of_pos_right hi (pow2_pos _)⟩

theorem pair_bin {f : Mantissa} {p : Pair} {v : ℂ} {l : ℤ} (r : Represents f p v)
    (x : valid f p.x l) (y : valid f p.y l) (hl : -1 ≤ l) : Bin v (p.bin f) := by
  have hx := component r.1 x hl
  have hy := component r.2 y hl
  have h : pow2 (p.bin f) = max (pow2 (p.x.bin f)) (pow2 (p.y.bin f)) := by
    have mono : Monotone pow2 := fun _ _ h => zpow_le_zpow_right₀ (by norm_num) h
    exact mono.map_max
  change pow2 (p.bin f) ≤ max |v.re| |v.im| ∧ max |v.re| |v.im| < pow2 (p.bin f+1)
  rw [pow2_add, h, show pow2 1 = 2 by norm_num [pow2], mul_comm]
  refine ⟨max_le_max hx.1 hy.1, max_lt ?_ ?_⟩
  · exact hx.2.trans_le (mul_le_mul_of_nonneg_left (le_max_left _ _) (by norm_num))
  · exact hy.2.trans_le (mul_le_mul_of_nonneg_left (le_max_right _ _) (by norm_num))

theorem accepted {f : Mantissa} {z d : Pair} {i n : ℕ} {a b : ℂ}
    (hz : Represents f z a) (hd : Represents f d b) (pass : accept f z d i n) :
    i+1 < n ∧ Screen a b (z.bin f) := by
  simp only [accept,Bool.and_eq_true,decide_eq_true_iff] at pass
  obtain ⟨⟨⟨⟨⟨h,zx⟩,zy⟩,dx⟩,dy⟩,top,gap⟩ := pass
  exact ⟨h,pair_bin hz zx zy le_rfl,top,.inr ⟨_,pair_bin hd dx dy (by decide),gap⟩⟩

/-- Smallest precision is 24 significant bits. This bound also covers
subnormal results. Zero is handled by the separate exact case below. -/
theorem unit_bound (f : Mantissa) {x : ℝ} (hx : x ≠ 0) (h : |x| ≤ 64) :
    f.unit x ≤ pow2 (-16) := by
  have hi : |x| < (2:ℝ)^(7:ℤ) := by norm_num; linarith
  have he : Int.log 2 |x| < 7 :=
    (Int.lt_zpow_iff_log_lt (by decide : 1 < 2) (abs_pos.mpr hx)).mp (by norm_num; norm_num at hi; exact hi)
  apply zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2)
  unfold SampleConversion.exponent
  cases f <;> simp only [Mantissa.bits,Mantissa.subnormalShift] <;> omega

private theorem rounded_error {f : Mantissa} {m t : ℝ} (size : |m| ≤ 64)
    (round : f.round m = some t) : |t-m| ≤ 1/131072 := by
  by_cases z : m = 0
  · simp [Mantissa.round,z] at round
    simp [← round,z]
  have q := (Mantissa.round_error round).trans (div_le_div_of_nonneg_right
    (unit_bound f z size) (by norm_num))
  norm_num [pow2] at q
  linarith

open GPU.NativeLAv2

/-- Flushing either aligned addend and the output in binary32 costs
at most three minimum normal mantissas in addition to rounding. -/
theorem flushed_sum {a b t : ℝ} (ha : |a| ≤ 32) (hb : |b| ≤ 32)
    (round : Mantissa.binary32.round (flush32 a + flush32 b) = some t) :
    |flush32 t - (a+b)| ≤ 1/65536 := by
  have shrinks (x : ℝ) : |flush32 x| ≤ |x| := by
    unfold flush32
    split
    · rw [abs_zero]; exact abs_nonneg _
    exact le_rfl
  have size : |flush32 a + flush32 b| ≤ 64 :=
    (abs_add_le _ _).trans ((add_le_add ((shrinks _).trans ha)
      ((shrinks _).trans hb)).trans (by norm_num))
  have bound (x : ℝ) : |flush32 x - x| ≤ 1/1048576 :=
    (flush32_error x).trans (by norm_num [minNormal32,pow2])
  rw [abs_le]
  constructor <;> linarith only [abs_le.mp (rounded_error size round), abs_le.mp (bound a),
    abs_le.mp (bound b),abs_le.mp (bound t)]

/-- Local instruction alternatives, in decoded units. The ordinary case
is nearest-even on an aligned mantissa. The cutoff case discards an
operand at least 120 exponent positions below the destination. The top
exponent is e for reconstruction and 2e for both squared norms. -/
inductive Eval (f : Mantissa) (top : ℤ) (x out : ℝ) : Prop
  | exact (same : out = x)
  | rounded (k : ℤ) (m t : ℝ) (scale : k ≤ top + 2) (size : |m| ≤ 64)
      (input : x = m * pow2 k) (round : f.round m = some t) (output : out = t * pow2 k)
  | flushed (k : ℤ) (a b t : ℝ) (format : f = .binary32)
      (scale : k ≤ top + 2) (ha : |a| ≤ 32) (hb : |b| ≤ 32)
      (input : x = (a+b) * pow2 k) (round : f.round (flush32 a + flush32 b) = some t)
      (output : out = flush32 t * pow2 k)
  | cutoff (k j : ℤ) (m : ℝ) (scale : k ≤ top + 2) (gap : j + 120 ≤ k)
      (size : |m| ≤ 64) (lost : x = out + m * pow2 j)

theorem allowance {f : Mantissa} {e : ℤ} {x y : ℝ} (h : Eval f e x y) :
    |y-x| ≤ pow2 e / 4096 := by
  have pos := pow2_pos e
  have upper (k : ℤ) (hk : k ≤ e+2) : pow2 k ≤ pow2 e * 4 := by
    have p : pow2 k ≤ pow2 (e+2) := zpow_le_zpow_right₀ (by norm_num) hk
    rwa [pow2_add, show pow2 2 = 4 by norm_num [pow2]] at p
  cases h with
  | exact same => rw [same,sub_self,abs_zero]; positivity
  | rounded k m t scale size input round output =>
    rw [input,output,← sub_mul,abs_mul,abs_of_pos (pow2_pos _)]
    apply (mul_le_mul (rounded_error size round) (upper _ scale) (pow2_pos _).le (by norm_num)).trans
    linarith
  | flushed k a b t format scale ha hb input round output =>
    subst f
    rw [input,output,← sub_mul,abs_mul,abs_of_pos (pow2_pos _)]
    apply (mul_le_mul (flushed_sum ha hb round) (upper _ scale) (pow2_pos _).le (by norm_num)).trans
    linarith
  | cutoff k j m scale gap size lost =>
    have tiny : pow2 j ≤ pow2 (e + (-20)) :=
      zpow_le_zpow_right₀ (by norm_num) (by omega)
    rw [pow2_add, show pow2 (-20) = 1/1048576 by norm_num [pow2]] at tiny
    rw [lost,show y - (y + m * pow2 j) = -(m * pow2 j) by ring,abs_neg,
      abs_mul,abs_of_pos (pow2_pos _)]
    apply (mul_le_mul size tiny (pow2_pos _).le (by norm_num)).trans
    linarith

/-- Each emitted square is rounded before the alignment of the pair.
A value-preserving final reduction has no additional charge. -/
def Squares (f : Mantissa) (e : ℤ) (z : ℂ) (out : ℝ) : Prop :=
  ∃ x y, Eval f (e+e) (z.re*z.re) x ∧ Eval f (e+e) (z.im*z.im) y ∧
    Eval f (e+e) (x+y) out

theorem squares_error {f : Mantissa} {e : ℤ} {z : ℂ} {out : ℝ} (h : Squares f e z out) :
    |out - Complex.normSq z| ≤ (pow2 e)^2/16 := by
  obtain ⟨x,y,hx,hy,hs⟩ := h
  have a := abs_le.mp (allowance hx)
  have b := abs_le.mp (allowance hy)
  have c := abs_le.mp (allowance hs)
  rw [pow2_add] at a b c
  rw [Complex.normSq_apply,abs_le]
  constructor <;> nlinarith only [a,b,c,sq_nonneg (pow2 e)]

structure Operations (f : Mantissa) (e : ℤ) (a : Arithmetic) (z d : ℂ) : Prop where
  real : Eval f e (z.re + d.re) (a.reconstruct z d).re
  imag : Eval f e (z.im + d.im) (a.reconstruct z d).im
  value : Squares f e (a.reconstruct z d) (a.normSq (a.reconstruct z d))
  displacement : Squares f e d (a.normSq d)

theorem accuracy {f : Mantissa} {e : ℤ} {a : Arithmetic} {z d : ℂ}
    (h : Operations f e a z d) : Accuracy a z d (2^e) := by
  refine ⟨?_,squares_error h.value,squares_error h.displacement⟩
  have weak : pow2 e / 4096 ≤ pow2 e / 8 := by linarith [pow2_pos e]
  exact max_le ((allowance h.real).trans weak) ((allowance h.imag).trans weak)

variable {p : Prefix} {a : Arithmetic} {dc : ℂ}

/-- The fields must be those returned by the sequential reader and the
actual update. No bound on recurrence or incoming orbit error is used. -/
structure Inputs (p : Prefix) (a : Arithmetic) (dc : ℂ) where
  format : Mantissa
  reference : ScalarRebase.State p → Pair
  delta : ScalarRebase.State p → Pair
  load : ∀ s, Represents format (reference s) (p.sample s.cursor.succ)
  step : ∀ s, Represents format (delta s) (nextDelta a dc s)
  original : ∀ s, accept format (reference s) (delta s) s.cursor.val p.last →
    Operations format ((reference s).bin format) a (p.sample s.cursor.succ) (nextDelta a dc s)

def policy (w : Inputs p a dc) : Policy p a dc where
  take s := accept w.format (w.reference s) (w.delta s) s.cursor.val p.last
  proof s h := by
    obtain ⟨live,pass⟩ := accepted (w.load s) (w.step s) h
    exact ⟨live,_,pass,accuracy (w.original s h)⟩

theorem same_tail (w : Inputs p a dc) (n : ℕ) (s : ScalarRebase.State p) :
    loop (policy w) n s = ScalarRebase.run a dc n s := identical _ _ _

/-- A sequential reader, including a decompressor, can carry private state.
On a hit its advanced state is precisely the unscreened continuation.
The rewind case is ruled out even when the original comparison is rounded. -/
theorem same_successor (w : Inputs p a dc) (s : ScalarRebase.State p)
    (h : (policy w).take s = true) {α : Type} (rewind advanced : α) :
    a.normSq (evaluated a dc s) < 4 ∧
    (if shouldRebase a dc s then rewind else advanced) = advanced ∧
    (commit a dc s).cursor.val = s.cursor.val+1 ∧
    (commit a dc s).delta = nextDelta a dc s := by
  obtain ⟨live,e,screen,ok⟩ := (policy w).proof s h
  obtain ⟨le,sep⟩ := safe screen ok
  have no : ¬shouldRebase a dc s := not_or_intro (not_lt.mpr sep) live.ne
  rw [ite_eq_right no,commit,dite_eq_right no]
  exact ⟨le,rfl,rfl,rfl⟩

open GPU.Dispatch GPU.WholeOrbit

/-- Agreement of the actual next sample with the modeled read is
independent of the recurrence used between waypoints. On a hit the
advanced cache remains valid at the committed, nonterminal index. -/
theorem compressed_successor (w : Inputs p a dc) (s : ScalarRebase.State p)
    (h : (policy w).take s = true) (t : SimpleReplay.Table ℂ 0) (step : ℂ → ℂ)
    (c : SimpleReplay.Cache ℂ) (valid : c.Valid t step) (atCursor : c.sample = s.cursor.val)
    (read : ∀ i, p.sample i = t.read step i.val) :
    (c.next t step).Valid t step ∧
    (c.next t step).sample = (commit a dc s).cursor.val ∧
    (c.next t step).value = p.sample s.cursor.succ ∧
    (commit a dc s).delta = nextDelta a dc s := by
  obtain ⟨_,_,cursor,delta⟩ := same_successor w s h c (c.next t step)
  refine ⟨SimpleReplay.Cache.next_valid valid,?_,?_,delta⟩
  · rw [cursor,← atCursor,SimpleReplay.Cache.next]
    split <;> rfl
  · rw [SimpleReplay.Cache.sequential_read valid,atCursor,read]
    rfl

theorem compressed_pixel {anchor : ℂ} (d : Device anchor) (fuel : ℕ) (t : SimpleReplay.Table ℂ 0)
    (copy : Copied d fuel t) (live : 0 < t.last) (pixel : ℂ) (cap : ℕ)
    (w : Inputs (replayed d fuel t copy) scalar (pixel-anchor)) :
    (loop (policy w) cap ⟨0,⟨0,live⟩,0⟩).observed = direct pixel cap 0 := by
  rw [same_tail]
  exact GPU.WholeOrbit.compressed_pixel d fuel t copy live pixel cap

/-- Construct the AT seed and LA trace from their evaluators. Only
the numerical margins on this actual trace and the instruction contracts
are inputs. The scalar shortcut needs no independent correctness oracle. -/
theorem generated_pixel {m : LAv2AT.Model} (d : Device m.anchor) (n : ℕ)
    (r : Pipeline.Recipe (delivered d n)) (live : 0 < (delivered d n).last)
    (atOp : LAv2AT.Arithmetic m) (enabled : Bool) (limit : ℕ) (threshold radius : ℝ)
    (hat : ATEscape.InitialMargins atOp enabled limit threshold radius)
    (op : Pipeline.Ops) {arith : Arithmetic}
    (b : ErrorBudget (p := delivered d n) arith m.anchor m.offset)
    (w : Inputs (delivered d n) arith m.offset)
    (memory : ℕ → ℕ) (stride row col : ℕ) :
    let seed := LAv2AT.initializePixel atOp.step atOp.measure atOp.decode enabled m.length limit
      m.offset 0 threshold radius
    let ok : seed.iterations ≤ limit := LAv2AT.initialize_iterations_le atOp.step atOp.measure
      atOp.decode enabled m.length limit m.offset 0 threshold radius
    let tr := Pipeline.traverse r m.anchor m.offset limit live op seed ok
    let start := atOp.initialBound enabled limit 0 threshold radius
    let s := tr.1.state
    Escape.TraceMargins m.target (fun _ => 0) start tr.2.val →
    Guards b m.target (limit-s.iteration) s (tr.2.val.bound m.target (fun _ => 0) start) →
    memory (GPU.Raster.index stride row col) =
      (loop (policy w) (limit-s.iteration) s).observed.1 →
    memory (GPU.Raster.index stride row col) = (direct m.target limit 0).1 := by
  intro seed ok tr start s la tail write
  exact Pipeline.from_reference d n r live atOp enabled limit threshold radius hat
    tr.2.val la b tail (policy w) memory stride row col write

end
end FractalSharkProofs.ReferenceOrbit.LAv3.ScalarScreen
