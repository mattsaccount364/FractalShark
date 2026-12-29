module

public import FractalSharkProofs.ReferenceOrbit.CertifiedReturnMap
public import FractalSharkProofs.ReferenceOrbit.GPU.Orbit
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Bounds for the hybrid reference generator. All trajectories use the
same parameter. The target is finite ST, including its independent local
rounding. Capture clips only the CPU copy. After a certified prefix the
CPU can use an entire block or a perturbation step. If a gate remains
inconclusive the owner discards the complete speculative stream. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HybridReturnMap
noncomputable section

open CertifiedReturnMap

/-- The capture kernel writes the upper words of each unsigned magnitude.
The relative sign is stored separately. Scaling by the bit position of
the first discarded unit gives the absolute bound for either sign. -/
theorem discard_low (w bits : ℕ) :
    w / 2^bits * 2^bits ≤ w ∧ w < w / 2^bits * 2^bits + 2^bits := by
  have h := Nat.mod_lt w (show 0 < 2^bits by positivity)
  have d := Nat.div_add_mod w (2^bits)
  rw [Nat.mul_comm (2^bits)] at d
  omega

/-- Dropping any number of low words loses less than one retained unit.
The sign bit multiplies both operands by the same sign. -/
theorem signed_window (w bits : ℕ) (unit : ℝ) (negative : Bool) (hu : 0 < unit) :
    let sign : ℝ := if negative then -1 else 1
    |sign*((w : ℝ)*unit) - sign*((↑(w / 2^bits * 2^bits : ℕ) : ℝ)*unit)| <
      2^bits*unit := by
  let m := w / 2^bits * 2^bits
  have lo : (m : ℝ) ≤ w := by exact_mod_cast (discard_low w bits).1
  have hi : (w : ℝ) < (m : ℝ) + 2^bits := by exact_mod_cast (discard_low w bits).2
  have small := mul_lt_mul_of_pos_right hi hu
  have left := mul_le_mul_of_nonneg_right lo hu.le
  change |(if negative then (-1:ℝ) else 1) * ((w:ℝ)*unit) -
      (if negative then (-1:ℝ) else 1) * ((m:ℝ)*unit)| < _
  cases negative <;> simp only [Bool.false_eq_true, ite_false, ite_true, one_mul, neg_one_mul] <;>
    rw [abs_lt] <;> constructor <;> linarith only [left, small]

theorem complex_window {G H : ℂ} {q : ℝ}
    (hx : |H.re-G.re| ≤ q) (hy : |H.im-G.im| ≤ q) :
    ‖H-G‖ ≤ 2*q := by
  rw [two_mul]
  exact (Complex.norm_le_abs_re_add_abs_im _).trans (add_le_add hx hy)

/-- The two projection gates pay different clipping errors. Training still
uses the enclosing disk. Neither clipping error feeds the next GPU product. -/
theorem window_radii {s g h : ℂ} {E x y : ℝ} (gpu : ‖g-s‖ ≤ E)
    (cx : |h.re-g.re| ≤ x) (cy : |h.im-g.im| ≤ y) :
    |h.re-s.re| ≤ E+x ∧ |h.im-s.im| ≤ E+y ∧ ‖h-s‖ ≤ E+(x+y) := by
  have coord {a b c : ℝ} (e : |b-c| ≤ E) {r : ℝ} (clip : |a-b| ≤ r) :
      |a-c| ≤ E+r := by
    rw [show a-c = (b-c)+(a-b) by ring]
    exact (abs_add_le _ _).trans (add_le_add e clip)
  refine ⟨coord (by simpa using (Complex.abs_re_le_norm _).trans gpu) cx,
          coord (by simpa using (Complex.abs_im_le_norm _).trans gpu) cy, ?_⟩
  rw [show h-s = (g-s)+(h-g) by ring]
  exact add_ball gpu ((Complex.norm_le_abs_re_add_abs_im _).trans (add_le_add cx cy))

/-- Touching a boundary is inconclusive even when the projections agree.
A window filled with leading ones is exactly one clip unit below one. -/
theorem touches_upper {u E : ℝ} (clip : u ≤ E) :
    ¬ E < 1 - (1-u) := by linarith only [clip]

/-- A strict failure does not entail different words. For the final
control cell below one, any positive displacement from the upper edge
no larger than one clip unit yields the same narrow-format projection.
The error interval can still touch one, so the gate must reject it. -/
theorem clipped_seed {u v E : ℝ} (positive : 0 < v) (inside : v ≤ u)
    (small : u ≤ (2 : ℝ) ^ (-53 : ℤ)) (clip : u ≤ E) :
    SampleConversion.key .hdr32 (1-u) = SampleConversion.key .hdr32 (1-v) ∧
      ¬ E < 1 - |1-u| := by
  let cell : MT9.ConversionBin :=
    ⟨1 - (2 : ℝ) ^ (-53 : ℤ), 1, by norm_num, by norm_num⟩
  have norm : cell.normalized := by
    refine ⟨2^53-1, 0, ?_, ?_, ?_, ?_⟩ <;> norm_num [cell]
  have lower : 0 < 1-u := cell.lower_pos.trans_le (sub_le_sub_left small 1)
  have upper : 0 < 1-v := lower.trans_le (sub_le_sub_left inside 1)
  have c₁ : cell.contains (1-u) := by
    unfold MT9.ConversionBin.contains
    rw [abs_of_pos lower]
    exact ⟨sub_le_sub_left small 1, sub_lt_self _ (positive.trans_le inside)⟩
  have c₂ : cell.contains (1-v) := by
    unfold MT9.ConversionBin.contains
    rw [abs_of_pos upper]
    exact ⟨sub_le_sub_left (inside.trans small) 1, sub_lt_self _ positive⟩
  refine ⟨SampleConversion.bin_key_constant _ cell norm c₁ c₂
    (by simp [not_lt_of_ge lower.le, not_lt_of_ge upper.le]) (by simp [SampleConversion.Format.narrows]), ?_⟩
  rw [abs_of_pos lower]
  exact touches_upper clip

theorem sub_ball {x y : ℂ} {a b : ℝ} (hx : ‖x‖ ≤ a) (hy : ‖y‖ ≤ b) :
    ‖x-y‖ ≤ a+b := (norm_sub_le ..).trans (add_le_add hx hy)

/-- The paired ST noise fits the same allowance as a Direct and ST step.
The enclosure for a Direct step is supplied separately by the arithmetic
contract. A failed input-domain check never invokes this lemma. -/
theorem st_noise {p : MPIR.Precision} {c x x' y y' : State p}
    (sx : SingleThreaded.Step c x x') (sy : SingleThreaded.Step c y y')
    (hc : norm1 c.value ≤ 8) (hx : ‖x.value‖ ≤ 4) (hy : ‖y.value‖ ≤ 4) :
    ‖(x'.value - (x.value^2+c.value)) - (y'.value - (y.value^2+c.value))‖ ≤
      2^12 * p.errorUnit := by
  refine (pair_noise sx sy hx hy).trans ?_
  unfold noise
  have h := mul_le_mul_of_nonneg_left hc p.errorUnit_pos.le
  linarith only [h, p.errorUnit_pos]

/-- The GPU and ST steps use different schedules and may even store
different approximations to c. The two GPU hypotheses are the error
contract for parameter loading and the normalized fused product. -/
theorem gpu_noise {p : MPIR.Precision} {c x x' : State p} {g g' cg : ℂ}
    (sx : SingleThreaded.Step c x x') (hc : norm1 c.value ≤ 8) (hx : ‖x.value‖ ≤ 4)
    (load : ‖cg-c.value‖ ≤ 16*p.errorUnit)
    (fused : ‖g'-(g^2+cg)‖ ≤ 64*p.errorUnit) :
    ‖(g'-g^2)-(x'.value-x.value^2)‖ ≤ 2^12 * p.errorUnit := by
  rw [show (g'-g^2)-(x'.value-x.value^2) =
      (g'-(g^2+cg)) + (cg-c.value) - (x'.value-(x.value^2+c.value)) by ring]
  refine (sub_ball (add_ball fused load) (step_noise sx hx)).trans ?_
  have h := mul_le_mul_of_nonneg_left hc p.errorUnit_pos.le
  linarith only [h, p.errorUnit_pos]

/-- A GPU step can use an odd number of 32-bit words. Its grid is
indexed directly by bits, even when no 64-bit MPIR width matches. -/
def unitAt (bits : ℕ) : ℝ := (2 : ℝ) ^ (-(bits : ℤ))

theorem unitAt_pos (bits : ℕ) : 0 < unitAt bits := by
  unfold unitAt
  positivity

theorem unitAt_host (p : MPIR.Precision) : unitAt p.bits = p.errorUnit :=
  p.errorUnit_eq.symm

/-- Both coordinates use their own leading bit. At least P significant
bits means that one grid unit costs at most 2^(1-P) times the magnitude.
An exact zero can use any positive grid. -/
def Wide (bits : ℕ) (q : GPU.OutputGrid) (z : ℂ) : Prop :=
  (z.re = 0 ∨ q.re ≤ 2*unitAt bits*|z.re|) ∧
  (z.im = 0 ∨ q.im ≤ 2*unitAt bits*|z.im|)

/-- The same relative bound on the components also bounds the complex
norm. Squaring avoids a spurious factor of two at each truncation. -/
theorem relative_norm {z w : ℂ} {r : ℝ} (hr : 0 ≤ r)
    (hx : |w.re| ≤ r*|z.re|) (hy : |w.im| ≤ r*|z.im|) :
    ‖w‖ ≤ r*‖z‖ := by
  have a := pow_le_pow_left₀ (abs_nonneg _) hx 2
  have b := pow_le_pow_left₀ (abs_nonneg _) hy 2
  rw [mul_pow, sq_abs, sq_abs] at a b
  apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hr (norm_nonneg _))).mp
  rw [mul_pow, ← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq,
    Complex.normSq_apply, Complex.normSq_apply]
  linarith only [a,b]

theorem wide_store {bits : ℕ} {q : GPU.OutputGrid} {z : ℂ}
    (hq : Wide bits q z) :
    ‖q.store z‖ ≤ ‖z‖ ∧ ‖q.store z-z‖ ≤ 2*unitAt bits*‖z‖ := by
  have err (x u : ℝ) (pos : 0 < u) (wide : x = 0 ∨ u ≤ 2*unitAt bits*|x|) :
      |MPIR.truncate x u - x| ≤ 2*unitAt bits*|x| := by
    rcases wide with h | h
    · simp [h, MPIR.truncate]
    · exact (MPIR.truncate_bounds _ pos).2.trans h
  constructor
  · rw [← one_mul ‖z‖]
    apply relative_norm zero_le_one
    · rw [one_mul]
      exact (MPIR.truncate_bounds _ q.re_pos).1
    · rw [one_mul]
      exact (MPIR.truncate_bounds _ q.im_pos).1
  · exact relative_norm (mul_nonneg (by norm_num) (unitAt_pos bits).le)
      (err _ _ q.re_pos hq.1) (err _ _ q.im_pos hq.2)

/-- The bucket conversion and the active prefix may each truncate c.
Both grids contract magnitude, so the second allowance uses the same
radius as the first. -/
theorem parameter_load {bits : ℕ} {c : ℂ} {bucket active : GPU.OutputGrid}
    (hc : ‖c‖ ≤ 4) (hb : Wide bits bucket c) (ha : Wide bits active (bucket.store c)) :
    ‖active.store (bucket.store c)‖ ≤ 4 ∧
    ‖active.store (bucket.store c)-c‖ ≤ 16*unitAt bits := by
  obtain ⟨b,be⟩ := wide_store hb
  obtain ⟨a,ae⟩ := wide_store ha
  refine ⟨a.trans (b.trans hc), ?_⟩
  rw [show active.store (bucket.store c)-c =
    (active.store (bucket.store c)-bucket.store c) + (bucket.store c-c) by ring]
  refine (add_ball ae be).trans ?_
  have k := mul_nonneg (show (0:ℝ) ≤ 2 by norm_num) (unitAt_pos bits).le
  linarith only [mul_le_mul_of_nonneg_left (b.trans hc) k, mul_le_mul_of_nonneg_left hc k]

/-- Discharge the two GPU inequalities in gpu_noise for the fused orbit
model. Only the normalized widths, exact fused schedule and the domain
checks need to be supplied by the device implementation. -/
theorem fused_grid_noise {p : MPIR.Precision} {c x y : State p}
    {g : ℂ} {bucket active output : GPU.OutputGrid}
    (sx : SingleThreaded.Step c x y) (hc : ‖c.value‖ ≤ 4)
    (hx : ‖x.value‖ ≤ 4) (hg : ‖g‖ ≤ 4)
    (hb : Wide p.bits bucket c.value) (ha : Wide p.bits active (bucket.store c.value))
    (ho : Wide p.bits output (GPU.fusedOrbit (active.store (bucket.store c.value)) g)) :
    ‖(output.store (GPU.fusedOrbit (active.store (bucket.store c.value)) g)-g^2) -
      (y.value-x.value^2)‖ ≤ 2^12*p.errorUnit := by
  obtain ⟨cg,load⟩ := parameter_load hc hb ha
  have hc1 : norm1 c.value ≤ 8 := by
    unfold norm1
    linarith only [(Complex.abs_re_le_norm _).trans hc, (Complex.abs_im_le_norm _).trans hc]
  rw [unitAt_host] at load
  apply gpu_noise sx hc1 hx load
  have h := (wide_store ho).2
  rw [unitAt_host] at h
  rw [GPU.fusedOrbit_eq] at h ⊢
  refine h.trans ?_
  have size := add_ball (mul_ball hg hg) cg
  rw [← sq] at size
  linarith only [mul_le_mul_of_nonneg_left size (mul_nonneg (by norm_num : (0:ℝ) ≤ 2)
    p.errorUnit_pos.le), p.errorUnit_pos]

theorem entry_disk {u r : ℂ} {E M : ℝ}
    (he : ‖u-r‖ ≤ E) (inside : ‖r‖+E < M) : ‖u^2‖ ≤ M^2 := by
  have h : ‖u‖ ≤ ‖r‖+E := by simpa using add_ball (le_refl ‖r‖) he
  rw [norm_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (h.trans inside.le) 2

/-- The full GPU state and the clipped host center have different radii.
Only the first radius propagates through the next GPU squaring. -/
theorem direct_step {s g s' g' h : ℂ} {E Z clip σ : ℝ}
    (he : ‖g-s‖ ≤ E) (hz : ‖s‖ ≤ Z) (hc : ‖h-g‖ ≤ clip)
    (hn : ‖(g'-g^2)-(s'-s^2)‖ ≤ σ) :
    ‖h-s‖ ≤ E + clip ∧ ‖g'-s'‖ ≤ (2*Z+E)*E + σ := by
  constructor
  · rw [show h-s = (g-s)+(h-g) by ring]
    exact add_ball he hc
  · rw [show g'-s' = (2*s+(g-s))*(g-s) + ((g'-g^2)-(s'-s^2)) by ring]
    exact add_ball (mul_ball (add_ball (twice hz) he) he) hn

theorem direct_prefix {s g h : ℕ → ℂ} {E Z clip : ℕ → ℝ} {σ : ℝ} {p : ℕ}
    (seed : ‖g 0 - s 0‖ ≤ E 0)
    (disk : ∀ j < p, ‖s j‖ ≤ Z j) (copy : ∀ j ≤ p, ‖h j - g j‖ ≤ clip j)
    (noise : ∀ j < p, ‖(g (j+1) - (g j)^2) - (s (j+1) - (s j)^2)‖ ≤ σ)
    (up : ∀ j < p, (2*Z j + E j)*E j + σ ≤ E (j+1)) :
    ∀ j ≤ p, ‖h j - s j‖ ≤ E j + clip j := by
  have gpu : ∀ j ≤ p, ‖g j - s j‖ ≤ E j := by
    intro j
    induction j with
    | zero => exact fun _ => seed
    | succ j ih =>
      intro hj
      exact (direct_step (ih (by omega)) (disk j hj) (copy j (by omega)) (noise j hj)).2.trans
        (up j hj)
  intro j hj
  rw [show h j - s j = (g j - s j) + (h j - g j) by ring]
  exact add_ball (gpu j hj) (copy j hj)

/-- The polynomial variable is t = u². The error floor F is independent
of t and the first coefficient starts at one, even for an exact return. -/
def Fits (D a b t : ℂ) (B F : ℝ) : Prop := ‖D - (a+b*t)*t‖ ≤ B*‖t‖+F

theorem initial {u η : ℂ} {σ : ℝ} (hn : ‖η‖ ≤ σ) : Fits (u^2+η) 1 0 (u^2) 0 σ := by
  simpa [Fits] using hn

theorem shape {D a b t : ℂ} {A Q U B F : ℝ}
    (fit : Fits D a b t B F) (ha : ‖a‖ ≤ A) (hb : ‖b‖ ≤ Q) (ht : ‖t‖ ≤ U) :
    ‖D-a*t‖ ≤ (B+Q*U)*‖t‖+F ∧ ‖D‖ ≤ (A+Q*U+B)*‖t‖+F := by
  have bt := mul_ball hb ht
  constructor
  · rw [show D-a*t = (D-(a+b*t)*t) + b*t*t by ring]
    exact (add_ball fit (mul_ball bt (le_refl ‖t‖))).trans (by linarith)
  · rw [show D = (D-(a+b*t)*t) + (a+b*t)*t by ring]
    exact (add_ball fit (mul_ball (add_ball ha bt) (le_refl ‖t‖))).trans (by linarith)

theorem interior_disk {S H D a b t : ℂ} {A Q U B F ε : ℝ}
    (fit : Fits D a b t B F) (ha : ‖a‖ ≤ A) (hb : ‖b‖ ≤ Q) (ht : ‖t‖ ≤ U)
    (hB : 0 ≤ B) (hs : ‖S-H‖ ≤ ε) :
    ‖(S+D)-H‖ ≤ ε + ((A+Q*U+B)*U+F) := by
  rw [show (S+D)-H = (S-H)+D by ring]
  have ha' := (norm_nonneg a).trans ha
  have hq := (norm_nonneg b).trans hb
  have hu := (norm_nonneg t).trans ht
  exact add_ball hs ((shape fit ha hb ht).2.trans (by gcongr))

/-- Product of two affine radii, collecting the constant floor only once. -/
theorem remainder_product {l r t : ℂ} {L R U F : ℝ}
    (hl : ‖l‖ ≤ L*‖t‖+F) (hr : ‖r‖ ≤ R*‖t‖+F)
    (hL : 0 ≤ L) (hR : 0 ≤ R) (ht : ‖t‖ ≤ U) :
    ‖l*r‖ ≤ (L*R*U+(L+R)*F)*‖t‖ + F^2 := by
  refine (mul_ball hl hr).trans ?_
  have h := mul_le_mul_of_nonneg_left ht (show 0 ≤ L*R*‖t‖ by positivity)
  linarith only [h]

/-- A single recurrence covers both orders. For the quadratic branch
the omitted nonlinear term is D². For the quartic it is D²-a²t². -/
theorem fit_step {S H D D' a b a' b' t retained : ℂ} {A Q U B F Z ε σ α β N : ℝ}
    (fit : Fits D a b t B F) (ha : ‖a‖ ≤ A) (hb : ‖b‖ ≤ Q) (ht : ‖t‖ ≤ U)
    (hs : ‖S-H‖ ≤ ε) (hz : ‖S‖ ≤ Z) (hn : ‖D'-(2*S+D)*D‖ ≤ σ)
    (ca : ‖2*H*a-a'‖ ≤ α) (cb : ‖2*H*b+retained-b'‖ ≤ β)
    (rest : ‖D^2-retained*t^2‖ ≤ N*‖t‖+F^2) :
    Fits D' a' b' t (2*Z*B + 2*ε*(A+Q*U) + (α+β*U) + N) (2*Z*F+F^2+σ) := by
  unfold Fits
  rw [show D'-(a'+b'*t)*t =
      (2*S)*(D-(a+b*t)*t) + 2*(S-H)*(a+b*t)*t +
      ((2*H*a-a')+(2*H*b+retained-b')*t)*t +
      (D^2-retained*t^2) + (D'-(2*S+D)*D) by ring]
  have p := mul_ball (twice hz) fit
  have q := mul_ball (mul_ball (twice hs) (add_ball ha (mul_ball hb ht))) (le_refl ‖t‖)
  have e := mul_ball (add_ball ca (mul_ball cb ht)) (le_refl ‖t‖)
  exact (add_ball (add_ball (add_ball (add_ball p q) e) rest) hn).trans (by linarith)

theorem quadratic_rest {D a t : ℂ} {A U B F : ℝ}
    (fit : Fits D a 0 t B F) (ha : ‖a‖ ≤ A) (ht : ‖t‖ ≤ U) (hB : 0 ≤ B) :
    ‖D^2-(0:ℂ)*t^2‖ ≤ (A+B)*((A+B)*U+2*F)*‖t‖+F^2 := by
  have hk := add_nonneg ((norm_nonneg a).trans ha) hB
  have hd : ‖D‖ ≤ (A+B)*‖t‖+F := by
    simpa using (shape fit ha (show ‖(0:ℂ)‖ ≤ 0 by simp) ht).2
  rw [zero_mul, sub_zero, sq D]
  exact (remainder_product hd hd hk hk ht).trans (by linarith)

theorem quartic_rest {D a b t : ℂ} {A Q U B F : ℝ}
    (fit : Fits D a b t B F) (ha : ‖a‖ ≤ A) (hb : ‖b‖ ≤ Q) (ht : ‖t‖ ≤ U)
    (hB : 0 ≤ B) :
    let L := B + Q*U
    let R := (A + Q*U + B) + A
    ‖D^2-a^2*t^2‖ ≤ (L*R*U+(L+R)*F)*‖t‖ + F^2 := by
  dsimp only
  obtain ⟨l,d⟩ := shape fit ha hb ht
  have r : ‖D+a*t‖ ≤ ((A+Q*U+B)+A)*‖t‖+F :=
    (add_ball d (mul_ball ha (le_refl ‖t‖))).trans (by linarith)
  have ha' := (norm_nonneg a).trans ha
  have hq := (norm_nonneg b).trans hb
  have hu := (norm_nonneg t).trans ht
  rw [show D^2-a^2*t^2 = (D-a*t)*(D+a*t) by ring]
  exact remainder_product l r (by positivity) (by positivity) ht

/-- Convert a pair of independent local errors to the displacement noise.
S is the first block, X the later block. -/
theorem displacement_noise (X S X' S' c : ℂ) :
    X'-S'-(2*S+(X-S))*(X-S) = (X'-(X^2+c))-(S'-(S^2+c)) := by ring

/-- Each link carries a verified nonlinear remainder. The two ways to
construct that input are quadratic_rest and quartic_rest. B and F may
be rounded upwards independently after every operation. -/
structure Row where
  D : ℂ
  a : ℂ
  b : ℂ
  B : ℝ
  F : ℝ

inductive Trained (t : ℂ) : Row → Prop where
  | start (η : ℂ) (σ : ℝ) (hn : ‖η‖ ≤ σ) :
      Trained t ⟨t+η, 1, 0, 0, σ⟩
  | advance {r r' : Row} (prev : Trained t r)
      (S H retained : ℂ) (A Q U Z ε σ α β N : ℝ)
      (ha : ‖r.a‖ ≤ A) (hb : ‖r.b‖ ≤ Q) (ht : ‖t‖ ≤ U)
      (hs : ‖S-H‖ ≤ ε) (hz : ‖S‖ ≤ Z) (hn : ‖r'.D - (2*S+r.D)*r.D‖ ≤ σ)
      (ca : ‖2*H*r.a-r'.a‖ ≤ α) (cb : ‖2*H*r.b+retained-r'.b‖ ≤ β)
      (rest : ‖r.D^2-retained*t^2‖ ≤ N*‖t‖+r.F^2)
      (upB : 2*Z*r.B + 2*ε*(A+Q*U) + (α+β*U) + N ≤ r'.B)
      (upF : 2*Z*r.F+r.F^2+σ ≤ r'.F) :
      Trained t r'

theorem trained_fit {t : ℂ} {r : Row} (trained : Trained t r) :
    Fits r.D r.a r.b t r.B r.F := by
  induction trained with
  | start η σ hn => simpa [Fits] using hn
  | advance _ _ _ _ _ _ _ _ _ _ _ _ _ ha hb ht hs hz hn ca cb rest upB upF ih =>
    exact (fit_step ih ha hb ht hs hz hn ca cb rest).trans
      (add_le_add (mul_le_mul_of_nonneg_right upB (norm_nonneg t)) upF)

/-- Bound the rounded Horner evaluation on the uncertain input square.
For order two set b=0, middle=a and the middle rounding bound to zero. -/
theorem horner {a b t w middle prod : ℂ} {A Q U δ ρmid ρmul : ℝ}
    (ha : ‖a‖ ≤ A) (hb : ‖b‖ ≤ Q) (ht : ‖t‖ ≤ U)
    (htw : ‖t-w‖ ≤ δ) (hm : ‖a+b*w-middle‖ ≤ ρmid) (hp : ‖middle*w-prod‖ ≤ ρmul) :
    ‖(a+b*t)*t-prod‖ ≤ (A+Q*U)*δ + (Q*δ+ρmid)*‖w‖ + ρmul := by
  rw [show (a+b*t)*t-prod =
      (a+b*t)*(t-w) + (b*(t-w)+(a+b*w-middle))*w + (middle*w-prod) by ring]
  exact add_ball (add_ball (mul_ball (add_ball ha (mul_ball hb ht)) htw)
    (mul_ball (add_ball (mul_ball hb htw) hm) le_rfl)) hp

theorem uncertain_square {u r w : ℂ} {E ρ : ℝ}
    (hu : ‖u-r‖ ≤ E) (hw : ‖r^2-w‖ ≤ ρ) :
    ‖u^2-w‖ ≤ ρ + (2*‖r‖+E)*E := by
  rw [show u^2-w = (r^2-w) + (u^2-r^2) by ring]
  exact add_ball hw (square_disk hu)

/-- The input magnitude, not just the nominal center, controls the
endpoint residual. The base of the polynomial is itself a captured sample. -/
theorem endpoint {u r S H prod out : ℂ} {row : Row} {E ε δ ρ : ℝ}
    (train : Trained (u^2) row) (hu : ‖u-r‖ ≤ E) (hB : 0 ≤ row.B)
    (hs : ‖S-H‖ ≤ ε) (he : ‖(row.a+row.b*u^2)*u^2-prod‖ ≤ δ)
    (ho : ‖H+prod-out‖ ≤ ρ) :
    ‖S+row.D-out‖ ≤ ε + (row.B*(‖r‖+E)^2 + row.F) + (δ+ρ) := by
  have h : ‖u‖ ≤ ‖r‖+E := by
    simpa using add_ball (le_refl ‖r‖) hu
  have ht : ‖u^2‖ ≤ (‖r‖+E)^2 := by
    rw [norm_pow]
    exact pow_le_pow_left₀ (norm_nonneg _) h 2
  have hr := (trained_fit train).trans
    (add_le_add (mul_le_mul_of_nonneg_left ht hB) (le_refl row.F))
  rw [show S+row.D-out =
      (S-H)+(row.D-(row.a+row.b*u^2)*u^2) +
      (((row.a+row.b*u^2)*u^2-prod)+(H+prod-out)) by ring]
  exact add_ball (add_ball hs hr) (add_ball he ho)

/-- Coefficients used only to rebuild the last return on a tail failure.
The variable is t = u², so the four terms have degrees 2, 4, 6 and 8 in u. -/
structure Octic where
  a : ℂ
  b : ℂ
  c : ℂ
  d : ℂ

def Octic.eval (p : Octic) (t : ℂ) : ℂ :=
  p.a*t + p.b*t^2 + p.c*t^3 + p.d*t^4

def Octic.advance (p : Octic) (H : ℂ) : Octic :=
  ⟨2*H*p.a, 2*H*p.b+p.a*p.a, 2*H*p.c+p.a*p.b+p.b*p.a,
    2*H*p.d+p.a*p.c+p.b*p.b+p.c*p.a⟩

def Octic.size (p : Octic) (U : ℝ) : ℝ :=
  ‖p.a‖*U + ‖p.b‖*U^2 + ‖p.c‖*U^3 + ‖p.d‖*U^4

def Octic.omitted (p : Octic) (U : ℝ) : ℝ :=
  let A := ‖p.a‖*U
  let B := ‖p.b‖*U^2
  let C := ‖p.c‖*U^3
  let D := ‖p.d‖*U^4
  D*(2*(A+B+C)+D) + C*(2*B+C)

theorem octic_terms (p : Octic) {t : ℂ} {U : ℝ} (ht : ‖t‖ ≤ U) :
    ‖p.a*t‖ ≤ ‖p.a‖*U ∧ ‖p.b*t^2‖ ≤ ‖p.b‖*U^2 ∧
    ‖p.c*t^3‖ ≤ ‖p.c‖*U^3 ∧ ‖p.d*t^4‖ ≤ ‖p.d‖*U^4 := by
  have hp (n : ℕ) : ‖t^n‖ ≤ U^n := by
    rw [norm_pow]
    exact pow_le_pow_left₀ (norm_nonneg _) ht n
  exact ⟨mul_ball le_rfl ht, mul_ball le_rfl (hp 2),
    mul_ball le_rfl (hp 3), mul_ball le_rfl (hp 4)⟩

theorem octic_size (p : Octic) {t : ℂ} {U : ℝ} (ht : ‖t‖ ≤ U) :
    ‖p.eval t‖ ≤ p.size U := by
  obtain ⟨a,b,c,d⟩ := octic_terms p ht
  exact add_ball (add_ball (add_ball a b) c) d

/-- Group all ordered products of total degree above four in t.
The identity avoids subtracting nearly equal upward bounds. -/
theorem octic_omitted (p : Octic) (H : ℂ) {t : ℂ} {U : ℝ} (ht : ‖t‖ ≤ U) :
    ‖(2*H+p.eval t)*p.eval t - (p.advance H).eval t‖ ≤ p.omitted U := by
  obtain ⟨a,b,c,d⟩ := octic_terms p ht
  rw [show (2*H+p.eval t)*p.eval t - (p.advance H).eval t =
      p.d*t^4*(2*(p.a*t+p.b*t^2+p.c*t^3)+p.d*t^4) +
      p.c*t^3*(2*(p.b*t^2)+p.c*t^3) by simp only [Octic.eval, Octic.advance]; ring]
  exact add_ball (mul_ball d (add_ball (twice (add_ball (add_ball a b) c)) d))
    (mul_ball c (add_ball (twice b) c))

/-- Each coefficient allowance includes the doubled center, the products
in its convolution and the additions. They are charged in powers of U. -/
theorem octic_round {p q : Octic} {t : ℂ} {U α β γ δ : ℝ}
    (ht : ‖t‖ ≤ U) (ha : ‖p.a-q.a‖ ≤ α) (hb : ‖p.b-q.b‖ ≤ β)
    (hc : ‖p.c-q.c‖ ≤ γ) (hd : ‖p.d-q.d‖ ≤ δ) :
    ‖p.eval t-q.eval t‖ ≤ α*U + β*U^2 + γ*U^3 + δ*U^4 := by
  let e : Octic := ⟨p.a-q.a, p.b-q.b, p.c-q.c, p.d-q.d⟩
  rw [show p.eval t-q.eval t = e.eval t by simp only [e, Octic.eval]; ring]
  refine (octic_size e ht).trans ?_
  have hu := (norm_nonneg _).trans ht
  dsimp only [Octic.size, e]
  gcongr

/-- Unlike the first pass, reconstruction needs only a uniform enclosure
at the endpoint. The local ST noise is charged even for a zero input. -/
theorem octic_step {p q : Octic} {t S H D D' : ℂ} {U R Z ε σ ρ : ℝ}
    (ht : ‖t‖ ≤ U) (fit : ‖D-p.eval t‖ ≤ R) (hs : ‖S-H‖ ≤ ε) (hz : ‖S‖ ≤ Z)
    (hn : ‖D'-(2*S+D)*D‖ ≤ σ) (hr : ‖(p.advance H).eval t-q.eval t‖ ≤ ρ) :
    ‖D'-q.eval t‖ ≤
      ((2*(Z+p.size U)+R)*R + 2*(ε*p.size U)) + (p.omitted U + (ρ+σ)) := by
  have h := octic_size p ht
  rw [show D'-q.eval t =
    ((2*(S+p.eval t)+(D-p.eval t))*(D-p.eval t) + 2*((S-H)*p.eval t)) +
    (((2*H+p.eval t)*p.eval t-(p.advance H).eval t) +
     (((p.advance H).eval t-q.eval t)+(D'-(2*S+D)*D))) by ring]
  exact add_ball
    (add_ball (mul_ball (add_ball (twice (add_ball hz h)) fit) fit) (twice (mul_ball hs h)))
    (add_ball (octic_omitted p H ht) (add_ball hr hn))

/-- A fresh fit from the retained GPU block. No premise refers to the
failed tail center or to equality of unprojected states. -/
inductive Refit (t : ℂ) (U : ℝ) : ℂ → Octic → ℝ → Prop where
  | start (η : ℂ) (σ : ℝ) (hn : ‖η‖ ≤ σ) :
      Refit t U (t+η) ⟨1,0,0,0⟩ σ
  | advance {p q : Octic} {D D' : ℂ} {R R' : ℝ} (prev : Refit t U D p R)
      (S H : ℂ) (Z ε σ ρ : ℝ) (hs : ‖S-H‖ ≤ ε) (hz : ‖S‖ ≤ Z)
      (hn : ‖D'-(2*S+D)*D‖ ≤ σ) (hr : ‖(p.advance H).eval t-q.eval t‖ ≤ ρ)
      (up : ((2*(Z+p.size U)+R)*R + 2*(ε*p.size U)) + (p.omitted U + (ρ+σ)) ≤ R') :
      Refit t U D' q R'

theorem octic_refit {t D : ℂ} {p : Octic} {U R : ℝ} (ht : ‖t‖ ≤ U)
    (fit : Refit t U D p R) : ‖D-p.eval t‖ ≤ R := by
  induction fit with
  | start η σ hn => simpa [Octic.eval] using hn
  | advance _ _ _ _ _ _ _ hs hz hn hr up ih =>
    exact (octic_step ht ih hs hz hn hr).trans up

/-- A Horner stage charges the input-square error against the computed
accumulator. T bounds the true square and ρ covers the product and sum. -/
theorem octic_stage {Y y t w k out : ℂ} {E T δ ρ : ℝ}
    (acc : ‖Y-y‖ ≤ E) (ht : ‖t‖ ≤ T) (hw : ‖t-w‖ ≤ δ)
    (localError : ‖y*w+k-out‖ ≤ ρ) :
    ‖Y*t+k-out‖ ≤ E*T + ‖y‖*δ + ρ := by
  rw [show Y*t+k-out = (Y-y)*t+y*(t-w)+(y*w+k-out) by ring]
  exact add_ball (add_ball (mul_ball acc ht) (mul_ball le_rfl hw)) localError

/-- Evaluate H plus all four terms. The final stage includes addition of
the captured base. Its error relative to ST enters separately below. -/
theorem octic_horner (p : Octic) {t w H y₃ y₂ y₁ out : ℂ} {T δ ρ₃ ρ₂ ρ₁ ρ₀ : ℝ}
    (ht : ‖t‖ ≤ T) (hw : ‖t-w‖ ≤ δ)
    (h₃ : ‖p.d*w+p.c-y₃‖ ≤ ρ₃) (h₂ : ‖y₃*w+p.b-y₂‖ ≤ ρ₂)
    (h₁ : ‖y₂*w+p.a-y₁‖ ≤ ρ₁) (h₀ : ‖y₁*w+H-out‖ ≤ ρ₀) :
    let e₃ := ‖p.d‖*δ + ρ₃
    let e₂ := e₃*T + ‖y₃‖*δ + ρ₂
    let e₁ := e₂*T + ‖y₂‖*δ + ρ₁
    ‖H+p.eval t-out‖ ≤ e₁*T + ‖y₁‖*δ + ρ₀ := by
  dsimp only
  have a := octic_stage (show ‖p.d-p.d‖ ≤ (0:ℝ) by simp) ht hw h₃
  rw [zero_mul, zero_add] at a
  have b := octic_stage a ht hw h₂
  have c := octic_stage b ht hw h₁
  rw [show H+p.eval t = (((p.d*t+p.c)*t+p.b)*t+p.a)*t+H by unfold Octic.eval; ring]
  exact octic_stage c ht hw h₀

theorem octic_endpoint {p : Octic} {u r S H D out : ℂ} {E M R ε δ : ℝ}
    (hu : ‖u-r‖ ≤ E) (inside : ‖r‖+E < M)
    (fit : Refit (u^2) (M^2) D p R) (hs : ‖S-H‖ ≤ ε)
    (eval : ‖H+p.eval (u^2)-out‖ ≤ δ) :
    ‖S+D-out‖ ≤ ε + (R+δ) := by
  rw [show S+D-out = (S-H)+((D-p.eval (u^2))+(H+p.eval (u^2)-out)) by ring]
  exact add_ball hs (add_ball (octic_refit (entry_disk hu inside) fit) eval)

/-- Use the bound on the actual X rather than a separate copy of its
center. A rebase resets the template index, retaining the full radius. -/
theorem tail_step {S H X D' d d' : ℂ} {Z ε E σ ρ : ℝ}
    (hz : ‖X‖ ≤ Z) (hc : ‖S-H‖ ≤ ε) (he : ‖(X-S)-d‖ ≤ E)
    (hn : ‖D'-(2*S+(X-S))*(X-S)‖ ≤ σ) (hr : ‖(2*H+d)*d-d'‖ ≤ ρ) :
    ‖D'-d'‖ ≤ (2*Z+E)*E + 2*ε*‖d‖ + (σ+ρ) := by
  rw [show D'-d' =
    (2*X-((X-S)-d))*((X-S)-d) + 2*(S-H)*d +
    ((D'-(2*S+(X-S))*(X-S)) + ((2*H+d)*d-d')) by ring]
  exact add_ball (add_ball (mul_ball (sub_ball (twice hz) he) he)
    (mul_ball (twice hc) le_rfl)) (add_ball hn hr)

theorem tail_output {X S H d out : ℂ} {E ε ρ : ℝ}
    (hd : ‖(X-S)-d‖ ≤ E) (hs : ‖S-H‖ ≤ ε) (ho : ‖H+d-out‖ ≤ ρ) :
    ‖X-out‖ ≤ E+ε+ρ ∧ ‖(X-0)-out‖ ≤ E+ε+ρ := by
  have h := add_ball (add_ball hd hs) ho
  rw [show ((X-S)-d)+(S-H)+(H+d-out) = X-out by ring] at h
  exact ⟨h, by simpa using h⟩

/-- The two gaps depend only on the projected center, the format and the
outward radius. No ST coordinate is needed to check a gap. -/
inductive Gate (f : SampleConversion.Format) (x E : ℝ) : Prop where
  | direct (zero : E = 0)
  | openBin (bin : MT9.ConversionBin) (upper : Bool) (norm : bin.normalized)
      (scale : f.narrows = false → f.extractionShift (SampleConversion.exponent x) =
        SampleConversion.exponent x - 53)
      (low : E < |x| - (if f.narrows then bin else bin.half upper).lower)
      (high : E < (if f.narrows then bin else bin.half upper).upper - |x|)

theorem gate_certified {f : SampleConversion.Format} {x y E : ℝ}
    (gate : Gate f x E) (bound : |x-y| ≤ E) : SampleConversion.Certified f x y E := by
  cases gate with
  | direct h => exact .exact h bound
  | openBin bin upper norm scale low high => exact .bracket bin upper norm bound scale low high

/-- Block zero in the second pass ends at p. Every link starts from the
previous disk and uses the same captured base. No interior is projected. -/
inductive Rebuilt (st : ℕ → ℂ) (p : ℕ) (H : ℂ) (ε : ℝ) : ℕ → ℂ → ℝ → Prop where
  | base : Rebuilt st p H ε 0 H ε
  | step {k : ℕ} {r out : ℂ} {E E' : ℝ}
      (prev : Rebuilt st p H ε k r E) (q : Octic) (M R δ : ℝ)
      (inside : ‖r‖+E < M)
      (fit : Refit ((st ((k+1)*p))^2) (M^2) (st ((k+2)*p)-st p) q R)
      (eval : ‖H+q.eval ((st ((k+1)*p))^2)-out‖ ≤ δ) (up : ε+(R+δ) ≤ E') :
      Rebuilt st p H ε (k+1) out E'

theorem rebuilt_disk {st : ℕ → ℂ} {p n : ℕ} {H r : ℂ} {ε E : ℝ}
    (base : ‖st p-H‖ ≤ ε) (blocks : Rebuilt st p H ε n r E) :
    ‖st ((n+1)*p)-r‖ ≤ E := by
  induction blocks with
  | base => simpa using base
  | step _ _ _ _ _ inside fit eval up ih =>
    simpa using (octic_endpoint ih inside fit base eval).trans up

/-- During silent reconstruction the cursor may rebase at different
positions. S is the true ST template value for the current cursor. -/
structure TailPoint where
  S : ℂ
  d : ℂ
  error : ℝ
  out : ℂ
  radius : ℝ

def TailPoint.start (r : ℂ) (E : ℝ) : TailPoint := ⟨0, r, E, r, E⟩

def TailPoint.valid (s : TailPoint) (X : ℂ) : Prop :=
  ‖X-s.out‖ ≤ s.radius ∧ ‖(X-s.S)-s.d‖ ≤ s.error

inductive TailLink (X X' : ℂ) (s : TailPoint) : TailPoint → Prop where
  | step (H S' H' d' out : ℂ) (ε ε' σ ρ η E' R' : ℝ) (rebase : Bool)
      (capture : ‖s.S-H‖ ≤ ε) (next : ‖S'-H'‖ ≤ ε')
      (noise : ‖(X'-S')-(2*s.S+(X-s.S))*(X-s.S)‖ ≤ σ)
      (rounding : ‖(2*H+s.d)*s.d-d'‖ ≤ ρ) (add : ‖H'+d'-out‖ ≤ η)
      (delta : (2*(‖s.out‖+s.radius)+s.error)*s.error + 2*ε*‖s.d‖ + (σ+ρ) ≤ E')
      (radius : E'+ε'+η ≤ R') :
      TailLink X X' s (if rebase then TailPoint.start out R' else ⟨S',d',E',out,R'⟩)

theorem rebuilt_step {X X' : ℂ} {s next : TailPoint}
    (old : s.valid X) (link : TailLink X X' s next) : next.valid X' := by
  cases link with
  | step H S' H' d' out ε ε' σ ρ η E' R' rebase capture next noise rounding add delta radius =>
    have size : ‖X‖ ≤ ‖s.out‖+s.radius := by
      simpa using add_ball (le_refl ‖s.out‖) old.1
    have e := (tail_step size capture old.2 noise rounding).trans delta
    obtain ⟨a,b⟩ := tail_output e next add
    cases rebase
    · exact ⟨a.trans radius, e⟩
    · exact ⟨a.trans radius, b.trans radius⟩

/-- Only the first unconsumed sample needs a new gate. The other m
steps reconstruct state without emitting samples or changing the driver. -/
theorem retry_probe (f : SampleConversion.Format) {st : ℕ → ℂ} {p n m : ℕ}
    {H r : ℂ} {ε E : ℝ} (base : ‖st p-H‖ ≤ ε) (blocks : Rebuilt st p H ε n r E)
    (tail : ℕ → TailPoint) (start : tail 0 = TailPoint.start r E)
    (links : ∀ k < m+1, TailLink (st ((n+1)*p+k)) (st ((n+1)*p+(k+1))) (tail k) (tail (k+1)))
    (gx : Gate f (tail (m+1)).out.re (tail (m+1)).radius)
    (gy : Gate f (tail (m+1)).out.im (tail (m+1)).radius) :
    let i := (n+1)*p + m + 1
    let s := tail (m+1)
    ‖st i-s.out‖ ≤ s.radius ∧
    (SampleConversion.project f s.out.re, SampleConversion.project f s.out.im) = samples f st i := by
  have valid : ∀ k ≤ m+1, (tail k).valid (st ((n+1)*p+k)) := by
    intro k
    induction k with
    | zero =>
      intro _
      rw [start]
      simpa [TailPoint.start, TailPoint.valid] using rebuilt_disk base blocks
    | succ k ih =>
      intro h
      exact rebuilt_step (ih (by omega)) (links k h)
  have disk := (valid (m+1) le_rfl).1
  rw [← Nat.add_assoc ((n+1)*p) m 1] at disk
  refine ⟨disk, ?_⟩
  rw [norm_sub_rev] at disk
  exact SampleConversion.accepted_sample_eq f
    (gate_certified gx (by simpa using (Complex.abs_re_le_norm _).trans disk))
    (gate_certified gy (by simpa using (Complex.abs_im_le_norm _).trans disk))

/-- The driver stores a pair of projections. Keep sign, zero, binade,
and leading significand as well as the numerical results. -/
abbrev WordPair := SampleConversion.ProjectionKey × SampleConversion.ProjectionKey

def keys (f : SampleConversion.Format) (s : ℕ → ℂ) (n : ℕ) : WordPair :=
  (SampleConversion.key f (s n).re, SampleConversion.key f (s n).im)

/-- All four formats share the same stopping driver. This theorem also
preserves the ordered input list of any deterministic storage builder.
It covers a stop inside a partial block or at any certified tail sample. -/
theorem same_stream {α : Type} (f : SampleConversion.Format) (mode : PeriodicityMode)
    (limit : ℕ) (fast st : ℕ → ℂ) (realRadius imagRadius : ℕ → ℝ) (abort : ℕ → Bool)
    (near : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → Bool)
    (deriv : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → ℂ)
    (bail : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → Bool)
    (store : List WordPair → α)
    (ok : ∀ n ∈ (run .singleThreaded mode
      (MT9.shadowChecksFromSamples (samples f fast) abort near deriv bail) limit).samples
        .singleThreaded,
      |(fast n).re - (st n).re| ≤ realRadius n ∧
      |(fast n).im - (st n).im| ≤ imagRadius n ∧
      Gate f (fast n).re (realRadius n) ∧ Gate f (fast n).im (imagRadius n)) :
    let execute := fun s => run .singleThreaded mode
      (MT9.shadowChecksFromSamples (samples f s) abort near deriv bail) limit
    let encode := fun s => store (((execute s).samples .singleThreaded).map (keys f s))
    execute fast = execute st ∧ encode fast = encode st := by
  dsimp only
  have cert : ∀ n ∈ (run .singleThreaded mode
      (MT9.shadowChecksFromSamples (samples f fast) abort near deriv bail) limit).samples
        .singleThreaded,
      SampleConversion.Certified f (fast n).re (st n).re (realRadius n) ∧
      SampleConversion.Certified f (fast n).im (st n).im (imagRadius n) := by
    intro n hn
    obtain ⟨rx,ry,x,y⟩ := ok n hn
    exact ⟨gate_certified x rx, gate_certified y ry⟩
  have eq := same_exit f mode limit fast st realRadius imagRadius abort near deriv bail cert
  refine ⟨eq, ?_⟩
  rw [← eq]
  apply congrArg store
  apply List.map_congr_left
  intro n hn
  exact Prod.ext (SampleConversion.accepted_key_eq (cert n hn).1)
    (SampleConversion.accepted_key_eq (cert n hn).2)

/-- The ordinary GPU launch may choose either product, including a
capacity-driven change after the quote. Native storage uses the CPU
producer. Each producer returns its own storage and stopping facts. -/
inductive Producer where
  | direct | transform | cpu

/-- A successful probe appends to private storage. Rejection and
cancellation both terminate the attempt, even if a speculative GPU batch
contains more samples. Failure of an ordinary launch also publishes nothing. -/
inductive Event (Word : Type) where
  | append (word : Word)
  | reject
  | cancel

def finish {Word Storage Stop : Type} (push : Storage → Word → Storage)
    (ordinary : Producer → Option (Storage × Stop)) (selected : Producer)
    (stop : Stop) : List (Event Word) → Storage → Option (Storage × Stop)
  | [], s => some (s, stop)
  | .append w :: rest, s => finish push ordinary selected stop rest (push s w)
  | .reject :: _, _ => ordinary selected
  | .cancel :: _, _ => none

theorem private_prefix {Word Storage Stop : Type} (push : Storage → Word → Storage)
    (ordinary : Producer → Option (Storage × Stop)) (selected : Producer)
    (stop : Stop) (prior : List Word) (suffix : List (Event Word)) (s : Storage) :
    finish push ordinary selected stop (prior.map Event.append ++ suffix) s =
      finish push ordinary selected stop suffix (prior.foldl push s) := by
  induction prior generalizing s with
  | nil => rfl
  | cons w rest ih => exact ih (push s w)

/-- A terminal rejection cannot splice part of a certified prior onto
a different arithmetic trajectory. The chosen producer supplies both
the storage and the period. Cancellation never launches a replacement. -/
theorem whole_restart {Word Storage Stop : Type} (push : Storage → Word → Storage)
    (ordinary : Producer → Option (Storage × Stop)) (selected : Producer)
    (stop : Stop) (prior : List Word) (suffix : List (Event Word)) (s : Storage) :
    finish push ordinary selected stop (prior.map Event.append ++ .reject :: suffix) s =
        ordinary selected ∧
    finish push ordinary selected stop (prior.map Event.append ++ .cancel :: suffix) s =
        none := by
  rw [private_prefix, private_prefix]
  exact ⟨rfl, rfl⟩

/-- An uninterrupted build publishes exactly the fold of the accepted
word stream and its computed stopping decision. -/
theorem whole_commit {Word Storage Stop : Type} (push : Storage → Word → Storage)
    (ordinary : Producer → Option (Storage × Stop)) (selected : Producer)
    (stop : Stop) (words : List Word) (s : Storage) :
    finish push ordinary selected stop (words.map Event.append) s =
      some (words.foldl push s, stop) := by
  simpa [finish] using private_prefix push ordinary selected stop words [] s


/-- Compose the actual stopping schedule with the private builder. A
successful certified trajectory publishes exactly the ST fold and stop,
including a partial final block. Cancellation discards the private fold.
An inconclusive sample instead takes the separate whole_restart branch. -/
theorem certified_commit {Storage : Type} (f : SampleConversion.Format) (mode : PeriodicityMode)
    (limit : ℕ) (fast st : ℕ → ℂ) (realRadius imagRadius : ℕ → ℝ) (abort : ℕ → Bool)
    (near : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → Bool)
    (deriv : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → ℂ)
    (bail : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → Bool)
    (push : Storage → WordPair → Storage) (initial : Storage)
    (ordinary : Producer → Option (Storage × LoopExit)) (selected : Producer)
    (ok : ∀ n ∈ (run .singleThreaded mode
      (MT9.shadowChecksFromSamples (samples f fast) abort near deriv bail) limit).samples
        .singleThreaded,
      |(fast n).re - (st n).re| ≤ realRadius n ∧
      |(fast n).im - (st n).im| ≤ imagRadius n ∧
      Gate f (fast n).re (realRadius n) ∧ Gate f (fast n).im (imagRadius n)) :
    let execute := fun s => run .singleThreaded mode
      (MT9.shadowChecksFromSamples (samples f s) abort near deriv bail) limit
    let words := fun s => ((execute s).samples .singleThreaded).map (keys f s)
    let terminal : List (Event WordPair) := if (execute fast).reason = .cancelled then [Event.cancel] else []
    finish push ordinary selected (execute fast) ((words fast).map Event.append ++ terminal) initial =
      if (execute st).reason = .cancelled then none
      else some ((words st).foldl push initial, execute st) := by
  obtain ⟨stopEq, storageEq⟩ := same_stream f mode limit fast st realRadius imagRadius
    abort near deriv bail (fun words => words.foldl push initial) ok
  dsimp only at stopEq storageEq ⊢
  rw [private_prefix, storageEq]
  simp only [stopEq]
  split <;> rfl

end
end FractalSharkProofs.ReferenceOrbit.HybridReturnMap
