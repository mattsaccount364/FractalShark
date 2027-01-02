module

public import FractalSharkProofs.ReferenceOrbit.HybridReturnMap
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnWarp
import Mathlib.Data.Nat.Size
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! The hybrid scheduler is deliberately untrusted. A precision, product, degree or return
suggested by the growth model may be arbitrarily bad. These lemmas concern the enclosures
and gates checked after a choice, independently of the guess or the order of choices.
Each estimate is in absolute real units, including after a checkpoint transfer. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalReturnMap
noncomputable section

open CertifiedReturnMap HybridReturnMap

/-! ### What the precision proposal buys

Normalize local noise by the full-grid allowance u. The linear response
G starts at one and grows as 1 + a G, with a bounding the magnitude of
twice the current reference. The extra 2 * bit_width(j) guard bits are
useful even without a prediction about any future magnitudes. The resulting
total price of narrowing can be bounded relative to *the same* gain G.
This is a budget for the linear part, not a replacement for the disk test. -/

namespace Predictor

/-- PrecisionHints::NextBits on the normal finite gain path. The leading
exponent b satisfies 2^b ≤ G. Nat.size is the unsigned bit width including
size 0 = 0. There is a 53-bit projection and one guard bit, followed by
rounding up to an MPIR limb. The full precision p already uses whole limbs. -/
def proposedBits (p j b : ℕ) : ℕ :=
  min p (((max 54 (p + 2 * j.size - b) + 63) / 64) * 64)

/-- Reducing to q bits multiplies the full allowance by 2^(p-q), with no
additional charge at q ≥ p. A rounded-up proposal can spend at most a
1/(j+1)² fraction of the current amplified unit on this step. -/
theorem guarded_step {p j b q : ℕ} {G : ℝ} (gain : (2:ℝ)^b ≤ G)
    (wide : proposedBits p j b ≤ q) :
    (2:ℝ)^(p-q) ≤ 1 + G / ((j:ℝ)+1)^2 := by
  by_cases full : p ≤ q
  · rw [Nat.sub_eq_zero_of_le full, pow_zero]
    exact le_add_of_nonneg_right (div_nonneg (le_trans (by positivity) gain) (by positivity))
  have headroom : p - q + 2 * j.size ≤ b := by
    unfold proposedBits at wide
    omega
  have size : (j:ℝ) + 1 ≤ (2:ℝ)^j.size := by
    exact_mod_cast Nat.succ_le_of_lt (Nat.lt_size_self j)
  apply le_trans _ (le_add_of_nonneg_left (by norm_num : (0:ℝ) ≤ 1))
  apply (le_div_iff₀ (by positivity : 0 < ((j:ℝ)+1)^2)).2
  calc
    _ ≤ (2:ℝ)^(p-q) * ((2:ℝ)^j.size)^2 :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) size 2) (by positivity)
    _ = 2^(p - q + 2 * j.size) := by rw [pow_add, mul_comm 2 j.size, pow_mul]
    _ ≤ (2:ℝ)^b := pow_le_pow_right₀ (by norm_num) headroom
    _ ≤ G := gain

/-- A projection forecast may keep some extra bits at a grid change.
The speculative forecast never overrides an increase. With no usable
forecast the scheduler can simply keep the original request. -/
def previewBits (requested active extra : ℕ) : ℕ :=
  if active ≤ requested then requested
  else min active (((requested + extra + 63) / 64) * 64)

theorem preview_range (requested active extra : ℕ) :
    requested ≤ previewBits requested active extra ∧
    previewBits requested active extra ≤ max requested active := by
  unfold previewBits
  split <;> omega

/-- Even a wrong prefix forecast leaves the current proposal's local
noise guarantee intact. Future steps still require their own checks. -/
theorem preview_step {p j b active extra : ℕ} {G : ℝ} (gain : (2:ℝ)^b ≤ G) :
    (2:ℝ)^(p - previewBits (proposedBits p j b) active extra) ≤ 1 + G / ((j:ℝ)+1)^2 :=
  guarded_step gain (preview_range _ _ _).1

/-- Motivation for the forecast in ProjectionPrefix::GuardReduction.
For a proposed sequence of nonnegative factors aᵢ = 2|Zᵢ|, retaining
k bits covers a gain drop by a factor of at most 2^k if the product of
the factors is at least 2^(-k). The hypothesis concerns the forecast.
There is no assumption that subsequent states repeat those factors. -/
theorem preview_gain (a G : ℕ → ℝ) (n k : ℕ) (init : 0 ≤ G 0)
    (nonneg : ∀ i, 0 ≤ a i) (step : ∀ i, G (i+1) = 1 + a i * G i)
    (kept : 1 ≤ (2:ℝ)^k * ∏ j ∈ Finset.range n, a j) :
    G 0 ≤ (2:ℝ)^k * G n := by
  have growth (i : ℕ) : (∏ j ∈ Finset.range i, a j) * G 0 ≤ G i := by
    induction i with
    | zero => simp
    | succ i ih =>
      rw [Finset.prod_range_succ, mul_comm _ (a i), mul_assoc, step i]
      exact (mul_le_mul_of_nonneg_left ih (nonneg i)).trans
        (le_add_of_nonneg_left (by norm_num))
  have h := mul_le_mul_of_nonneg_right kept init
  rw [one_mul, mul_assoc] at h
  exact h.trans (mul_le_mul_of_nonneg_left (growth n) (by positivity))

/-- A prefetched batch may temporarily be narrower than a fresh proposal.
Keep that excess explicit rather than assuming the proposal was followed. -/
def excess (p j b q : ℕ) : ℝ :=
  (2:ℝ)^(p-q) - (2:ℝ)^(p - max (proposedBits p j b) q)

theorem excess_nonneg (p j b q : ℕ) : 0 ≤ excess p j b q :=
  sub_nonneg.mpr (pow_le_pow_right₀ (by norm_num) (by omega))

theorem excess_zero {p j b q : ℕ} (wide : proposedBits p j b ≤ q) :
    excess p j b q = 0 := by simp [excess, max_eq_right wide]

private def weight (j : ℕ) : ℝ := 2 - 1 / ((j:ℝ)+1)

private theorem amortize (j : ℕ) :
    weight j + 1 / (((j+1:ℕ):ℝ)+1)^2 ≤ weight (j+1) := by
  unfold weight
  push_cast
  field_simp
  nlinarith

/-- A finite-horizon guarantee for a sequence of actual widths, even
when a contraction invalidates an earlier proposal. The linear error is
bounded by less than twice the one-unit growth model. Nonlinear terms
(E²), transfers, outward rounding and excess from a stale batch must be
paid in a separate propagated reserve R. Thus a small predicted width
alone can never establish an output guarantee. -/
theorem guarded_run {n p : ℕ} {u : ℝ} {a G E R other : ℕ → ℝ} {b q : ℕ → ℕ}
    (unit : 0 ≤ u) (seed : E 0 ≤ G 0 * u + R 0)
    (gain : ∀ i < n, (2:ℝ)^(b (i+1)) ≤ G (i+1))
    (grow : ∀ i < n, 0 ≤ a i ∧ 1 + a i * G i ≤ G (i+1))
    (step : ∀ i < n, E (i+1) ≤ a i * E i + u * 2^(p-q (i+1)) + other i)
    (reserve : ∀ i < n, a i * R i + other i +
      u * excess p (i+1) (b (i+1)) (q (i+1)) ≤ R (i+1)) :
    E n ≤ (2 - 1 / ((n:ℝ)+1)) * G n * u + R n := by
  suffices h : ∀ i ≤ n, E i ≤ weight i * G i * u + R i from h n le_rfl
  intro i
  induction i with
  | zero =>
    intro _
    norm_num [weight]
    exact seed
  | succ i ih =>
    intro hi
    obtain ⟨ha,hg⟩ := grow i hi
    have pos : 0 ≤ G (i+1) := le_trans (by positivity) (gain i hi)
    have one : 1 ≤ weight i := by
      unfold weight
      field_simp
      linarith [(Nat.cast_nonneg (α := ℝ) i)]
    have price : a i * (weight i * G i) + (1 + G (i+1) / (((i+1:ℕ):ℝ)+1)^2) ≤
        weight (i+1) * G (i+1) := by
      calc
        _ ≤ weight i * (1 + a i * G i) + 1 / (((i+1:ℕ):ℝ)+1)^2 * G (i+1) := by
          rw [div_eq_mul_inv, one_div]
          linarith only [one]
        _ ≤ weight i * G (i+1) + 1 / (((i+1:ℕ):ℝ)+1)^2 * G (i+1) :=
          add_le_add_left (mul_le_mul_of_nonneg_left hg (by linarith only [one])) _
        _ ≤ _ := by rw [← add_mul]; exact mul_le_mul_of_nonneg_right (amortize i) pos
    have localCost := guarded_step (gain i hi)
      (le_max_left (proposedBits p (i+1) (b (i+1))) (q (i+1)))
    have bound := mul_le_mul_of_nonneg_left (ih (by omega)) ha
    have covered := reserve i hi
    unfold excess at covered
    linarith only [step i hi, bound, covered, mul_le_mul_of_nonneg_left localCost unit,
      mul_le_mul_of_nonneg_right price unit]

end Predictor

/-- The coarser grid covers both ST and the current stage. Unlike the fixed-width lemma,
the proposed stage may use far fewer bits than the reference. -/
theorem mixed_noise {p : MPIR.Precision} {q : ℕ} {c x y : State p} {g next cg : ℂ}
    (runStep : SingleThreaded.Step c x y) (hc : norm1 c.value ≤ 8) (hx : ‖x.value‖ ≤ 4)
    (coarse : p.errorUnit ≤ unitAt q)
    (load : ‖cg-c.value‖ ≤ 16*unitAt q)
    (product : ‖next-(g^2+cg)‖ ≤ 1040*unitAt q) :
    ‖(next-g^2)-(y.value-x.value^2)‖ ≤ 2^12*unitAt q := by
  rw [show (next-g^2)-(y.value-x.value^2) =
    (next-(g^2+cg)) + (cg-c.value) - (y.value-(x.value^2+c.value)) by ring]
  refine (sub_ball (add_ball product load) (step_noise runStep hx)).trans ?_
  linarith only [mul_le_mul_of_nonneg_left hc p.errorUnit_pos.le, coarse, unitAt_pos q]

/-- A reduced CPU recurrence, with each full and reduced step taken in its own MPIR model.
The local bound includes the original parameter copied into the target arithmetic. -/
theorem cpu_stage {p q : MPIR.Precision} {c x y : State p} {cg g next : State q}
    (full : SingleThreaded.Step c x y) (reduced : SingleThreaded.Step cg g next)
    (hc : norm1 c.value ≤ 8) (hc' : norm1 cg.value ≤ 8)
    (hx : ‖x.value‖ ≤ 4) (hg : ‖g.value‖ ≤ 4) (coarse : p.errorUnit ≤ q.errorUnit)
    (load : ‖cg.value-c.value‖ ≤ 16*q.errorUnit) :
    ‖(next.value-g.value^2)-(y.value-x.value^2)‖ ≤ 2^12*q.errorUnit := by
  rw [← unitAt_host q] at coarse load ⊢
  apply mixed_noise full hc hx coarse load
  rw [unitAt_host]
  refine (step_noise reduced hg).trans ?_
  linarith only [mul_le_mul_of_nonneg_left hc' q.errorUnit_pos.le]

/-- Direct and transform products share the fused GPU grid contract. The charged width
in bits controls both parameter loads and includes odd active word counts. -/
theorem gpu_stage {p : MPIR.Precision} {q : ℕ} {c x y : State p}
    {g : ℂ} {bucket active output : GPU.OutputGrid}
    (full : SingleThreaded.Step c x y) (hc : ‖c.value‖ ≤ 4)
    (hx : ‖x.value‖ ≤ 4) (hg : ‖g‖ ≤ 4) (coarse : p.errorUnit ≤ unitAt q)
    (hb : Wide q bucket c.value) (ha : Wide q active (bucket.store c.value))
    (ho : Wide q output (GPU.fusedOrbit (active.store (bucket.store c.value)) g)) :
    ‖(output.store (GPU.fusedOrbit (active.store (bucket.store c.value)) g)-g^2) -
      (y.value-x.value^2)‖ ≤ 2^12*unitAt q := by
  obtain ⟨cg,load⟩ := parameter_load hc hb ha
  have hc1 : norm1 c.value ≤ 8 := by
    unfold norm1
    linarith only [(Complex.abs_re_le_norm _).trans hc, (Complex.abs_im_le_norm _).trans hc]
  apply mixed_noise full hc1 hx coarse load
  have h := (wide_store ho).2
  rw [GPU.fusedOrbit_eq] at h ⊢
  refine h.trans ?_
  have size := add_ball (mul_ball hg hg) cg
  rw [← sq] at size
  linarith only [mul_le_mul_of_nonneg_left size (mul_nonneg (by norm_num : (0:ℝ) ≤ 2)
    (unitAt_pos q).le), unitAt_pos q]

/-- Copying into a new grid is not an exact checkpoint reset. Each transfer of a
radius-four center is charged even when the new stage has more significant bits. -/
theorem checkpoint {q : ℕ} {s z : ℂ} {E : ℝ} {bucket active : GPU.OutputGrid}
    (prior : ‖z-s‖ ≤ E) (hz : ‖z‖ ≤ 4)
    (hb : Wide q bucket z) (ha : Wide q active (bucket.store z)) :
    ‖active.store (bucket.store z)-s‖ ≤ E + 2^12*unitAt q := by
  rw [show active.store (bucket.store z)-s = (z-s)+(active.store (bucket.store z)-z) by ring]
  refine (add_ball prior (parameter_load hz hb ha).2).trans ?_
  linarith only [unitAt_pos q]

/-- The trajectory can be an arbitrary mix of stages and transfers. The same result
applies to a silent replay starting from a nonzero-radius checkpoint. Only the true
state error propagates. The two capture errors are charged to individual coordinates. -/
theorem staged_prefix {s g updated h : ℕ → ℂ} {E Z transfer clipX clipY σ : ℕ → ℝ} {n : ℕ}
    (seed : ‖g 0-s 0‖ ≤ E 0)
    (disk : ∀ j < n, ‖s j‖ ≤ Z j)
    (cx : ∀ j ≤ n, |(h j).re-(g j).re| ≤ clipX j)
    (cy : ∀ j ≤ n, |(h j).im-(g j).im| ≤ clipY j)
    (noise : ∀ j < n, ‖(updated j-(g j)^2)-(s (j+1)-(s j)^2)‖ ≤ σ j)
    (copy : ∀ j < n, ‖g (j+1)-updated j‖ ≤ transfer j)
    (up : ∀ j < n, (2*Z j+E j)*E j+σ j+transfer j ≤ E (j+1)) :
    ∀ j ≤ n, ‖g j-s j‖ ≤ E j ∧ |(h j).re-(s j).re| ≤ E j+clipX j ∧
      |(h j).im-(s j).im| ≤ E j+clipY j ∧ ‖h j-s j‖ ≤ E j+(clipX j+clipY j) := by
  have stages : ∀ j ≤ n, ‖g j-s j‖ ≤ E j := by
    intro j
    induction j with
    | zero => exact fun _ => seed
    | succ j ih =>
      intro hj
      have e := (direct_step (ih (by omega)) (disk j hj)
        (le_refl ‖g j-g j‖) (noise j hj)).2
      rw [show g (j+1)-s (j+1) = (updated j-s (j+1))+(g (j+1)-updated j) by ring]
      exact (add_ball e (copy j hj)).trans (up j hj)
  intro j hj
  exact ⟨stages j hj, window_radii (stages j hj) (cx j hj) (cy j hj)⟩

/-- Sum the three fields used by the compact Direct capture reduction.
The cross stream includes both orders of xy before the doubling. Its
lane sums together still contain at most 4096+8 unsigned products.
Use the existing unsigned field lemmas shared with the derivative kernel. -/
def fields (xs : List ℕ) (shift width : ℕ) : ℕ :=
  (xs.map fun x => x / 2^shift % 2^width).sum

private theorem field_bounds (xs : List ℕ)
    (total : xs.sum ≤ 4104*(2^32-1)^2) :
    fields xs 0 24 ≤ xs.length*(2^24-1) ∧ fields xs 24 24 ≤ xs.length*(2^24-1) ∧
    fields xs 0 24 + 2^24*(fields xs 24 24 + 2^24*fields xs 48 32) = xs.sum := by
  induction xs with
  | nil => simp [fields]
  | cons x xs ih =>
    rw [List.sum_cons] at total
    obtain ⟨a,b,c⟩ := ih (by omega)
    obtain ⟨u,v,_,w⟩ := GPU.Research.ColumnWarp.Newton.split_lane x (by omega)
    simp only [fields, List.map_cons, List.sum_cons, List.length_cons, pow_zero, Nat.div_one] at *
    omega

/-- The 24/24/32-bit split for either hybrid capture policy recovers
the entire unsigned column. The low, middle and high reductions and
their incoming carries fit the uint32 registers. The device must supply
the exact unsigned partial products and synchronize all 32 lanes. -/
theorem capture_column (xs : List ℕ) (lanes : xs.length = 32)
    (total : xs.sum ≤ 4104*(2^32-1)^2) :
    let a := fields xs 0 24
    let mid := fields xs 24 24 + a/2^24
    let top := fields xs 48 32 + mid/2^24
    let lowWord := a%2^24 + 2^24*(mid%256)
    let midWord := (mid/256)%65536 + 65536*(top%65536)
    a < 2^29 ∧ mid < 2^29 ∧ top < 2^29 ∧
      lowWord + 2^32*(midWord + 2^32*(top/65536)) = xs.sum := by
  obtain ⟨a,b,h⟩ := field_bounds xs total
  rw [lanes] at a b
  obtain ⟨lo,mid,top⟩ := GPU.Research.ColumnWarp.Newton.fits _ _ _ a b (h.le.trans total)
  exact ⟨lo,mid,top,(GPU.Research.ColumnWarp.Newton.limbs _ _ _).trans h⟩

/-- MPIR can discard low limbs from each input before multiplying. Charge both clips
as well as the product rounding. The result covers unequal coefficient widths. -/
theorem clipped_product {a b x y z : ℂ} {α β ρ : ℝ}
    (ha : ‖a-x‖ ≤ α) (hb : ‖b-y‖ ≤ β) (clip : ‖x‖ ≤ ‖a‖) (round : ‖x*y-z‖ ≤ ρ) :
    ‖a*b-z‖ ≤ α*‖b‖ + ‖a‖*β + ρ := by
  rw [show a*b-z = (a-x)*b+x*(b-y)+(x*y-z) by ring]
  exact add_ball (add_ball (mul_ball ha le_rfl) (mul_ball clip hb)) round

/-- A scalar product of two rounded sums. First account for the change
from the exact factors a,b to the sums x,y. MPIR then clips x,y to u,v
before the final multiplication. Only the first change has a cross term:
dropping low limbs can never increase the magnitude of the clipped factor. -/
theorem scalar_factors {a b x y u v z dx dy cx cy ρ : ℝ}
    (left : |a-x| ≤ dx) (right : |b-y| ≤ dy)
    (first : |x-u| ≤ cx) (second : |y-v| ≤ cy)
    (clip : |u| ≤ |x|) (round : |u*v-z| ≤ ρ) :
    |a*b-z| ≤ ρ + (dx+cx)*|y| + (dy+cy)*|x| + dx*dy := by
  have prod {s t S T : ℝ} (hs : |s| ≤ S) (ht : |t| ≤ T) : |s*t| ≤ S*T := by
    rw [abs_mul]
    exact mul_le_mul hs ht (abs_nonneg _) ((abs_nonneg _).trans hs)
  have plus {s t S T : ℝ} (hs : |s| ≤ S) (ht : |t| ≤ T) : |s+t| ≤ S+T :=
    (abs_add_le ..).trans (add_le_add hs ht)
  rw [show a*b-z = u*v-z + (x-u)*y + u*(y-v) +
      (a-x)*y + x*(b-y) + (a-x)*(b-y) by ring]
  exact (plus (plus (plus (plus (plus round (prod first le_rfl))
    (prod clip second)) (prod left le_rfl)) (prod le_rfl right))
    (prod left right)).trans (by apply le_of_eq; ring)

/-- The three-product coefficient update in Arithmetic.Multiply. Reusing
the first real product saves a multiplication, but its error affects
both components. The output bound also includes the final subtraction
and addition. Each scalar hypothesis can use scalar_factors. -/
theorem gauss_product {a b z : ℂ} {p q r ep eq er ex ey : ℝ}
    (shared : |a.re*(b.re+b.im)-p| ≤ ep)
    (second : |b.im*(a.re+a.im)-q| ≤ eq)
    (third : |b.re*(a.im-a.re)-r| ≤ er)
    (realPart : |p-q-z.re| ≤ ex) (imagPart : |p+r-z.im| ≤ ey) :
    ‖a*b-z‖ ≤ 2*ep + (eq+er + (ex+ey)) := by
  have hx : |(a*b-z).re| ≤ ep+eq+ex := by
    simp only [Complex.sub_re, Complex.mul_re]
    apply abs_le.mpr
    constructor <;> linarith only [abs_le.mp shared, abs_le.mp second, abs_le.mp realPart]
  have hy : |(a*b-z).im| ≤ ep+er+ey := by
    simp only [Complex.sub_im, Complex.mul_im]
    apply abs_le.mpr
    constructor <;> linarith only [abs_le.mp shared, abs_le.mp third, abs_le.mp imagPart]
  exact (Complex.norm_le_abs_re_add_abs_im _).trans
    ((add_le_add hx hy).trans (by apply le_of_eq; ring))

/-- For a square the two products are (x+y)(x-y) and xy. Count the
cross-product error twice, plus any loss when doubling it. -/
theorem gauss_square {a z : ℂ} {p e cross doubled : ℝ}
    (realPart : |(a.re+a.im)*(a.re-a.im)-z.re| ≤ e)
    (imagPart : |a.re*a.im-p| ≤ cross) (finalAdd : |p+p-z.im| ≤ doubled) :
    ‖a*a-z‖ ≤ e + (2*cross + doubled) := by
  refine (Complex.norm_le_abs_re_add_abs_im _).trans (add_le_add ?_ ?_)
  · simp only [Complex.sub_re, Complex.mul_re]
    rwa [← show (a.re+a.im)*(a.re-a.im) = a.re*a.re-a.im*a.im by ring]
  · simp only [Complex.sub_im, Complex.mul_im]
    apply abs_le.mpr
    constructor <;> linarith only [abs_le.mp imagPart, abs_le.mp finalAdd]

/-- Coefficient i multiplies the power t^(i+1), with t = u². Factoring out one
power of t lets the proof scale errors correctly near a return to zero. -/
def scaled (p : ℕ → ℂ) (t : ℂ) (i : ℕ) : ℂ := p i * t^i

def eval (n : ℕ) (p : ℕ → ℂ) (t : ℂ) : ℂ :=
  (∑ i ∈ Finset.range n, scaled p t i) * t

def weight (p : ℕ → ℂ) (U : ℝ) (i : ℕ) : ℝ := ‖p i‖*U^i

def dropped (n : ℕ) (p : ℕ → ℂ) (U : ℝ) : ℝ :=
  ∑ i ∈ Finset.range n, ∑ j ∈ (Finset.range n).filter (fun j => n ≤ i+j+1),
    weight p U i * weight p U j

def convolution (n : ℕ) (p : ℕ → ℂ) (t : ℂ) (keep : Bool) : ℂ :=
  ∑ i ∈ Finset.range n, ∑ j ∈ (Finset.range n).filter
    (fun j => decide (i+j+1 < n) = keep), scaled p t i * scaled p t j

theorem scaled_bound {t : ℂ} {U : ℝ} (p : ℕ → ℂ) (ht : ‖t‖ ≤ U) (i : ℕ) :
    ‖scaled p t i‖ ≤ weight p U i := by
  unfold scaled weight
  exact mul_ball le_rfl (by rw [norm_pow]; exact pow_le_pow_left₀ (norm_nonneg _) ht i)

theorem size_bound {t : ℂ} {U : ℝ} (n : ℕ) (p : ℕ → ℂ) (ht : ‖t‖ ≤ U) :
    ‖eval n p t‖ ≤ (∑ i ∈ Finset.range n, weight p U i) * ‖t‖ := by
  exact mul_ball ((norm_sum_le ..).trans
    (Finset.sum_le_sum fun i _ => scaled_bound p ht i)) le_rfl

/-- The retained convolution contains all ordered pairs of total degree at most n.
The other ordered pairs are exactly those charged by the inner loop in Advance. -/
theorem split_product (n : ℕ) (p : ℕ → ℂ) (t : ℂ) :
    eval n p t ^ 2 = (convolution n p t true + convolution n p t false)*t*t := by
  unfold eval convolution
  rw [← Finset.sum_add_distrib]
  simp only [decide_eq_true_eq, decide_eq_false_iff_not]
  simp_rw [Finset.sum_filter_add_sum_filter_not]
  simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
  ring

theorem omitted_bound {t : ℂ} {U : ℝ} (n : ℕ) (p : ℕ → ℂ) (ht : ‖t‖ ≤ U) :
    ‖convolution n p t false‖ ≤ dropped n p U := by
  unfold convolution dropped
  simp only [decide_eq_false_iff_not, not_lt]
  refine (norm_sum_le ..).trans (Finset.sum_le_sum fun i _ => ?_)
  refine (norm_sum_le ..).trans (Finset.sum_le_sum fun j _ => ?_)
  exact mul_ball (scaled_bound p ht i) (scaled_bound p ht j)

/-- Errors of different coefficient widths are summed with their own weights.
The retained polynomial before the component roundings must match the ordered
convolution. Replacing symmetric cross products by doubling is exact over ℂ. -/
theorem advance_error {t H : ℂ} {U : ℝ} {n : ℕ} {p ideal next : ℕ → ℂ} {e : ℕ → ℝ}
    (ht : ‖t‖ ≤ U)
    (exactStep : eval n ideal t = 2*H*eval n p t + convolution n p t true*t*t)
    (round : ∀ i < n, ‖ideal i-next i‖ ≤ e i) :
    ‖(2*H+eval n p t)*eval n p t - eval n next t‖ ≤
      ((∑ i ∈ Finset.range n, e i*U^i) + dropped n p U*U)*‖t‖ := by
  have tail : ‖eval n ideal t - eval n next t‖ ≤
      (∑ i ∈ Finset.range n, e i*U^i)*‖t‖ := by
    unfold eval scaled
    rw [← sub_mul, ← Finset.sum_sub_distrib]
    apply mul_ball _ le_rfl
    refine (norm_sum_le ..).trans (Finset.sum_le_sum fun i hi => ?_)
    rw [← sub_mul]
    exact mul_ball (round i (Finset.mem_range.mp hi))
      (by rw [norm_pow]; exact pow_le_pow_left₀ (norm_nonneg _) ht i)
  rw [show (2*H+eval n p t)*eval n p t-eval n next t =
    (eval n ideal t-eval n next t)+convolution n p t false*t*t by
      rw [exactStep, add_mul, ← sq, split_product]; ring]
  rw [add_mul (∑ i ∈ Finset.range n, e i * U ^ i)]
  exact add_ball tail (mul_ball (mul_ball (omitted_bound n p ht) ht) le_rfl)

/-- The two error accumulators in ReturnPolynomial. B scales with the incoming
square. F also covers independent finite ST rounding for zero displacement. -/
theorem fit_step {S H D D' P P' t : ℂ} {Z U A B F ε σ ρ : ℝ}
    (hz : ‖S‖ ≤ Z) (ht : ‖t‖ ≤ U) (ha : 0 ≤ A) (hb : 0 ≤ B)
    (hs : ‖S-H‖ ≤ ε) (hp : ‖P‖ ≤ A*‖t‖) (fit : ‖D-P‖ ≤ B*‖t‖+F)
    (hn : ‖D'-(2*S+D)*D‖ ≤ σ) (residual : ‖(2*H+P)*P-P'‖ ≤ ρ*‖t‖) :
    ‖D'-P'‖ ≤ ((2*(Z+F)+(2*A+B)*U)*B + 2*(ε+F)*A + ρ)*‖t‖ +
      ((2*Z+F)*F+σ) := by
  rw [show D'-P' = (2*S+2*P+(D-P))*(D-P)+2*(S-H)*P+
    ((2*H+P)*P-P')+(D'-(2*S+D)*D) by ring]
  have product := mul_ball (add_ball (add_ball (twice hz) (twice hp)) fit) fit
  refine (add_ball (add_ball (add_ball product (mul_ball (twice hs) hp)) residual) hn).trans ?_
  have growth : (2*A+B)*‖t‖*B*‖t‖ ≤ (2*A+B)*U*B*‖t‖ := by gcongr
  linarith only [growth]

theorem variation {D P t : ℂ} {A B F U : ℝ} (ht : ‖t‖ ≤ U)
    (ha : 0 ≤ A) (hb : 0 ≤ B) (hp : ‖P‖ ≤ A*‖t‖) (fit : ‖D-P‖ ≤ B*‖t‖+F) :
    ‖D‖ ≤ (A+B)*U+F := by
  have h : ‖D‖ ≤ A*‖t‖+(B*‖t‖+F) := by simpa using add_ball hp fit
  linarith only [h, mul_le_mul_of_nonneg_left ht (add_nonneg ha hb)]

/-- Horner stages can use different coefficients and operation budgets. The last
constant is the captured endpoint. Its true state error is added only once. -/
theorem horner {t w : ℂ} {T δ : ℝ} (ht : ‖t‖ ≤ T) (hw : ‖t-w‖ ≤ δ)
    (exactValue computed constant : ℕ → ℂ) (E localError : ℕ → ℝ) (n : ℕ)
    (head : ‖exactValue 0-computed 0‖ ≤ E 0)
    (step : ∀ i < n, exactValue (i+1) = exactValue i * t + constant i)
    (rounded : ∀ i < n, ‖computed i*w+constant i-computed (i+1)‖ ≤ localError i)
    (up : ∀ i < n, E i*T+‖computed i‖*δ+localError i ≤ E (i+1)) :
    ∀ i ≤ n, ‖exactValue i-computed i‖ ≤ E i := by
  intro i
  induction i with
  | zero => exact fun _ => head
  | succ i ih =>
    intro hi
    rw [step i hi]
    exact (octic_stage (ih (by omega)) ht hw (rounded i hi)).trans (up i hi)

/-- Mixed-degree evaluation ends at the captured base plus the polynomial.
Training error, evaluation error and the base disk all survive the handoff. -/
theorem endpoint {S H D P out t : ℂ} {ε B F E : ℝ}
    (base : ‖H-S‖ ≤ ε) (fit : ‖D-P‖ ≤ B*‖t‖+F) (evaluated : ‖H+P-out‖ ≤ E) :
    ‖out-(S+D)‖ ≤ ε+(E+(B*‖t‖+F)) := by
  rw [show out-(S+D) = (H-S)-((H+P-out)+(D-P)) by ring]
  exact sub_ball base (add_ball evaluated fit)

/-- Induction over an entire training scan. The residual premise is discharged by
advance_error for each row, with the chosen per-coefficient precision. The trajectory
and the domain have no required relationship to the heuristic growth predictor. -/
theorem trained {t : ℂ} {U : ℝ} {n : ℕ} (ht : ‖t‖ ≤ U)
    (s h d p : ℕ → ℂ) (z a b floor ε σ ρ : ℕ → ℝ)
    (initial : ‖d 0-p 0‖ ≤ b 0 * ‖t‖ + floor 0)
    (size : ∀ i < n, ‖s i‖ ≤ z i)
    (slope : ∀ i < n, 0 ≤ a i ∧ ‖p i‖ ≤ a i*‖t‖)
    (positive : ∀ i < n, 0 ≤ b i)
    (base : ∀ i < n, ‖s i-h i‖ ≤ ε i)
    (noise : ∀ i < n, ‖d (i+1)-(2*s i+d i)*d i‖ ≤ σ i)
    (residual : ∀ i < n, ‖(2*h i+p i)*p i-p (i+1)‖ ≤ ρ i*‖t‖)
    (scaledUp : ∀ i < n, (2*(z i+floor i)+(2*a i+b i)*U)*b i +
      2*(ε i+floor i)*a i+ρ i ≤ b (i+1))
    (floorUp : ∀ i < n, (2*z i+floor i)*floor i+σ i ≤ floor (i+1)) :
    ∀ i ≤ n, ‖d i-p i‖ ≤ b i*‖t‖+floor i := by
  intro i
  induction i with
  | zero => exact fun _ => initial
  | succ i ih =>
    intro hi
    exact (fit_step (size i hi) ht (slope i hi).1 (positive i hi) (base i hi)
      (slope i hi).2 (ih (by omega)) (noise i hi) (residual i hi)).trans
      (add_le_add (mul_le_mul_of_nonneg_right (scaledUp i hi) (norm_nonneg _)) (floorUp i hi))

/-- Cover a sequence of endpoint evaluations, including a silent refit. The fit
must cover any true input in the checked domain. The entering uncertainty is
already charged in the Horner estimate for the uncertain square. -/
theorem endpoint_chain {st r polynomial : ℕ → ℂ} {h reference : ℂ} {ε M : ℝ} {n : ℕ}
    {radius b floor evaluation : ℕ → ℝ}
    (base : ‖h-reference‖ ≤ ε) (seed : ‖r 0-st 0‖ ≤ radius 0)
    (inside : ∀ i < n, ‖r i‖+radius i < M)
    (fitted : ∀ i < n, ‖(st i)^2‖ ≤ M^2 →
      ‖(st (i+1)-reference)-polynomial i‖ ≤ b i*‖(st i)^2‖+floor i)
    (evaluated : ∀ i < n, ‖h+polynomial i-r (i+1)‖ ≤ evaluation i)
    (up : ∀ i < n, ε+(evaluation i+(b i*‖(st i)^2‖+floor i)) ≤ radius (i+1)) :
    ∀ i ≤ n, ‖r i-st i‖ ≤ radius i := by
  intro i
  induction i with
  | zero => exact fun _ => seed
  | succ i ih =>
    intro hi
    have prev := ih (by omega)
    rw [norm_sub_rev] at prev
    have ht := entry_disk prev (inside i hi)
    simpa using (endpoint base (fitted i hi ht) (evaluated i hi)).trans (up i hi)

/-- A partial prefix has two different anchors. H encloses the constant
term at the end of the *source* prefix q, while the seed is the true
state at the current position start. Neither a divisor relation nor an
equality of the two states is required. Retrying from the same seed
preserves the bound for any replacement fitting/evaluation budgets. -/
theorem shortened_chain {st r polynomial : ℕ → ℂ} {h : ℂ} {ε M : ℝ}
    {n start q : ℕ} {radius b floor evaluation : ℕ → ℝ}
    (base : ‖h-st q‖ ≤ ε) (seed : ‖r 0-st start‖ ≤ radius 0)
    (inside : ∀ i < n, ‖r i‖+radius i < M)
    (fitted : ∀ i < n, ‖(st (start+i*q))^2‖ ≤ M^2 →
      ‖(st (start+(i+1)*q)-st q)-polynomial i‖ ≤ b i*‖(st (start+i*q))^2‖+floor i)
    (evaluated : ∀ i < n, ‖h+polynomial i-r (i+1)‖ ≤ evaluation i)
    (up : ∀ i < n, ε+(evaluation i+(b i*‖(st (start+i*q))^2‖+floor i)) ≤ radius (i+1)) :
    ∀ i ≤ n, ‖r i-st (start+i*q)‖ ≤ radius i := by
  exact endpoint_chain (st := fun i => st (start+i*q)) (polynomial := polynomial)
    (b := b) (floor := floor) (evaluation := evaluation) base
    (by simpa using seed) inside fitted evaluated up

/-- Absolute tape addresses, with zero omitted from the tape. The last
interior precedes the new endpoint. Failing the first check at j leaves
the ordinary row at precisely the index where publication must resume. -/
theorem prefix_addresses {start q j : ℕ} (past : q ≤ start)
    (inside : 0 < j ∧ j < q) :
    j - 1 < start ∧ j - 1 < start + j - 1 ∧ start + j < start + q ∧
    start + (j - 1) + 1 = start + j := by omega

/-! ### Deferred history in a run of unshifted blocks

Live includes the frozen fit, the incoming endpoint disk and any stopping
state. The proposal state cannot influence an accepted link. A declined
link ends the run before the next decision. Endpoint rows may be tagged
to request a new candidate before observing the last return. -/
namespace Deferred

variable {Live Row Forecast Word Driver : Type}

/-- Keep one full endpoint per accepted link. Fuel permits stopping after
any number of links, including zero. -/
def endpoints (link : Live → Option (Live × Row)) : ℕ → Live → Live × List Row
  | 0, s => (s, [])
  | n + 1, s =>
    match link s with
    | none => (s, [])
    | some (next, e) =>
      let rest := endpoints link n next
      (rest.1, e :: rest.2)

/-- Eager history records each copied row (including its enlarged radius)
and then the distinct endpoint. Forecast may include the history itself. -/
def eager (link : Live → Option (Live × Row)) (body : List Row)
    (observe : Forecast → Row → Forecast) : ℕ → Live → Forecast → Live × Forecast
  | 0, s, hints => (s, hints)
  | n + 1, s, hints =>
    match link s with
    | none => (s, hints)
    | some (next, e) => eager link body observe n next (observe (body.foldl observe hints) e)

/-- Expanding the saved endpoints before a decision recovers *the same*
live state, history and forecast. No associativity, exact real arithmetic
or invertibility is required of the rounded observation update. -/
theorem expand_eq_eager (link : Live → Option (Live × Row)) (body : List Row)
    (observe : Forecast → Row → Forecast) (n : ℕ) (s : Live) (hints : Forecast) :
    let run := endpoints link n s
    (run.1, (run.2.flatMap fun e => body ++ [e]).foldl observe hints) =
      eager link body observe n s hints := by
  induction n generalizing s hints with
  | zero => rfl
  | succ n ih =>
    cases h : link s with
    | none => simp [endpoints, eager, h]
    | some pair =>
      obtain ⟨next, e⟩ := pair
      simpa [endpoints, eager, h, List.foldl_append] using
        ih next (observe (body.foldl observe hints) e)

/-- If publication stops, the endpoint log omits every interior observation,
including the unfinished last block. This counts history rows only, not
publication, arithmetic for the fit or the cost of later expansion. -/
theorem omitted_rows (body saved finalPrefix : List Row) :
    ((saved.flatMap fun e => body ++ [e]) ++ finalPrefix).length =
      saved.length + (saved.length * body.length + finalPrefix.length) := by
  induction saved with
  | nil => simp
  | cons e es ih =>
    rw [List.flatMap_cons, List.append_assoc, List.length_append, ih, List.length_cons,
      List.length_append, Nat.add_mul]
    simp only [List.length_cons, List.length_nil, Nat.one_mul]
    omega

/-- The raw vector has the extra origin. Appends during a batch cannot
change a previously validated source word, including its HDR exponent. -/
theorem raw_offset (origin : Word) (prior suffix : List Word) {i : ℕ}
    (past : i < prior.length) :
    (origin :: (prior ++ suffix))[i + 1]? = prior[i]? := by
  simpa using (List.getElem?_append_left (l₂ := suffix) past)

/-- The offer starts at a one-based position k within a block starting
after Z_start. A partially consumed offer cannot reach the endpoint or
publish beyond the iteration cap. -/
theorem interior_offer {start p k limit extra : ℕ} (past : p ≤ start)
    (inside : 0 < k ∧ k < p) (available : start + k ≤ limit)
    (used : extra ≤ min (p - k - 1) (limit - (start + k))) :
    k - 1 + extra < start ∧ start + k + extra < start + p ∧
    start + k + extra ≤ limit := by omega

/-- The driver holds the delivered prefix, derivative and stop status.
Once it stops, subsequent words do nothing. Grouping accepted repeats
preserves the entire state even when a block ends early. -/
def publish (stop : Driver → Bool) (step : Driver → Word → Driver)
    (s : Driver) (words : List Word) : Driver :=
  words.foldl (fun d w => if stop d then d else step d w) s

theorem publish_batches (stop : Driver → Bool) (step : Driver → Word → Driver)
    (batches : List (List Word)) (s : Driver) :
    batches.foldl (publish stop step) s = publish stop step s batches.flatten := by
  induction batches generalizing s with
  | nil => rfl
  | cons head tail ih =>
    rw [List.foldl_cons, ih]
    simp [publish, List.foldl_append]

end Deferred

/-- One attempted shorter fit per occupied binary length scale. Charging
even unsuccessful fits in full, the total of their scanned lengths is
less than twice the next power of two. Earlier levels need no rescans
at all if a projected word matches the current capture window. -/
theorem shorter_training_work (length : ℕ → ℕ) (levels : ℕ)
    (cap : ∀ k < levels, length k < 2^(k+1)) :
    ∑ k ∈ Finset.range levels, length k < 2^(levels+1) := by
  induction levels with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, pow_succ _ (n+1)]
    have prev := ih (fun k h => cap k (by omega))
    have last := cap n (by omega)
    omega

/-- A mapped history row can refer to another copy. The offset is always earlier.
The original center and projected words survive, while the new displacement must
be added to the incoming radius. No equality between the states is assumed. -/
inductive History (st : ℕ → ℂ) : ℕ → ℂ → ℝ → Prop where
  | record {i : ℕ} {h : ℂ} {E : ℝ} (bound : ‖h-st i‖ ≤ E) : History st i h E
  | repeatRow {i j : ℕ} {h : ℂ} {E δ R : ℝ} (earlier : i < j)
      (source : History st i h E) (shift : ‖st j-st i‖ ≤ δ)
      (up : E+δ ≤ R) : History st j h R

theorem nested_disk {st : ℕ → ℂ} {j : ℕ} {h : ℂ} {R : ℝ}
    (row : History st j h R) : ‖h-st j‖ ≤ R := by
  induction row with
  | record bound => exact bound
  | @repeatRow i j h E δ R _ _ shift up ih =>
    rw [show h-st j = (h-st i)-(st j-st i) by ring]
    exact (sub_ball ih shift).trans up

/-- The same enlarged disk feeds the exact mode. In particular nested reuse
protects both the stopping probe and the renderer word. -/
theorem nested_keys {f : SampleConversion.Format} {st : ℕ → ℂ} {j : ℕ} {h : ℂ} {R : ℝ}
    (row : History st j h R) (gx : Gate f h.re R) (gy : Gate f h.im R) :
    (SampleConversion.key f h.re, SampleConversion.key f h.im) = keys f st j := by
  have b := nested_disk row
  exact Prod.ext
    (SampleConversion.accepted_key_eq (gate_certified gx
      (by simpa using (Complex.abs_re_le_norm _).trans b)))
    (SampleConversion.accepted_key_eq (gate_certified gy
      (by simpa using (Complex.abs_im_le_norm _).trans b)))

/-- Ordinary probes retain separate component clips. A trained interior, an
endpoint, or a tail step uses one common disk. A history row may itself be a
copy. Both projection policies accept the same sources of numerical evidence. -/
inductive Evidence (st : ℕ → ℂ) (n : ℕ) (h : ℂ) : ℝ → ℝ → Prop where
  | capture {g : ℂ} {E x y : ℝ} (stage : ‖g-st n‖ ≤ E)
      (cx : |h.re-g.re| ≤ x) (cy : |h.im-g.im| ≤ y) : Evidence st n h (E+x) (E+y)
  | mapped {R : ℝ} (row : History st n h R) : Evidence st n h R R

theorem Evidence.bounds {st : ℕ → ℂ} {n : ℕ} {h : ℂ} {x y : ℝ}
    (sample : Evidence st n h x y) :
    |h.re-(st n).re| ≤ x ∧ |h.im-(st n).im| ≤ y := by
  cases sample with
  | capture stage cx cy =>
    obtain ⟨a,b,_⟩ := window_radii stage cx cy
    exact ⟨a,b⟩
  | mapped row =>
    have disk := nested_disk row
    exact ⟨by simpa using (Complex.abs_re_le_norm _).trans disk,
      by simpa using (Complex.abs_im_le_norm _).trans disk⟩

/-- The strict instantiation preserves the actual exit (including the periodicity
test) and the result of any common deterministic storage encoder. The order
and number of stage changes and levels do not occur in the conclusion. -/
theorem exact_stream {α : Type} (f : SampleConversion.Format) (mode : PeriodicityMode)
    (limit : ℕ) (fast st : ℕ → ℂ) (realRadius imagRadius : ℕ → ℝ) (abort : ℕ → Bool)
    (near : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → Bool)
    (deriv : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → ℂ)
    (bail : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → Bool)
    (store : List WordPair → α)
    (ok : ∀ n ∈ (run .singleThreaded mode
      (MT9.shadowChecksFromSamples (samples f fast) abort near deriv bail) limit).samples
        .singleThreaded,
      Evidence st n (fast n) (realRadius n) (imagRadius n) ∧
      Gate f (fast n).re (realRadius n) ∧ Gate f (fast n).im (imagRadius n)) :
    let execute := fun s => run .singleThreaded mode
      (MT9.shadowChecksFromSamples (samples f s) abort near deriv bail) limit
    let encode := fun s => store (((execute s).samples .singleThreaded).map (keys f s))
    execute fast = execute st ∧ encode fast = encode st := by
  apply same_stream f mode limit fast st realRadius imagRadius abort near deriv bail store
  intro n hn
  obtain ⟨evidence,x,y⟩ := ok n hn
  exact ⟨evidence.bounds.1, evidence.bounds.2, x, y⟩

def digits (f : SampleConversion.Format) : ℤ := if f.narrows then 24 else 53

def spacing (f : SampleConversion.Format) (y : ℝ) : ℝ :=
  if f.narrows then f.narrowingUnit (SampleConversion.exponent y)
  else f.extractionUnit (SampleConversion.exponent y)

/-- A native subnormal has a spacing at least that of the corresponding
unbounded-exponent format. The tighter check is safe for all four formats. -/
theorem spacing_lower {f : SampleConversion.Format} {y : ℝ} {e : ℤ}
    (hexp : e ≤ SampleConversion.exponent y) : (2:ℝ)^(e-digits f) ≤ spacing f y := by
  cases f <;> simp only [spacing, digits, SampleConversion.Format.narrows,
    SampleConversion.Format.narrowingUnit, SampleConversion.Format.narrowingShift,
    SampleConversion.Format.extractionUnit, SampleConversion.Format.extractionShift,
    SampleConversion.Format.isHdr, Bool.false_eq_true, ite_false, ite_true] <;>
    apply zpow_le_zpow_right₀ (by norm_num) <;> omega

/-- The measured distance is to the actual word after all conversions. A radius
that can reach the next smaller binade uses the smaller spacing. The inequalities
are one-sided so a conservative crossing test may select the smaller spacing. -/
structure Envelope (f : SampleConversion.Format) (x E word : ℝ) where
  exponent : ℤ
  safeExponent : ℤ
  convert : SampleConversion.convert f x = some word
  lower : (2:ℝ)^(exponent-1) ≤ |x|
  small : safeExponent ≤ exponent
  binade : safeExponent = exponent - 1 ∨
    (safeExponent = exponent ∧ (2:ℝ)^(exponent-1) + E ≤ |x|)
  distance : |word-x| + E < (2:ℝ)^(safeExponent-digits f)

/-- The one-bit adjustment is enough. The very test against the adjusted ULP
implies that the interval cannot span a second lower binade. -/
theorem binade_floor {f : SampleConversion.Format} {x y E word : ℝ}
    (gate : Envelope f x E word) (disk : |x-y| ≤ E) :
    gate.safeExponent ≤ SampleConversion.exponent y := by
  have tri : |x| ≤ E+|y| := by
    simpa using (abs_add_le (x-y) y).trans (add_le_add disk le_rfl)
  have lo : (2:ℝ)^(gate.safeExponent-1) ≤ |y| := by
    rcases gate.binade with lower | ⟨same,margin⟩
    · have large : 2 ≤ digits f := by unfold digits; split <;> norm_num
      have power : (2:ℝ)^(gate.safeExponent-digits f) ≤ 2^(gate.exponent-2) :=
        zpow_le_zpow_right₀ (by norm_num) (by omega)
      have double : (2:ℝ)^(gate.exponent-1) = 2^(gate.exponent-2)*2 := by
        rw [show gate.exponent-1 = gate.exponent-2+1 by omega, zpow_add₀ (by norm_num)]
        norm_num
      rw [lower, show gate.exponent-1-1 = gate.exponent-2 by omega]
      linarith only [gate.distance, abs_nonneg (word-x), gate.lower, power, double, tri]
    · rw [same]
      linarith only [margin,tri]
  have pos : 0 < |y| := (zpow_pos (by norm_num) _).trans_le lo
  have log := (Int.zpow_le_iff_le_log (by decide : (1:ℕ) < 2) pos).mp lo
  unfold SampleConversion.exponent
  omega

inductive Bounded (f : SampleConversion.Format) (x E word : ℝ) : Prop where
  | zero (hx : x = 0) (he : E = 0) (hw : word = 0)
  | finite (gate : Envelope f x E word)

theorem checked_word {f : SampleConversion.Format} {x y E word : ℝ}
    (gate : Bounded f x E word) (disk : |x-y| ≤ E) :
    SampleConversion.convert f x = some word ∧ |word-y| < spacing f y := by
  cases gate with
  | zero hx he hw =>
    subst x E word
    have hy : y = 0 := by simpa using disk
    subst y
    refine ⟨SampleConversion.convert_zero _, ?_⟩
    rw [sub_self,abs_zero]
    unfold spacing
    split
    · exact SampleConversion.Format.narrowingUnit_pos _ _
    · exact SampleConversion.Format.extractionUnit_pos _ _
  | finite evidence =>
    refine ⟨evidence.convert, ?_⟩
    have h := (abs_add_le (word-x) (x-y)).trans (add_le_add le_rfl disk)
    rw [show word-x+(x-y) = word-y by ring] at h
    exact (h.trans_lt evidence.distance).trans_le (spacing_lower (binade_floor evidence disk))

/-- The first 53 significant bits of the 64-bit leading window plus
one unit enclose the window and the part below it. The common positive
scale is 2^(exponent-64). This bound, not the historical word, is used
to propagate the error to the next stage. -/
theorem leading_upper (n : ℕ) {tail scale : ℝ} (small : tail < 1) (pos : 0 < scale) :
    ((n:ℝ)+tail)*scale < ((↑(n / 2048) : ℝ)+1)*2048*scale := by
  apply mul_lt_mul_of_pos_right _ pos
  have hi : (n:ℝ) + 1 ≤ ((↑(n / 2048) : ℝ)+1)*2048 := by
    exact_mod_cast (show n+1 ≤ (n/2048+1)*2048 by omega)
  linarith

/-- A successful integer comparison in ProjectionPrefix::CheckComponent.
The two significands have been aligned to the same sign and binade.
The half-spacing is 2^(63-digits) window units. An exact power of two,
a native subnormal or an ambiguous midpoint takes the general path.
The optional binary32 conversion guard only strengthens the strict test. -/
structure PrefixWindow (f : SampleConversion.Format) (g E word : ℝ) where
  e : ℤ
  m : ℕ
  n : ℕ
  half : ℕ
  scale : ℝ
  sign : ℝ
  positive : 0 < scale
  signed : |sign| = 1
  stored : word = sign * m * scale
  clipped : |sign * n * scale - g| ≤ scale
  units : (2:ℝ)^(e-digits f) = 2 * half * scale
  interior : (2:ℝ)^(e-1) + 2^(e-digits f) ≤ |word|
  near : m < n + half ∧ n < m + half
  small : E < (2:ℝ)^(e-digits f) / 8

/-- A strict integer half-spacing check pays for the entire clipped
suffix, even when that suffix nearly reaches the next integer. -/
theorem prefix_distance {f : SampleConversion.Format} {g E word : ℝ}
    (w : PrefixWindow f g E word) :
    |word-g| ≤ (2:ℝ)^(w.e-digits f)/2 := by
  have window : |(w.m:ℝ)-w.n| + 1 ≤ w.half := by
    have first : (w.m:ℝ) + 1 ≤ w.n + (w.half:ℝ) := by
      exact_mod_cast Nat.succ_le_of_lt w.near.1
    have second : (w.n:ℝ) + 1 ≤ w.m + (w.half:ℝ) := by
      exact_mod_cast Nat.succ_le_of_lt w.near.2
    rw [← le_sub_iff_add_le, abs_le]
    constructor <;> linarith
  have head : |word-w.sign*w.n*w.scale| = |(w.m:ℝ)-w.n| * w.scale := by
    have h := congrArg (fun a : ℝ => |a - w.sign * w.n * w.scale|) w.stored
    rw [h, ← sub_mul, ← mul_sub, abs_mul, abs_mul, w.signed, one_mul, abs_of_pos w.positive]
  have sum := abs_add_le (word-w.sign*w.n*w.scale) (w.sign*w.n*w.scale-g)
  rw [sub_add_sub_cancel, head] at sum
  rw [w.units]
  linarith only [sum, w.clipped, mul_le_mul_of_nonneg_right window w.positive.le]

/-- A checked prefix may originate at any earlier index. Its agreement
with the *current* capture, rather than the quality of that earlier fit,
gives a strict 5/8-ULP bound and keeps the ST coordinate in the binade. -/
theorem prefix_word {f : SampleConversion.Format} {g E word y : ℝ}
    (w : PrefixWindow f g E word) (disk : |g-y| ≤ E) :
    |word-y| < 5/8 * spacing f y := by
  have tri := (abs_add_le (word-g) (g-y)).trans (add_le_add (prefix_distance w) disk)
  rw [sub_add_sub_cancel] at tri
  have dist : |word-y| < 5/8 * (2:ℝ)^(w.e-digits f) := by
    linarith only [tri, w.small]
  have pos : 0 < (2:ℝ)^(w.e-digits f) := by positivity
  have lower : (2:ℝ)^(w.e-1) ≤ |y| := by
    have move := abs_add_le (word-y) y
    rw [sub_add_cancel] at move
    linarith only [pos, w.interior, dist, move]
  have ypos : 0 < |y| := (zpow_pos (by norm_num) _).trans_le lower
  have log := (Int.zpow_le_iff_le_log (by decide : (1:ℕ) < 2) ypos).mp lower
  have safe : w.e ≤ SampleConversion.exponent y := by
    unfold SampleConversion.exponent
    omega
  exact dist.trans_le (mul_le_mul_of_nonneg_left (spacing_lower safe) (by norm_num))

/-- Native spacing stops shrinking below the first normal binade.
HDR has no such floor. An independent check on each component allows
a fast interior real part and an underflowing imaginary part, for example. -/
def nativeUnit (f : SampleConversion.Format) : ℝ :=
  (2:ℝ)^(if f.narrows then (-149:ℤ) else -1074)

theorem native_lower {f : SampleConversion.Format} (native : f.isHdr = false) (y : ℝ) :
    nativeUnit f ≤ spacing f y := by
  unfold nativeUnit spacing
  split <;> simp only [SampleConversion.Format.narrowingUnit,
    SampleConversion.Format.extractionUnit,SampleConversion.Format.narrowingShift,
    SampleConversion.Format.extractionShift,native,Bool.false_eq_true,ite_false] <;>
    apply zpow_le_zpow_right₀ (by norm_num) <;> omega

inductive RendererGate (f : SampleConversion.Format) (x E word : ℝ) : Prop where
  | general (gate : Bounded f x E word)
  | interior (gate : PrefixWindow f x E word)
  | native (fixed : f.isHdr = false) (lattice : word = 0 ∨ nativeUnit f ≤ |word|)
      (distance : |word-x| + E < nativeUnit f)

theorem RendererGate.bound {f : SampleConversion.Format} {x y E word : ℝ}
    (gate : RendererGate f x E word) (disk : |x-y| ≤ E) :
    |word-y| < spacing f y := by
  cases gate with
  | general h => exact (checked_word h disk).2
  | interior h => linarith only [prefix_word h disk,abs_nonneg (word-y)]
  | native fixed _ distance =>
    have close := (abs_add_le (word-x) (x-y)).trans (add_le_add le_rfl disk)
    rw [sub_add_sub_cancel] at close
    exact (close.trans_lt distance).trans_le (native_lower fixed y)

/-- A sample can come from a regular capture, a polynomial or tail,
or a checked leading window. The latter still requires a bound on the
actual running state. No assumption of a repeated state is needed. -/
inductive Issued (f : SampleConversion.Format) (st : ℕ → ℂ) (i : ℕ)
    (center word : ℂ) (rx ry : ℝ) : Prop where
  | ordinary (sample : Evidence st i center rx ry)
      (x : Bounded f center.re rx word.re) (y : Bounded f center.im ry word.im)
  | mixed (sample : Evidence st i center rx ry)
      (x : RendererGate f center.re rx word.re) (y : RendererGate f center.im ry word.im)
  | matched (stage : ‖center - st i‖ ≤ min rx ry)
      (x : PrefixWindow f center.re rx word.re) (y : PrefixWindow f center.im ry word.im)

theorem Issued.bound {f : SampleConversion.Format} {st : ℕ → ℂ} {i : ℕ}
    {center word : ℂ} {rx ry : ℝ} (row : Issued f st i center word rx ry) :
    |word.re-(st i).re| < spacing f (st i).re ∧
    |word.im-(st i).im| < spacing f (st i).im := by
  cases row with
  | ordinary sample x y =>
    exact ⟨(checked_word x sample.bounds.1).2, (checked_word y sample.bounds.2).2⟩
  | mixed sample x y => exact ⟨x.bound sample.bounds.1,y.bound sample.bounds.2⟩
  | matched stage x y =>
    have hx : |center.re-(st i).re| ≤ rx := by simpa using (Complex.abs_re_le_norm _).trans (stage.trans (min_le_left _ _))
    have hy : |center.im-(st i).im| ≤ ry := by simpa using (Complex.abs_im_le_norm _).trans (stage.trans (min_le_right _ _))
    constructor
    · linarith only [prefix_word x hx, abs_nonneg (word.re-(st i).re)]
    · linarith only [prefix_word y hy, abs_nonneg (word.im-(st i).im)]

/-- A retry reconstructs exactly the old number of tail steps without replacing
their words. Only the next sample needs the publication gate, even if the new
tail uses different rebase positions from the first one. -/
theorem bounded_retry {f : SampleConversion.Format} {st : ℕ → ℂ} {r word : ℂ}
    {E : ℝ} {m : ℕ} (base : ‖r-st 0‖ ≤ E)
    (tail : ℕ → TailPoint) (start : tail 0 = TailPoint.start r E)
    (links : ∀ i < m+1, TailLink (st i) (st (i+1)) (tail i) (tail (i+1)))
    (gx : Bounded f (tail (m+1)).out.re (tail (m+1)).radius word.re)
    (gy : Bounded f (tail (m+1)).out.im (tail (m+1)).radius word.im) :
    |word.re-(st (m+1)).re| < spacing f (st (m+1)).re ∧
    |word.im-(st (m+1)).im| < spacing f (st (m+1)).im := by
  have valid : ∀ i ≤ m+1, (tail i).valid (st i) := by
    intro i
    induction i with
    | zero =>
      intro _
      rw [start]
      rw [norm_sub_rev] at base
      simpa [TailPoint.start, TailPoint.valid] using base
    | succ i ih =>
      intro hi
      exact rebuilt_step (ih (by omega)) (links i hi)
  have disk := (valid (m+1) le_rfl).1
  rw [norm_sub_rev] at disk
  exact ⟨(checked_word gx (by simpa using (Complex.abs_re_le_norm _).trans disk)).2,
    (checked_word gy (by simpa using (Complex.abs_im_le_norm _).trans disk)).2⟩

/-- Lazy materialization may use a different grid and different state centers.
Check both newly projected words against the short projection already sent
to the stopping loop. The state bound comes entirely from the new pass.
This also holds for a future copy of that row, without assuming that the
original short window was accurate enough to fit a polynomial. -/
theorem promoted_repeat {f : SampleConversion.Format} {st : ℕ → ℂ} {i j : ℕ}
    {g wide narrow word fitted : ℂ} {E x y shift R : ℝ}
    (earlier : i < j) (stage : ‖g-st i‖ ≤ E)
    (cx : |wide.re-g.re| ≤ x) (cy : |wide.im-g.im| ≤ y)
    (sourceX : SampleConversion.convert f narrow.re = some word.re)
    (sourceY : SampleConversion.convert f narrow.im = some word.im)
    (equalX : SampleConversion.convert f wide.re = SampleConversion.convert f narrow.re)
    (equalY : SampleConversion.convert f wide.im = SampleConversion.convert f narrow.im)
    (distance : ‖st j-st i‖ ≤ shift) (up : E+(x+y)+shift ≤ R)
    (gx : Bounded f wide.re R fitted.re) (gy : Bounded f wide.im R fitted.im) :
    History st j wide R ∧ fitted = word ∧
      |word.re-(st j).re| < spacing f (st j).re ∧
      |word.im-(st j).im| < spacing f (st j).im := by
  have original : History st i wide (E+(x+y)) := .record (window_radii stage cx cy).2.2
  have copy := History.repeatRow earlier original distance up
  obtain ⟨rx,ry⟩ := (Evidence.mapped copy).bounds
  obtain ⟨wx,ex⟩ := checked_word gx rx
  obtain ⟨wy,ey⟩ := checked_word gy ry
  have same : fitted = word := Complex.ext
    (Option.some.inj (wx.symm.trans (equalX.trans sourceX)))
    (Option.some.inj (wy.symm.trans (equalY.trans sourceY)))
  exact ⟨copy, same, same ▸ And.intro ex ey⟩

/-- The worker may compute the linear coefficient ahead of higher terms.
The linear recurrence is autonomous. For any starting offset and tile
length it yields exactly the same sequence as the serial scan. The step
may include row-dependent MPIR rounding. Synchronization still has to
supply the old coefficient to the higher products before replacement. -/
theorem linear_tile {State Value : Type}
    (row : ℕ → State) (lead : State → Value) (step : ℕ → Value → Value)
    (serial : ∀ j, lead (row (j+1)) = step j (lead (row j)))
    (offset : ℕ) (tile : ℕ → Value) (start : tile 0 = lead (row offset))
    (worker : ∀ i, tile (i+1) = step (offset+i) (tile i)) (n : ℕ) :
    tile n = lead (row (offset+n)) := by
  induction n with
  | zero => simpa using start
  | succ n ih => rw [worker, ih, Nat.add_succ, serial]

/-- Hierarchical accepts rounded words and uses them for stopping as well as publication.
Every sample in the actual stopped list is checked. This is a pre-storage bound.
An RC builder may introduce a further approximation. No ST stop or pixel equality
is asserted for the hierarchical policy. -/
theorem hierarchical_commit {Storage Stop : Type} (f : SampleConversion.Format)
    (st center word : ℕ → ℂ) (rx ry : ℕ → ℝ) (indices : List ℕ)
    (push : Storage → ℂ → Storage) (initial : Storage)
    (ordinary : Producer → Option (Storage × Stop)) (selected : Producer) (stop : Stop)
    (accepted : ∀ i ∈ indices, Evidence st i (center i) (rx i) (ry i) ∧
      Bounded f (center i).re (rx i) (word i).re ∧
      Bounded f (center i).im (ry i) (word i).im) :
    finish push ordinary selected stop ((indices.map word).map Event.append) initial =
      some ((indices.map word).foldl push initial, stop) ∧
    ∀ i ∈ indices, SampleConversion.convert f (center i).re = some (word i).re ∧
      SampleConversion.convert f (center i).im = some (word i).im ∧
      |(word i).re-(st i).re| < spacing f (st i).re ∧
      |(word i).im-(st i).im| < spacing f (st i).im := by
  refine ⟨whole_commit .., ?_⟩
  intro i hi
  obtain ⟨evidence,gx,gy⟩ := accepted i hi
  obtain ⟨x,y⟩ := evidence.bounds
  obtain ⟨cx,ex⟩ := checked_word gx x
  obtain ⟨cy,ey⟩ := checked_word gy y
  exact ⟨cx,cy,ex,ey⟩

/-- The hierarchical driver feeds each rounded value to both the control logic
and the builder. In particular a partial last block stops at this driver's
actual exit, which may be earlier or later than the strict exit. -/
def roundedPair (word : ℕ → ℂ) (i : ℕ) :=
  ((some (word i).re, some (word i).re), (some (word i).im, some (word i).im))

theorem hierarchical_stopped {Storage : Type} (f : SampleConversion.Format) (mode : PeriodicityMode)
    (limit : ℕ) (st center word : ℕ → ℂ) (rx ry : ℕ → ℝ) (abort : ℕ → Bool)
    (near : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → Bool)
    (deriv : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → ℂ)
    (bail : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → Bool)
    (push : Storage → ℂ → Storage) (initial : Storage)
    (ordinary : Producer → Option (Storage × LoopExit)) (selected : Producer)
    (ok : ∀ i ∈ (run .singleThreaded mode
      (MT9.shadowChecksFromSamples (roundedPair word) abort near deriv bail) limit).samples
        .singleThreaded, Issued f st i (center i) (word i) (rx i) (ry i)) :
    let stop := run .singleThreaded mode
      (MT9.shadowChecksFromSamples (roundedPair word) abort near deriv bail) limit
    let indices := stop.samples .singleThreaded
    let words := indices.map word
    let terminal : List (Event ℂ) := if stop.reason = .cancelled then [Event.cancel] else []
    finish push ordinary selected stop (words.map Event.append ++ terminal) initial =
      (if stop.reason = .cancelled then none else some (words.foldl push initial, stop)) ∧
    ∀ i ∈ indices, |(word i).re-(st i).re| < spacing f (st i).re ∧
      |(word i).im-(st i).im| < spacing f (st i).im := by
  intro stop indices words terminal
  constructor
  · unfold terminal
    split
    · rw [private_prefix]
      rfl
    · rw [List.append_nil]
      exact whole_commit ..
  · intro i hi
    exact (ok i hi).bound

end
end FractalSharkProofs.ReferenceOrbit.HierarchicalReturnMap
