module

public import FractalSharkProofs.ReferenceOrbit.SampleConversion
public import FractalSharkProofs.ReferenceOrbit.SingleThreaded.Schedule
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ExactCorrection
import Mathlib.Tactic.FieldSimp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A same-parameter return comparison with two different guarantees.
The ST shortcut must preserve both projections at every step. Newton may
propose any parameter, since the last disk scan is independent of fitting. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.CertifiedReturnMap
noncomputable section

/-- At the critical point the entry variable is the square of the return.
The slope change of the first iterate includes the incoming slope. -/
theorem rebase (c u v : ℂ) :
    (u^2+c)-c = u^2 ∧ (2*u*v+1)-1 = 2*u*v := by
  constructor <;> ring

theorem displacement (c z d D e : ℂ) :
    ((z+d)^2+c)-(z^2+c) = d*(2*z+d) ∧
    (2*(z+d)*(D+e)+1)-(2*z*D+1) = 2*(z+d)*e+2*d*D := by
  constructor <;> ring

theorem add_ball {x y : ℂ} {a b : ℝ} (hx : ‖x‖ ≤ a) (hy : ‖y‖ ≤ b) :
    ‖x+y‖ ≤ a+b := (norm_add_le ..).trans (add_le_add hx hy)

theorem mul_ball {x y : ℂ} {a b : ℝ} (hx : ‖x‖ ≤ a) (hy : ‖y‖ ≤ b) :
    ‖x*y‖ ≤ a*b := by
  rw [norm_mul]
  exact mul_le_mul hx hy (norm_nonneg _) ((norm_nonneg _).trans hx)

theorem twice {x : ℂ} {a : ℝ} (h : ‖x‖ ≤ a) : ‖2*x‖ ≤ 2*a := by
  rw [two_mul, two_mul]
  exact add_ball h h

theorem first_disk {u v : ℂ} {U : ℝ} (hu : ‖u‖ ≤ U) (hv : ‖v‖ ≤ U) :
    ‖u^2 - v^2‖ ≤ 2*U^2 := by
  rw [two_mul, sq, sq, sq]
  exact (norm_sub_le ..).trans (add_le_add (mul_ball hu hu) (mul_ball hv hv))

/-- Terms are the actual contributions a*d, b*d², and the remaining
error. The noise is the difference of the two *local* ST residuals. -/
structure Terms where
  l : ℂ
  q : ℂ
  e : ℂ

def Terms.sum (s : Terms) := s.l + s.q + s.e
def Terms.next (s : Terms) (z noise : ℂ) : Terms :=
  ⟨2*z*s.l, 2*z*s.q + s.l*s.l,
   (2*(z+(s.l+s.q))+s.e)*s.e + (2*s.l+s.q)*s.q + noise⟩

theorem advance (s : Terms) (z c rx rz : ℂ) :
    ((z+s.sum)^2+c+rx)-(z^2+c+rz) = (s.next z (rx-rz)).sum := by
  unfold Terms.sum Terms.next
  dsimp only
  ring

def Terms.inside (s : Terms) (L B T : ℝ) := ‖s.l‖ ≤ L ∧ ‖s.q‖ ≤ B ∧ ‖s.e‖ ≤ T

theorem interior {s : Terms} {L B T : ℝ} (h : s.inside L B T) :
    ‖s.sum‖ ≤ L+B+T := add_ball (add_ball h.1 h.2.1) h.2.2

theorem enclose_step {s : Terms} {z noise : ℂ} {Z L B T ρ : ℝ}
    (h : s.inside L B T) (hz : ‖z‖ ≤ Z) (hn : ‖noise‖ ≤ ρ) :
    (s.next z noise).inside (2*Z*L) (2*Z*B+L*L)
      ((2*(Z+(L+B))+T)*T + (2*L+B)*B + ρ) := by
  obtain ⟨hl,hb,ht⟩ := h
  exact ⟨mul_ball (twice hz) hl, add_ball (mul_ball (twice hz) hb) (mul_ball hl hl),
    add_ball (add_ball
      (mul_ball (add_ball (twice (add_ball hz (add_ball hl hb))) ht) ht)
      (mul_ball (add_ball (twice hl) hb) hb)) hn⟩

/-- The remainder is relative to a single quadratic even though the ST
rounding residuals can differ at every phase. -/
theorem polynomial_part (a b d e z noise : ℂ) :
    (Terms.next ⟨a*d,b*d^2,e⟩ z noise).l = (2*z*a)*d ∧
    (Terms.next ⟨a*d,b*d^2,e⟩ z noise).q = (2*z*b+a^2)*d^2 := by
  dsimp only [Terms.next]
  constructor <;> ring

/-- For a quadratic, three residual checks suffice on the whole unit disk.
Here and below the complex nodes are exact squares of clipped dyadics. -/
def quad (c a b t : ℂ) := c + (a+b*t)*t
def weight0 (x y t : ℂ) := (t-x)*(t-y)/(x*y)
def weight1 (x y t : ℂ) := t*(t-y)/(x*(x-y))

theorem interpolation (c a b x y t : ℂ) (hx : x ≠ 0) (hy : y ≠ 0) (hne : x ≠ y) :
    quad c a b t =
      weight0 x y t * quad c a b 0 + weight1 x y t * quad c a b x +
      weight1 y x t * quad c a b y := by
  have hxy := sub_ne_zero.mpr hne
  have hyx := sub_ne_zero.mpr (Ne.symm hne)
  unfold weight0 weight1 quad
  field_simp
  ring

theorem weight_bound {x y t : ℂ} {A B C : ℝ}
    (hx : ‖x‖ ≤ 1) (hy : ‖y‖ ≤ 1) (ht : ‖t‖ ≤ 1)
    (ha : ‖x⁻¹‖ ≤ A) (hb : ‖y⁻¹‖ ≤ B) (hc : ‖(x-y)⁻¹‖ ≤ C) :
    ‖weight0 x y t‖ + ‖weight1 x y t‖ + ‖weight1 y x t‖ ≤
    4*(A*B) + 2*((A+B)*C) := by
  have u := (norm_sub_le t x).trans (add_le_add ht hx)
  have v := (norm_sub_le t y).trans (add_le_add ht hy)
  have hc' : ‖(y-x)⁻¹‖ ≤ C := by rwa [norm_inv, norm_sub_rev, ← norm_inv]
  unfold weight0 weight1
  simp only [div_eq_mul_inv, mul_inv]
  refine (add_le_add (add_le_add
    (mul_ball (mul_ball u v) (mul_ball ha hb))
    (mul_ball (mul_ball ht v) (mul_ball ha hc)))
    (mul_ball (mul_ball ht u) (mul_ball hb hc'))).trans ?_
  exact le_of_eq (by ring)

theorem interpolation_bound {c a b x y t : ℂ} {Λ R : ℝ}
    (hx : x ≠ 0) (hy : y ≠ 0) (hne : x ≠ y)
    (weights : ‖weight0 x y t‖ + ‖weight1 x y t‖ + ‖weight1 y x t‖ ≤ Λ)
    (atZero : ‖quad c a b 0‖ ≤ R) (atX : ‖quad c a b x‖ ≤ R)
    (atY : ‖quad c a b y‖ ≤ R) : ‖quad c a b t‖ ≤ Λ * R := by
  rw [interpolation c a b x y t hx hy hne]
  refine (add_ball (add_ball (mul_ball le_rfl atZero) (mul_ball le_rfl atX))
    (mul_ball le_rfl atY)).trans ?_
  rw [← add_mul, ← add_mul]
  exact mul_le_mul_of_nonneg_right weights ((norm_nonneg _).trans atZero)

/-- A normalized input disk of radius E moves by at most (2|u|+E)E
when squared. This is the term charged on each further return. -/
theorem square_disk {u v : ℂ} {E : ℝ} (h : ‖v-u‖ ≤ E) :
    ‖v^2-u^2‖ ≤ (2*‖u‖+E)*E := by
  rw [show v^2-u^2 = (2*u + (v-u))*(v-u) by ring]
  exact mul_ball (add_ball (twice le_rfl) h) h

theorem node_error {p displaced fitted clipped actual : ℂ} {K h T : ℝ}
    (hs : ‖p-displaced‖ ≤ K*(2*h))
    (ht : ‖displaced-actual‖ ≤ T) (hc : ‖actual-clipped‖ ≤ h)
    (hf : ‖clipped-fitted‖ ≤ 2*h) :
    ‖p-fitted‖ ≤ T + (3+2*K)*h := by
  rw [show p-fitted = (p-displaced)+(displaced-actual)+(actual-clipped)+(clipped-fitted)
    by ring]
  exact (add_ball (add_ball (add_ball hs ht) hc) hf).trans (le_of_eq (by ring))

/-- T is the normalized tail at the end of training. The four terms
charge the next physical return, transported error, fitting and evaluation. -/
theorem endpoint_error {actual p q fit output : ℂ} {T K E r Λ h : ℝ}
    (tail : ‖actual-p‖ ≤ T)
    (transport : ‖p-q‖ ≤ K*((2*r+E)*E))
    (nodes : ‖q-fit‖ ≤ Λ*(T+(3+2*K)*h))
    (truncate : ‖fit-output‖ ≤ h) :
    ‖actual-output‖ ≤ K*((2*r+E)*E) + ((1+Λ)*T + (1+Λ*(3+2*K))*h) := by
  rw [show actual-output = (actual-p)+(p-q)+(q-fit)+(fit-output) by ring]
  exact (add_ball (add_ball (add_ball tail transport) nodes) truncate).trans (le_of_eq (by ring))

/-- Two real Mandelbrot parameters agree in both first-sample words,
including the parameter words, yet their second publications differ.
Knowledge of the full parameter or additional information can resolve it. -/
theorem lost_digit :
    let a : ℝ := -3/2 - 1/2^56
    let b : ℝ := -3/2 - 3/2^56
    SampleConversion.project .hdr64 a = SampleConversion.project .hdr64 b ∧
    SampleConversion.convert .hdr64 (a^2 + a) = some (3/4) ∧
    SampleConversion.convert .hdr64 (b^2 + b) = some (3/4 + 1/2^53) := by
  let a : ℝ := -3/2 - 1/2^56
  let b : ℝ := -3/2 - 3/2^56
  have ha : SampleConversion.exponent a = 1 := by
    apply SampleConversion.exponent_of_bin <;> norm_num [a]
  have hb : SampleConversion.exponent b = 1 := by
    apply SampleConversion.exponent_of_bin <;> norm_num [b]
  have hc : SampleConversion.exponent (a^2+a) = 0 := by
    apply SampleConversion.exponent_of_bin <;> norm_num [a]
  have hd : SampleConversion.exponent (b^2+b) = 0 := by
    apply SampleConversion.exponent_of_bin <;> norm_num [b]
  have fa : ⌊|a| / (2:ℝ)^(-52:ℤ)⌋ = 6755399441055744 :=
    Int.floor_eq_iff.mpr (by norm_num [a])
  have fb : ⌊|b| / (2:ℝ)^(-52:ℤ)⌋ = 6755399441055744 :=
    Int.floor_eq_iff.mpr (by norm_num [b])
  have fc : ⌊|a^2+a| / (2:ℝ)^(-53:ℤ)⌋ = 6755399441055744 :=
    Int.floor_eq_iff.mpr (by norm_num [a])
  have fd : ⌊|b^2+b| / (2:ℝ)^(-53:ℤ)⌋ = 6755399441055744 :=
    Int.floor_eq_iff.mpr (by norm_num [b])
  change SampleConversion.project .hdr64 a = SampleConversion.project .hdr64 b ∧
    SampleConversion.convert .hdr64 (a^2+a) = some (3/4) ∧
    SampleConversion.convert .hdr64 (b^2+b) = some (3/4+1/2^53)
  simp only [SampleConversion.project, SampleConversion.control, SampleConversion.convert,
    ha, hb, hc, hd, SampleConversion.finish, SampleConversion.extract, SampleConversion.rounded,
    SampleConversion.nearestEven, MPIR.truncate, SampleConversion.Format.narrows,
    SampleConversion.Format.extractionUnit, SampleConversion.Format.extractionShift,
    SampleConversion.Format.isHdr, ite_true, Bool.false_eq_true, ite_false,
    show (1:ℤ)-53 = -52 by decide, show (0:ℤ)-53 = -53 by decide, fa, fb, fc, fd]
  norm_num [a,b]

theorem no_word_predictor :
    ¬ ∃ predict : (Option ℝ × Option ℝ) → Option ℝ,
      ∀ c : ℝ, predict (SampleConversion.project .hdr64 c) =
        SampleConversion.convert .hdr64 (c^2+c) := by
  rintro ⟨predict, correct⟩
  obtain ⟨same,left,right⟩ := lost_digit
  rw [← correct, same, correct, right] at left
  norm_num at left

/-- The caller's derivative reset, termination, bailout and benchmark
decisions all see the ST projections, including the original control bin. -/
def samples (f : SampleConversion.Format) (s : ℕ → ℂ) (n : ℕ) :=
  (SampleConversion.project f (s n).re, SampleConversion.project f (s n).im)

theorem same_exit (f : SampleConversion.Format) (mode : PeriodicityMode) (limit : ℕ)
    (fast direct : ℕ → ℂ) (realRadius imagRadius : ℕ → ℝ) (abort : ℕ → Bool)
    (near : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → Bool)
    (deriv : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → ℂ)
    (bail : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → Bool)
    (ok : ∀ n ∈ (run .singleThreaded mode
      (MT9.shadowChecksFromSamples (samples f fast) abort near deriv bail) limit).samples
        .singleThreaded,
      SampleConversion.Certified f (fast n).re (direct n).re (realRadius n) ∧
      SampleConversion.Certified f (fast n).im (direct n).im (imagRadius n)) :
    run .singleThreaded mode (MT9.shadowChecksFromSamples (samples f fast) abort near deriv bail)
      limit =
    run .singleThreaded mode (MT9.shadowChecksFromSamples (samples f direct) abort near deriv bail)
      limit := by
  refine run_eq_on_samples .singleThreaded mode _ _ limit (fun _ => rfl) ?_
  intro n hn d
  obtain ⟨hx,hy⟩ := ok n hn
  have he : samples f fast n = samples f direct n :=
    Prod.ext (SampleConversion.accepted_component_eq hx) (SampleConversion.accepted_component_eq hy)
  simp [checkPeriodicity, MT9.shadowChecksFromSamples, he]
  rfl

/-- When the return domain ends, replay the skipped arithmetic from a
direct checkpoint. This identity requires no information from the fit. -/
theorem replay {α : Type} (advanceDirect : α → α) (state : ℕ → α)
    (step : ∀ n, state (n+1) = advanceDirect (state n)) (checkpoint skipped : ℕ) :
    advanceDirect^[skipped] (state checkpoint) = state (checkpoint + skipped) := by
  induction skipped with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply', ih, Nat.add_succ, step]

/-- Convert the proved componentwise ST estimate to the Euclidean radius
used for each trajectory. The two trajectories can round independently. -/
theorem step_noise {p : MPIR.Precision} {c x y : State p} {R : ℝ}
    (runStep : SingleThreaded.Step c x y) (h : ‖x.value‖ ≤ R) :
    ‖y.value - (x.value^2 + c.value)‖ ≤
      p.errorUnit * (64*R^2 + 2*norm1 c.value) := by
  have sqb : norm1 x.value ^ 2 ≤ 2*‖x.value‖^2 := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply, norm1]
    nlinarith [sq_nonneg (|x.value.re| - |x.value.im|),
      sq_abs x.value.re, sq_abs x.value.im]
  refine (Complex.norm_le_abs_re_add_abs_im _).trans
    ((SingleThreaded.step_error runStep).trans (mul_le_mul_of_nonneg_left ?_ p.errorUnit_pos.le))
  linarith only [sqb, pow_le_pow_left₀ (norm_nonneg x.value) h 2]

/-- The ideal envelope counts the first squaring at index zero. It
depends on the template but is independent of the entering trajectory. -/
structure Envelope where
  l : ℝ
  q : ℝ
  e : ℝ

def Envelope.radius (s : Envelope) := s.l + s.q + s.e

def noise {p : MPIR.Precision} (c : State p) (R : ℝ) :=
  p.errorUnit * (64*R^2 + 2*norm1 c.value)

def envelope {p : MPIR.Precision} (c : State p) (y : ℕ → State p) (U : ℝ) : ℕ → Envelope
  | 0 => ⟨2*U^2, 0, 2*noise c U⟩
  | n+1 =>
    let s := envelope c y U n
    let z := ‖(y (n+1)).value‖
    ⟨2*z*s.l, 2*z*s.q+s.l*s.l,
      (2*(z+(s.l+s.q))+s.e)*s.e+(2*s.l+s.q)*s.q+2*noise c (z+s.radius)⟩

def coeff {p : MPIR.Precision} (y : ℕ → State p) : ℕ → ℂ × ℂ
  | 0 => (1, 0)
  | n+1 =>
    let a := coeff y n
    let z := (y (n+1)).value
    (2*z*a.1, 2*z*a.2 + a.1^2)

/-- Uniform coefficient bounds also hold when the actual displacement
vanishes. Dividing by a measured displacement would not suffice. -/
theorem coefficient_bounds {p : MPIR.Precision} (c : State p) (y : ℕ → State p) (U : ℝ)
    (n : ℕ) :
    ‖(coeff y n).1‖ * (2*U^2) ≤ (envelope c y U n).l ∧
    ‖(coeff y n).2‖ * (2*U^2)^2 ≤ (envelope c y U n).q := by
  induction n with
  | zero => simp [coeff, envelope]
  | succ n ih =>
    simp only [coeff, envelope]
    have h : 0 ≤ 2*‖(y (n+1)).value‖ := by positivity
    constructor
    · rw [norm_mul, norm_mul, Complex.norm_two, mul_assoc]
      exact mul_le_mul_of_nonneg_left ih.1 h
    · refine le_trans (mul_le_mul_of_nonneg_right (norm_add_le ..) (sq_nonneg _)) ?_
      rw [norm_mul, norm_mul, Complex.norm_two, norm_pow, add_mul, mul_assoc,
        ← mul_pow, ← sq (envelope c y U n).l]
      exact add_le_add (mul_le_mul_of_nonneg_left ih.2 h)
        (pow_le_pow_left₀ (by positivity) ih.1 2)

theorem pair_noise {p : MPIR.Precision} {c x y x' y' : State p} {R : ℝ}
    (sx : SingleThreaded.Step c x x') (sy : SingleThreaded.Step c y y')
    (hx : ‖x.value‖ ≤ R) (hy : ‖y.value‖ ≤ R) :
    ‖(x'.value - (x.value^2+c.value)) - (y'.value - (y.value^2+c.value))‖ ≤
      2*noise c R := by
  rw [two_mul]
  exact (norm_sub_le ..).trans (add_le_add (step_noise sx hx) (step_noise sy hy))

/-- Connect an arbitrary pair of actual finite ST prefixes to the one
quadratic carried by the template. Local rounding may differ at every step. -/
theorem prefix_enclosure {p : MPIR.Precision} {c : State p} {x y : ℕ → State p} {U : ℝ}
    (hx : ‖(x 0).value‖ ≤ U) (hy : ‖(y 0).value‖ ≤ U) (n : ℕ)
    (sx : ∀ i ≤ n, SingleThreaded.Step c (x i) (x (i+1)))
    (sy : ∀ i ≤ n, SingleThreaded.Step c (y i) (y (i+1))) :
    let d := (x 0).value^2 - (y 0).value^2
    let g := envelope c y U n
    ∃ s : Terms, (x (n+1)).value = (y (n+1)).value + s.sum ∧
      s.l = (coeff y n).1*d ∧ s.q = (coeff y n).2*d^2 ∧ s.inside g.l g.q g.e := by
  let d := (x 0).value^2 - (y 0).value^2
  let residual (w : ℕ → State p) (i : ℕ) :=
    (w (i+1)).value - ((w i).value^2+c.value)
  induction n with
  | zero =>
    refine ⟨⟨d, 0, residual x 0 - residual y 0⟩, ?_, ?_, ?_, ?_⟩
    · simp only [Terms.sum, d, residual]
      ring
    · simp [coeff, d]
    · simp [coeff]
    · exact ⟨first_disk hx hy, (norm_zero : ‖(0 : ℂ)‖ = 0).le,
        pair_noise (sx 0 le_rfl) (sy 0 le_rfl) hx hy⟩
  | succ n ih =>
    obtain ⟨s, equality, linear, quadratic, box⟩ :=
      ih (fun i hi => sx i (Nat.le_succ_of_le hi)) (fun i hi => sy i (Nat.le_succ_of_le hi))
    let z := (y (n+1)).value
    let R := ‖z‖ + (envelope c y U n).radius
    have size : ‖(x (n+1)).value‖ ≤ R := by
      rw [equality]
      exact (norm_add_le ..).trans (add_le_add le_rfl (interior box))
    have base : ‖(y (n+1)).value‖ ≤ R :=
      le_add_of_nonneg_right ((norm_nonneg _).trans (interior box))
    have err := pair_noise (sx (n+1) le_rfl) (sy (n+1) le_rfl) size base
    let rx := residual x (n+1)
    let ry := residual y (n+1)
    refine ⟨s.next z (rx-ry), ?_, ?_, ?_, enclose_step box (le_refl _) err⟩
    · rw [← advance s z c.value rx ry]
      simp only [rx,ry,residual,equality,z]
      ring
    · simp only [Terms.next, coeff, linear, z]
      ring
    · simp only [Terms.next, coeff, linear, quadratic, z]
      ring

/-- If the last enclosure lies in the input disk, the same template bounds
every subsequent block, including its endpoint. No distinct knots or
identical high-precision states are required. The block length is m+1. -/
theorem closed_block {p : MPIR.Precision} {c : State p} {y : ℕ → State p}
    {x : ℕ → ℕ → State p} {U : ℝ} {m : ℕ}
    (hy : ‖(y 0).value‖ ≤ U) (hx : ‖(x 0 0).value‖ ≤ U)
    (sy : ∀ i ≤ m, SingleThreaded.Step c (y i) (y (i+1)))
    (sx : ∀ k i, i ≤ m → SingleThreaded.Step c (x k i) (x k (i+1)))
    (link : ∀ k, x (k+1) 0 = x k (m+1))
    (closed : ‖(y (m+1)).value‖ + (envelope c y U m).radius < U) :
    ∀ k j, j ≤ m →
      ‖(x k (j+1)).value - (y (j+1)).value‖ ≤ (envelope c y U j).radius := by
  have within (k : ℕ) (hk : ‖(x k 0).value‖ ≤ U) (j : ℕ) (hj : j ≤ m) :
      ‖(x k (j+1)).value - (y (j+1)).value‖ ≤ (envelope c y U j).radius := by
    obtain ⟨s, eq, _, _, box⟩ := prefix_enclosure hk hy j
      (fun i h => sx k i (h.trans hj)) (fun i h => sy i (h.trans hj))
    rw [eq, add_sub_cancel_left]
    exact interior box
  have entry (k : ℕ) : ‖(x k 0).value‖ ≤ U := by
    induction k with
    | zero => exact hx
    | succ k ih =>
      rw [link]
      have step := within k ih m le_rfl
      have total := (norm_add_le (y (m+1)).value
        ((x k (m+1)).value - (y (m+1)).value)).trans (add_le_add le_rfl step)
      rw [add_sub_cancel] at total
      exact total.trans closed.le
  exact fun k => within k (entry k)

/-- The centered quadratic is Lipschitz on the unit disk. In physical
units its two coefficients satisfy A=L/(2U) and B=Q/(4U). -/
theorem slope_bound {a b s x y : ℂ} {A B : ℝ}
    (ha : ‖a‖ ≤ A) (hb : ‖b‖ ≤ B) (hs : ‖s‖ ≤ 1)
    (hx : ‖x‖ ≤ 1) (hy : ‖y‖ ≤ 1) :
    ‖quad 0 a b (x-s)-quad 0 a b (y-s)‖ ≤ (A+4*B)*‖x-y‖ := by
  have pair := add_ball ((norm_sub_le x s).trans (add_le_add hx hs))
                        ((norm_sub_le y s).trans (add_le_add hy hs))
  rw [show quad 0 a b (x-s)-quad 0 a b (y-s) =
    (a+((x-s)+(y-s))*b)*(x-y) by unfold quad; ring]
  refine (mul_ball (add_ball ha (mul_ball pair hb)) le_rfl).trans ?_
  exact le_of_eq (by ring)

/-- Fixed-grid truncation is charged once, after the complete signed
numerator. The two component errors each cost at most a single grid unit. -/
theorem clip_grid {x y : ℂ} {u : ℝ}
    (hx : |x.re-y.re| ≤ u) (hy : |x.im-y.im| ≤ u) : ‖x-y‖ ≤ 2*u := by
  rw [two_mul]
  exact (Complex.norm_le_abs_re_add_abs_im _).trans (add_le_add hx hy)

/-- Collecting the full numerator before truncation gives exactly the
polynomial evaluated at the squared node, in units of the 5b grid. -/
theorem horner_grid (c a b w scale : ℂ) (h : scale ≠ 0) :
    quad (c/scale) (a/scale) (b/scale) ((w/scale)^2) =
      (c*scale^4+(a*scale^2+b*w^2)*w^2)/scale^5 := by
  unfold quad
  field_simp

/-- One block begins with the squared entrance in fixed units. The
next n squarings carry separate derivatives in the parameter and input. -/
structure BlockJet where
  z : ℂ
  dc : ℂ
  dt : ℂ

def block (U c t : ℂ) : ℕ → BlockJet
  | 0 => ⟨U^2*t+c, 1, U^2⟩
  | k+1 =>
    let a := block U c t k
    ⟨a.z^2+c, 2*a.z*a.dc+1, 2*a.z*a.dt⟩

theorem block_partials (U c t : ℂ) (k : ℕ) :
    HasDerivAt (fun x => (block U x t k).z) (block U c t k).dc c ∧
    HasDerivAt (fun x => (block U c x k).z) (block U c t k).dt t := by
  induction k with
  | zero =>
    refine ⟨(hasDerivAt_id' c).const_add (U^2*t), ?_⟩
    simpa [block] using ((hasDerivAt_id' t).const_mul (U^2)).add_const c
  | succ k ih =>
    constructor
    · simpa [block] using (ih.1.fun_pow 2).fun_add (hasDerivAt_id' c)
    · simpa [block] using (ih.2.fun_pow 2).add_const c

/-- At any split n, the two partial derivatives plus the moving input
term recover the ordinary derivative at n+1+k exactly. -/
theorem block_slope {U : ℂ} (hU : U ≠ 0) (c : ℂ) (n k : ℕ) :
    let u := orbit c n
    let a := block U c (u^2/U^2) k
    a.z = orbit c (n+1+k) ∧
    a.dc + a.dt*(2*u*exactDerivative c n/U^2) = exactDerivative c (n+1+k) := by
  induction k with
  | zero =>
    simp only [block, orbit, exactDerivative]
    constructor <;> field_simp
    ring
  | succ k ih =>
    dsimp only at ih ⊢
    rw [block, Nat.add_succ, orbit, exactDerivative]
    dsimp only
    rw [← ih.1, ← ih.2]
    exact ⟨rfl, by ring⟩

/-! ## Reusing a critical block at a different Newton parameter

The full polynomial identities below use exact complex numbers. A finite
jet retains only low total degrees and is untrusted. The certificate at
the end of this file checks the actual destination independently. -/

/-- An anchor a fixes every base state. The two independent variables
are the parameter shift q and the squared input t. Row k ends after
k+1 ordinary iterations, so even the zeroth row carries a unit slope. -/
def shifted (a q t : ℂ) : ℕ → BlockJet
  | 0 => ⟨t+q, 1, 1⟩
  | k+1 =>
    let v := shifted a q t k
    let base := orbit a (k+1)
    ⟨(2*base+v.z)*v.z+q, 2*(base+v.z)*v.dc+1, 2*(base+v.z)*v.dt⟩

/-- Adding the stored base recovers the ordinary map at the new
parameter. Both partial derivatives have the same anchor-independent
meaning. In particular, changing anchors cannot change the exact map. -/
theorem shifted_jet (a c t : ℂ) (k : ℕ) :
    let v := shifted a (c-a) t k
    let b := block 1 c t k
    orbit a (k+1) + v.z = b.z ∧ v.dc = b.dc ∧ v.dt = b.dt := by
  induction k with
  | zero =>
    dsimp only [shifted, block, orbit]
    exact ⟨by ring, rfl, by ring⟩
  | succ k ih =>
    dsimp only at ih ⊢
    rw [orbit, shifted, block]
    dsimp only
    rw [← ih.1, ← ih.2.1, ← ih.2.2]
    exact ⟨by ring, rfl, rfl⟩

/-- One block at any entrance index, with its moving input derivative.
There is no hypothesis that its length divides the requested period. -/
theorem shifted_block (a c : ℂ) (n k : ℕ) :
    let u := orbit c n
    let v := shifted a (c-a) (u^2) k
    orbit a (k+1) + v.z = orbit c (n+1+k) ∧
    v.dc + 2*u*exactDerivative c n*v.dt = exactDerivative c (n+1+k) := by
  have h := shifted_jet a c ((orbit c n)^2) k
  have d := block_slope (U := 1) one_ne_zero c n k
  dsimp only at h d ⊢
  simp only [one_pow, div_one] at d
  rw [h.1, h.2.1, h.2.2, ← d.2]
  exact ⟨d.1, by ring⟩

/-- Group the bivariate monomials by total degree after evaluation at
(t,q). In a product each pair contributes to the sum of the degrees.
The implementation stores the coefficient of every such monomial. -/
structure Homogeneous where
  l : ℂ
  a : ℂ
  b : ℂ
  d : ℂ
  e : ℂ

def Homogeneous.low (v : Homogeneous) := v.l + v.a
def Homogeneous.high (v : Homogeneous) := v.l + v.a + v.b + v.d
def Homogeneous.refined (v : Homogeneous) := v.high + v.e
def Homogeneous.step (v : Homogeneous) (Z q : ℂ) : Homogeneous :=
  ⟨2*Z*v.l + q, 2*Z*v.a + v.l^2, 2*Z*v.b + 2*v.l*v.a, 2*Z*v.d + 2*v.l*v.b + v.a^2,
   2*Z*v.e + 2*v.l*v.d + 2*v.a*v.b⟩

theorem coefficient_product (t q : ℂ) (i j r s : ℕ) :
    (t^i*q^j)*(t^r*q^s) = t^(i+r)*q^(j+s) := by
  rw [pow_add, pow_add]
  ring

/-- All three fitted orders use the same lower coefficients. The terms
on the right have strictly higher total degree, including the diagonal
square just once. No equality of truncated and true orbits is assumed. -/
theorem truncation (v : Homogeneous) (Z q : ℂ) :
    ((2*Z+v.low)*v.low+q) - (v.step Z q).low = 2*v.l*v.a+v.a^2 ∧
    ((2*Z+v.high)*v.high+q) - (v.step Z q).high =
      2*v.l*v.d + 2*v.a*v.b + 2*v.a*v.d + v.b^2 + 2*v.b*v.d + v.d^2 ∧
    ((2*Z+v.refined)*v.refined+q) - (v.step Z q).refined =
      2*v.a*v.d + v.b^2 + 2*v.b*v.d + v.d^2 + 2*v.e*v.high + v.e^2 := by
  simp only [Homogeneous.low, Homogeneous.refined, Homogeneous.high, Homogeneous.step]
  exact ⟨by ring, by ring, by ring⟩

/-- Differentiating an arbitrary retained term at the actual parameter
does not require division by either t or q. It works at a fresh anchor. -/
theorem term_slope {u : ℂ → ℂ} {c D : ℂ} (a A : ℂ) (i j : ℕ)
    (hu : HasDerivAt u D c) :
    HasDerivAt (fun z => A*(u z ^ 2)^i*(z-a)^j)
      (A*(u c ^ 2)^i*(j*(c-a)^(j-1)) +
       2*u c*D*(A*(i*(u c ^ 2)^(i-1))*(c-a)^j)) c := by
  have hq := ((hasDerivAt_id' c).sub_const a).fun_pow j
  have ht := ((hu.fun_pow 2).fun_pow i).const_mul A
  convert ht.fun_mul hq using 1
  ring

/-- A tail can change the reference offset at any step. The state and
total slope are invariant under a rebase, including at the critical point. -/
theorem shifted_tail_step (a c Z X D : ℂ) :
    (Z^2+a) + ((2*Z+(X-Z))*(X-Z)+(c-a)) = X^2+c ∧
    2*(Z+(X-Z))*D+1 = 2*X*D+1 := by
  constructor <;> ring

def tailRun (a c : ℂ) (base : ℕ → ℂ) (x d : ℂ) : ℕ → ℂ × ℂ
  | 0 => (x, d)
  | j+1 =>
    let v := tailRun a c base x d j
    let Z := base j
    let δ := v.1-Z
    (Z^2+a + ((2*Z+δ)*δ + (c-a)), 2*(Z+δ)*v.2+1)

theorem tail_run (a c : ℂ) (base : ℕ → ℂ) (start count : ℕ) :
    tailRun a c base (orbit c start) (exactDerivative c start) count =
      (orbit c (start+count), exactDerivative c (start+count)) := by
  induction count with
  | zero => rfl
  | succ j ih =>
    rw [tailRun, ih, Nat.add_succ, orbit, exactDerivative]
    have step := shifted_tail_step a c (base j) (orbit c (start+j)) (exactDerivative c (start+j))
    exact Prod.ext step.1 step.2

/-- One last complete block and the entire remaining tail recover the
requested endpoint and derivative. The tail can exceed a block. -/
theorem block_and_tail (a c : ℂ) (base : ℕ → ℂ) (start k period : ℕ)
    (fits : start+1+k ≤ period) :
    let u := orbit c start
    let v := shifted a (c-a) (u^2) k
    tailRun a c base (orbit a (k+1)+v.z) (v.dc+2*u*exactDerivative c start*v.dt)
      (period-(start+1+k)) = (orbit c period, exactDerivative c period) := by
  dsimp only
  obtain ⟨state, slope⟩ := shifted_block a c start k
  rw [state, slope, tail_run, Nat.add_sub_of_le fits]

/-- Iterating even a reused block always updates the incoming derivative.
The base orbit is fixed at a, while the moving parameter is c. -/
def repeatBlocks (a c : ℂ) (k : ℕ) : ℕ → ℂ × ℂ
  | 0 => (0, 0)
  | count+1 =>
    let prev := repeatBlocks a c k count
    let v := shifted a (c-a) (prev.1^2) k
    (orbit a (k+1) + v.z, v.dc + 2*prev.1*prev.2*v.dt)

theorem repeated_shift (a c : ℂ) (k count : ℕ) :
    repeatBlocks a c k count =
      (orbit c (count*(k+1)), exactDerivative c (count*(k+1))) := by
  induction count with
  | zero => simp [repeatBlocks, orbit, exactDerivative]
  | succ n ih =>
    rw [repeatBlocks, ih, Nat.succ_mul,
      show n*(k+1)+(k+1) = n*(k+1)+1+k by omega]
    exact Prod.ext (shifted_block a c (n*(k+1)) k).1 (shifted_block a c (n*(k+1)) k).2

/-- In exact arithmetic the early handoff index may be chosen dynamically,
including a stop before the first or after the last full block. The tail
cannot be shortened to period % (k+1) unless the count is maximal. -/
theorem complete_shift (a c : ℂ) (base : ℕ → ℂ) (k count period : ℕ)
    (fits : count*(k+1) ≤ period) :
    let endPoint := repeatBlocks a c k count
    tailRun a c base endPoint.1 endPoint.2 (period-count*(k+1)) =
      (orbit c period, exactDerivative c period) := by
  dsimp only
  rw [repeated_shift]
  simpa only [Nat.add_sub_of_le fits] using
    tail_run a c base (count*(k+1)) (period-count*(k+1))

/-- Derivative of the squared entry in fixed units. U remains constant
for a single set of knots, even if another Newton pass chooses a new U. -/
theorem entry_derivative {u : ℂ → ℂ} {c d : ℂ} (U : ℂ)
    (hd : HasDerivAt u d c) :
    HasDerivAt (fun z => (u z)^2 / U^2) (2*u c*d / U^2) c := by
  simpa using (hd.fun_pow 2).div_const (U^2)

/-- Differentiate a Horner stage when both its coordinate and its
coefficients move. This accounts for the partial parameter derivative. -/
theorem moving_horner {a b t : ℂ → ℂ} {c da db dt : ℂ}
    (ha : HasDerivAt a da c) (hb : HasDerivAt b db c) (ht : HasDerivAt t dt c) :
    HasDerivAt (fun z => a z + b z*t z) (da + (db*t c + b c*dt)) c :=
  ha.fun_add (hb.fun_mul ht)

theorem knot_slope (next partialSlope entryRate : ℂ) :
    (next-partialSlope*entryRate)+partialSlope*entryRate = next := by ring

/-- A small derivative error alone does not ensure a small Newton error.
Use the actual denominator margin, including its uncertainty. -/
theorem correction_bound {z d z' d' : ℂ} {ez ed : ℝ}
    (hz : ‖z'-z‖ ≤ ez) (hd : ‖d'-d‖ ≤ ed) (positive : ed < ‖d‖) :
    ‖z'/d' - z/d‖ ≤ (ez + ‖z/d‖*ed)/(‖d‖-ed) := by
  have hs : 0 < ‖d‖ := ((norm_nonneg _).trans hd).trans_lt positive
  apply GPU.Refinement.quotient_error (norm_pos_iff.mp hs) (sub_pos.mpr positive) _ hz hd
  have h := norm_sub_norm_le d d'
  rw [norm_sub_rev] at h
  linarith only [h,hd]

open GPU.Research PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap

/-- The local scan certifies the actual stored candidate, even for an
inaccurate fit. The search disk need not isolate the center globally. -/
theorem certified_root {g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid}
    {candidate seed : Parameter} {p : ℕ}
    {ρ ε square : ℚ} {b : Disk.Box} (hp : 0 < p)
    (scan : Disk.scan g candidate ρ p p 0 Disk.initial = some b)
    (self : Disk.selfTest g b ρ = true)
    (accepted : Disk.accepts g candidate b ρ ε candidate = true)
    (inside : (g.normUp (sub candidate seed) + ε)^2 ≤ square) :
    ExactCorrection.Verified p ε candidate ∧
    ∃ root ∈ Disk.ball candidate ρ, GPU.Period.LeastPeriod root p ∧
      (∀ z ∈ Disk.ball candidate ρ, orbit z p = 0 → z = root) ∧
      dist candidate.value root ≤ (ε:ℝ) ∧ dist root seed.value ^ 2 ≤ (square:ℝ) := by
  have valid := (Disk.scan_sound (Disk.start _ _) (by omega) scan).1
  obtain ⟨root,mem,least,unique,verify⟩ := Disk.common_root hp scan self
  have near := (verify candidate ε accepted).2.2
  have within : dist root seed.value ≤ (↑(g.normUp (sub candidate seed) + ε) : ℝ) := by
    have bound := g.normUp_bound (sub candidate seed)
    rw [value_sub, ← dist_eq_norm] at bound
    rw [Rat.cast_add, add_comm]
    exact (dist_triangle root candidate.value seed.value).trans
      (add_le_add (by rwa [dist_comm]) bound)
  exact ⟨ExactCorrection.actual valid self accepted, root, mem, least, unique, near,
    (pow_le_pow_left₀ dist_nonneg within 2).trans (by exact_mod_cast inside)⟩

/-- The checker buffers norms of the old center. No radius, secant
allowance or divisor decision may be taken from the speculative future. -/
structure Row where
  i : ℕ
  twiceZ : ℤ
  slope : ℤ
  lower : ℚ

structure Radii where
  e : ℤ
  r : ℤ
  t : ℤ

def prepare (g : IntegerScan.G) (keep : ℕ) (c : IntegerScan.Pair) :
    ℕ → ℕ → IntegerScan.Pair → IntegerScan.Pair →
      List Row × IntegerScan.Pair × IntegerScan.Pair
  | 0, _, z, d => ([], z, d)
  | n+1, i, z, d =>
    let row : Row := ⟨i, 2 * IntegerScan.upper g keep z, IntegerScan.upper g keep d,
      Disk.lower (IntegerScan.pair g z)⟩
    let next := IntegerScan.step g keep c 0 ⟨z,d,0,0,0⟩
    let tailRows := prepare g keep c n (i+1) next.z next.d
    (row :: tailRows.1, tailRows.2)

def consume (g : IntegerScan.G) (radius : ℤ) (p : ℕ) (cancel : ℕ → Bool) :
    List Row → Radii → Option Radii
  | [], b => some b
  | h::rest, b =>
    if h.i%64 = 0 ∧ cancel h.i then none
    else if IntegerScan.read g b.r > 1 ||
        (h.i > 0 && p%h.i == 0 && !decide (IntegerScan.read g b.r < h.lower)) then none
    else consume g radius p cancel rest
      ⟨IntegerScan.up g ((h.twiceZ+b.e)*b.e) 2,
       IntegerScan.up g ((h.twiceZ+b.r)*b.r) (radius+2),
       IntegerScan.up g (h.twiceZ*b.t+2*b.r*(h.slope+b.t)) 2⟩

/-- Batches may have arbitrary lengths, including a short final batch.
The consumer always starts with the preceding batch's three bounds. -/
theorem consume_append (g : IntegerScan.G) (radius : ℤ) (p : ℕ) (cancel : ℕ → Bool)
    (first last : List Row) (b : Radii) :
    consume g radius p cancel (first ++ last) b =
      (consume g radius p cancel first b).bind (consume g radius p cancel last) := by
  induction first generalizing b with
  | nil => rfl
  | cons h rest ih =>
    rw [List.cons_append, consume, consume]
    split
    · rfl
    split
    · rfl
    exact ih _

def pipeline (g : IntegerScan.G) (keep : ℕ) (c : IntegerScan.Pair) (radius : ℤ)
    (p : ℕ) (cancel : ℕ → Bool) (n i : ℕ) (s : IntegerScan.State) : Option IntegerScan.State :=
  let rows := prepare g keep c n i s.z s.d
  (consume g radius p cancel rows.1 ⟨s.e,s.r,s.t⟩).map
    (fun b => ⟨rows.2.1, rows.2.2, b.e, b.r, b.t⟩)

/-- Computing all the centers first and consuming their rows in order
gives the same accepted state as the interleaved integer recurrence. -/
theorem pipeline_eq (g : IntegerScan.G) (keep : ℕ) (c : IntegerScan.Pair) (radius : ℤ)
    (p : ℕ) (cancel : ℕ → Bool) (n i : ℕ) (s : IntegerScan.State) :
    pipeline g keep c radius p cancel n i s =
      IntegerScan.scan g keep c radius p cancel n i s := by
  induction n generalizing i s with
  | zero => rfl
  | succ n ih =>
    have sameTest :
        ((IntegerScan.box g s).r > 1 ||
          (i > 0 && p%i == 0 && !Disk.separated (IntegerScan.box g s))) =
        (IntegerScan.read g s.r > 1 ||
          (i > 0 && p%i == 0 &&
            !decide (IntegerScan.read g s.r < Disk.lower (IntegerScan.pair g s.z)))) := by rfl
    rw [IntegerScan.scan, ← ih, sameTest]
    simp only [pipeline, prepare, consume]
    split
    · rfl
    split <;> rfl

/-- Connect either retained norm width and the staged checker to the
root theorem. The terminal tests are always on the full destination grid. -/
theorem integer_root {g : IntegerScan.G} {keep : ℕ} {c : IntegerScan.Pair}
    {seed : Parameter} {p : ℕ} {radius : ℤ} {ε square : ℚ} {s : IntegerScan.State}
    {cancel : ℕ → Bool} (hp : 0 < p)
    (scan : pipeline g keep c radius p cancel p 0 default = some s)
    (pass : Disk.acceptPair g (IntegerScan.pair g c) (IntegerScan.box g s)
      (IntegerScan.read g radius) ε (IntegerScan.pair g c) (IntegerScan.pair g c) = true)
    (inside : (g.normUp (sub (IntegerScan.pair g c) seed) + ε)^2 ≤ square) :
    let candidate := IntegerScan.pair g c
    ExactCorrection.Verified p ε candidate ∧
    ∃ root ∈ Disk.ball candidate (IntegerScan.read g radius), GPU.Period.LeastPeriod root p ∧
      (∀ z ∈ Disk.ball candidate (IntegerScan.read g radius), orbit z p = 0 → z = root) ∧
      dist candidate.value root ≤ (ε:ℝ) ∧ dist root seed.value ^ 2 ≤ (square:ℝ) := by
  rw [pipeline_eq] at scan
  have enlarged := IntegerScan.refinement g keep c radius p cancel p 0 default s scan
  have start : IntegerScan.box g default = Disk.initial := by
    change IntegerScan.box g ⟨⟨0,0⟩,⟨0,0⟩,0,0,0⟩ = Disk.initial
    simp [IntegerScan.box, IntegerScan.pair, IntegerScan.read, Disk.initial]
  rw [start] at enlarged
  obtain ⟨b, run, _, ok⟩ := FinalAcceptance.reduce enlarged pass
  simp only [Disk.acceptPair, Bool.and_eq_true] at ok
  exact certified_root hp run ok.1.1 ok.1.2 inside

/-- A failed reuse check restarts the trial at the same parameter. The
old block can neither supply the next displacement nor affect the seed. -/
def retry {α : Type} (fresh : ℂ → Option α) (validate : α → Bool)
    (current : ℂ) (reused : Option α) : Option α :=
  match reused with
  | some a => if validate a then some a else (fresh current).filter validate
  | none => (fresh current).filter validate

theorem fresh_on_failure {α : Type} (fresh : ℂ → Option α) (validate : α → Bool)
    (current : ℂ) (a : α) (failed : validate a = false) :
    retry fresh validate current (some a) = retry fresh validate current none := by
  simp [retry, failed]

/-- Direct recovery may write partial checkpoints. Final publication is
deferred to the independent scan. An existing complete file is read-only. -/
inductive Origin where
  | proposed | recovered | existing

structure CheckedAnswer (α : Type) where
  position : α
  writeComplete : Bool

def publish {α : Type} (origin : Origin) (x : α) (checked stored cancel save : Bool) :
    Option (CheckedAnswer α) :=
  if checked && stored && !cancel then
    some ⟨x, match origin with | .existing => false | _ => save⟩
  else none

theorem publication_gate {α : Type} {origin : Origin} {x : α} {checked stored cancel save : Bool}
    {result : CheckedAnswer α} (h : publish origin x checked stored cancel save = some result) :
    checked = true ∧ stored = true ∧ cancel = false ∧ result.position = x ∧
    (origin = .existing → result.writeComplete = false) := by
  unfold publish at h
  split at h
  · rename_i ok
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at ok
    cases h
    exact ⟨ok.1.1, ok.1.2, ok.2, rfl, fun eq => by subst origin; rfl⟩
  · contradiction

/-- The two fitted slopes have to agree relatively even at a zero
correction. The absolute goal applies to the step only. These are work
selection tests on squared norms, never a substitute for integer_root. -/
structure Estimate where
  slope : ℂ
  correction : ℂ

def compatible (lo hi : Estimate) (goal : ℕ) : Prop :=
  ‖hi.slope - lo.slope‖^2 ≤ ‖hi.slope‖^2 / 2^32 ∧
  (‖hi.correction - lo.correction‖^2 ≤ ‖hi.correction‖^2 / 2^32 ∨
   ‖hi.correction - lo.correction‖^2 ≤ 1 / 2^(2*(goal+8)))

theorem slope_veto {lo hi : Estimate} (goal : ℕ)
    (bad : ‖hi.slope‖^2 / 2^32 < ‖hi.slope - lo.slope‖^2) :
    ¬ compatible lo hi goal := fun h => (not_lt_of_ge h.1) bad

/-- Even unanimous estimates can be wrong. Agreement cannot remove
the independent certificate gate. -/
theorem agreement_needs_check (v : Estimate) (goal : ℕ) (x : Parameter) (save : Bool) :
    compatible v v goal ∧ publish .proposed x false true false save = none := by
  refine ⟨⟨?_, Or.inl ?_⟩, rfl⟩ <;> rw [sub_self, norm_zero, zero_pow (by decide)] <;> positivity

/-- Check the actual candidate. The proposed route, numerical algorithm,
and any accepted or rejected cross-parameter estimates are immaterial to
the final bound. The scan must finish, certify the disk and fit the search. -/
def verifyAndPublish (g : IntegerScan.G) (keep : ℕ) (c : IntegerScan.Pair)
    (seed : Parameter) (p : ℕ) (radius : ℤ) (ε square : ℚ) (cancel : ℕ → Bool)
    (origin : Origin) (stored stopped save : Bool) : Option (CheckedAnswer Parameter) :=
  let x := IntegerScan.pair g c
  (pipeline g keep c radius p cancel p 0 default).bind fun s =>
    publish origin x (Disk.acceptPair g x (IntegerScan.box g s)
      (IntegerScan.read g radius) ε x x &&
      decide ((g.normUp (sub x seed) + ε)^2 ≤ square)) stored stopped save

theorem published_root {g : IntegerScan.G} {keep : ℕ} {c : IntegerScan.Pair}
    {seed : Parameter} {p : ℕ} {radius : ℤ} {ε square : ℚ} {cancel : ℕ → Bool}
    {origin : Origin} {stored stopped save : Bool} {out : CheckedAnswer Parameter}
    (hp : 0 < p)
    (success : verifyAndPublish g keep c seed p radius ε square cancel origin stored stopped save =
      some out) :
    ExactCorrection.Verified p ε out.position ∧
    ∃ root ∈ Disk.ball out.position (IntegerScan.read g radius), GPU.Period.LeastPeriod root p ∧
      (∀ z ∈ Disk.ball out.position (IntegerScan.read g radius), orbit z p = 0 → z = root) ∧
      dist out.position.value root ≤ (ε:ℝ) ∧ dist root seed.value ^ 2 ≤ (square:ℝ) := by
  unfold verifyAndPublish at success
  dsimp only at success
  cases scan : pipeline g keep c radius p cancel p 0 default with
  | none => simp [scan] at success
  | some s =>
    rw [scan, Option.bind_some] at success
    obtain ⟨tests, _, _, position, _⟩ := publication_gate success
    rw [Bool.and_eq_true, decide_eq_true_eq] at tests
    rw [position]
    exact integer_root hp scan tests.1 tests.2

end
end FractalSharkProofs.ReferenceOrbit.CertifiedReturnMap
