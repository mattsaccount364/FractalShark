module

public import FractalSharkProofs.ReferenceOrbit.LAv3Escape
public import FractalSharkProofs.ReferenceOrbit.LAv2Table
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open LAv2Handoff
noncomputable section

open ScalarRebase
variable {p : Prefix} {s t : ScalarRebase.State p} {target anchor offset : ℂ}
  {x y : ℝ} {a : Arithmetic}

/-- Fixed for a traversal. Absolute residuals must also cover exceptional
range, exponent alignment, reductions and the chosen FMA schedule. -/
inductive Precision where
  | fp32 | fp64
  deriving DecidableEq

def Precision.bits : Precision → ℕ
  | .fp32 => 24
  | .fp64 => 53

def Precision.unitRoundoff (f : Precision) : ℝ := 1 / 2^f.bits

/-- The stamp is preserved by each transition. The metric at handoff is
Euclidean, with conversion to the scalar one-norm only on scalar entry. -/
structure Covered (f : Precision) (c : ℂ) (s : ScalarRebase.State p) (e : ℝ) : Prop where
  safe : ∀ k, 1 ≤ k → k ≤ s.iteration → Complex.normSq (orbit c k) ≤ 256
  bound : ‖s.value-orbit c s.iteration‖ ≤ e

variable {f : Precision}

theorem Covered.advance (h : Covered f target s x) {budget : ℝ}
    (w : Walk target budget s.iteration s.value x t.iteration t.value y) :
    Covered f target t y := by
  obtain ⟨he,hs⟩ := walk_sound w h.bound
  refine ⟨?_,he⟩
  intro k hk hlast
  by_cases hi : k ≤ s.iteration
  · exact h.safe k hk hi
  rw [Complex.normSq_eq_norm_sq,show (256:ℝ) = 16^2 by norm_num]
  exact pow_le_pow_left₀ (norm_nonneg _) (hs k (by omega) hlast) 2

theorem Covered.scalar (h : Covered f target s x)
    (b : ErrorBudget (p := p) a anchor offset) {mu : ℝ}
    (hm : |a.normSq (evaluated a offset s)-Complex.normSq (evaluated a offset s)| ≤ mu)
    (go : a.normSq (evaluated a offset s) + Escape.uncertainty (evaluated a offset s)
      (b.beforeReconstruct target s (2*x) + b.reconstruct s) mu ≤ 256) :
    Covered f target (commit a offset s) (b.carried target s (2*x)) := by
  have hit : norm1 (s.value-orbit target s.iteration) ≤ 2*x := by
    unfold norm1
    linarith [h.bound, Complex.abs_re_le_norm (s.value-orbit target s.iteration),
      Complex.abs_im_le_norm (s.value-orbit target s.iteration)]
  refine ⟨?_,(Complex.norm_le_abs_re_add_abs_im _).trans (b.commit_le s hit)⟩
  intro k hk ht
  rw [commit_iteration] at ht
  by_cases hi : k ≤ s.iteration
  · exact h.safe k hk hi
  rw [show k = s.iteration+1 by omega]
  linarith only [go,(abs_le.mp (Escape.attempted_uncertainty_le b s hit hm)).1]

theorem Covered.finish (h : Covered f target s x) {cap : ℕ} (within : s.iteration ≤ cap)
    {b : ErrorBudget (p := p) a anchor offset}
    (g : Guards b target (cap-s.iteration) s (2*x)) :
    let r := ScalarRebase.run a offset (cap-s.iteration) s
    (r.observed.1,r.observed.2.isSome) = outcome target cap :=
  recover h.safe h.bound within g

/-- Match the finer slot against the parent's existing descent index.
An unmatched position cannot use this promotion. -/
theorem promotion {table : Table p} (g : LAv2Table.Generated table)
    {l j : ℕ} {row : Row} (hl : 0 < l) (ht : l ≤ table.levels)
    (hj : j < (g.layout l).count) (hr : table.row l j = some row)
    (fine : table.boundary (l-1) row.nextStageIndex = some s.cursor) :
    table.boundary l j = some s.cursor :=
  (g.fallback_boundary hl ht hj hr).symm.trans fine

/-- Two-sided screen for rounded squared magnitude m and rounded prepared
Chebyshev measurement v. The middle region falls through to preparation. -/
theorem screen (d : ℂ) {m v dm dv T : ℝ}
    (hm : |m-Complex.normSq d| ≤ dm)
    (hv : |v-chebyshev (prepare 0 d)| ≤ dv) :
    (m+dm+dv < T → v < T) ∧ (2*(T+dv) ≤ m-dm → T ≤ v) := by
  have hc : chebyshev (prepare 0 d) ≤ ‖prepare 0 d‖ :=
    max_le (Complex.abs_re_le_norm _) (Complex.abs_im_le_norm _)
  have hl := (Complex.norm_le_abs_re_add_abs_im _).trans (norm1_le_twice_chebyshev (prepare 0 d))
  have hn : ‖prepare 0 d‖ = Complex.normSq d := by
    simp [prepare,Complex.norm_mul_self_eq_normSq]
  rw [hn] at hc hl
  obtain ⟨h₁,h₂⟩ := abs_le.mp hm
  obtain ⟨h₃,h₄⟩ := abs_le.mp hv
  constructor <;> intro h <;> linarith

/-- The same disk can cover a whole tile. The center intercept includes
the reference endpoint and center offset. Width is a parameter radius. -/
theorem tile_disk (A B center d q z : ℂ) {r width E : ℝ}
    (hd : ‖d‖ ≤ r) (hq : ‖q‖ ≤ width)
    (herr : ‖z-(A*d^2+center+B*q)‖ ≤ E)
    (ok : ‖A‖*r^2+‖center‖+‖B‖*width+E ≤ r) : ‖z‖ ≤ r := by
  have ha : ‖A*d^2‖ ≤ ‖A‖*r^2 := by
    rw [Complex.norm_mul,Complex.norm_pow]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hd 2) (norm_nonneg _)
  have hb : ‖B*q‖ ≤ ‖B‖*width := by
    rw [Complex.norm_mul]
    exact mul_le_mul_of_nonneg_left hq (norm_nonneg _)
  linarith only [norm_sub_norm_le z (A*d^2+center+B*q),herr,ok,ha,hb,
    norm_add_le (A*d^2) center,norm_add_le (A*d^2+center) (B*q)]

/-- Induct over arbitrary offsets from entry, including a partial final
period. The phase hypothesis is required for every reachable entry. -/
theorem Covered.trap (h : Covered f target s x) {L cap : ℕ} {r : ℝ}
    (pos : 0 < L) (inside : ‖s.value‖+x ≤ r)
    (block : ∀ i, s.iteration ≤ i → ‖orbit target i‖ ≤ r →
      (∀ j, 1 ≤ j → j ≤ L → Complex.normSq (orbit target (i+j)) ≤ 256) ∧
        ‖orbit target (i+L)‖ ≤ r) :
    outcome target cap = (cap,false) := by
  have start : ‖orbit target s.iteration‖ ≤ r := by
    have he := h.bound
    rw [norm_sub_rev] at he
    linarith only [inside,he,norm_sub_norm_le (orbit target s.iteration) s.value]
  have tail : ∀ n i, s.iteration ≤ i → ‖orbit target i‖ ≤ r → 1 ≤ n →
      Complex.normSq (orbit target (i+n)) ≤ 256 := by
    intro n
    induction n using Nat.strong_induction_on with
    | ind n ih =>
      intro i hi hin hn
      obtain ⟨safe,next⟩ := block i hi hin
      by_cases short : n ≤ L
      · exact safe n hn short
      rw [show i+n = i+L+(n-L) by omega]
      exact ih (n-L) (by omega) (i+L) (by omega) next (by omega)
  have all := Escape.direct_after_safe_prefix target cap 0 0 (by
    intro k hk _
    rw [Nat.zero_add]
    by_cases early : k ≤ s.iteration
    · exact h.safe k hk early
    have late := tail (k-s.iteration) s.iteration le_rfl start (by omega)
    rwa [Nat.add_sub_of_le (by omega : s.iteration ≤ k)] at late)
  simp only [Nat.add_zero,Nat.zero_add] at all
  simp [outcome,all,direct]

/-- A tile around the period-two center. Even the exact boundary of
the stated closed disk is included. -/
theorem period_two (h : Covered f target s x) (cap : ℕ)
    (tile : ‖target+1‖ ≤ 1/64) (entry : ‖s.value‖+x ≤ 1/8) :
    outcome target cap = (cap,false) := by
  apply h.trap (L := 2) (by decide) entry
  intro i _ hi
  let u := orbit target i ^ 2 + (target+1)
  have hu : ‖u‖ ≤ 1/32 := by
    apply (norm_add_le _ _).trans
    rw [Complex.norm_pow]
    nlinarith [norm_nonneg (orbit target i)]
  have h1 : orbit target (i+1) = u-1 := by rw [orbit]; unfold u; ring
  have h2 : orbit target (i+2) = u^2-2*u+(target+1) := by rw [orbit,h1]; ring
  have first : ‖orbit target (i+1)‖ ≤ 16 := by
    rw [h1]
    apply (norm_sub_le _ _).trans
    rw [show ‖(1:ℂ)‖ = 1 by norm_num [Complex.norm_def]]
    linarith
  have last : ‖orbit target (i+2)‖ ≤ 1/8 := by
    rw [h2]
    apply (norm_add_le _ _).trans
    apply (add_le_add (norm_sub_le _ _) tile).trans
    rw [Complex.norm_pow,Complex.norm_mul,Complex.norm_ofNat]
    nlinarith [norm_nonneg u]
  refine ⟨?_,last⟩
  intro j hj hj'
  have small : ‖orbit target (i+j)‖ ≤ 16 := by
    rcases (show j = 1 ∨ j = 2 by omega) with rfl | rfl
    · exact first
    · linarith
  rw [Complex.normSq_eq_norm_sq]
  nlinarith [norm_nonneg (orbit target (i+j))]

/-- For a warp, prior to its first successful retry each lane must
execute its original scalar prefix. The longest such prefix bounds
the number of scalar rounds even with free jumps and no divergence. -/
theorem savings_ceiling {lanes : Type} [Fintype lanes]
    (first actual : lanes → ℕ) (same : ∀ i, first i ≤ actual i) (base : ℕ) :
    base - Finset.univ.sup actual ≤ base - Finset.univ.sup first :=
  Nat.sub_le_sub_left (Finset.sup_mono_fun (fun i _ => same i)) _

/-- One format for both the screening measurement and the prepared gate.
The relative scale is valid for normal correctly rounded operations.
The additive terms must absorb all remaining implementation errors. -/
structure Measured (f : Precision) (exact rounded scale extra : ℝ) : Prop where
  allowance : |rounded-exact| ≤ f.unitRoundoff*scale+extra

theorem measured_screen (d : ℂ) {m v sm sv em ev T : ℝ}
    (hm : Measured f (Complex.normSq d) m sm em)
    (hv : Measured f (chebyshev (prepare 0 d)) v sv ev) :
    let dm := f.unitRoundoff*sm+em
    let dv := f.unitRoundoff*sv+ev
    (m+dm+dv < T → v < T) ∧ (2*(T+dv) ≤ m-dm → T ≤ v) :=
  screen d hm.allowance hv.allowance

/-- A four-update row has three omitted squares. With |2Z| ≤ 4
the displacement of its affine tail grows by at most 1,5,21 times
the combined input bound. The factor five includes error feedback. -/
theorem short_peak (e : ℕ → ℝ) {u r : ℝ} (_hu : 0 ≤ u) (hr : 0 ≤ r)
    (small : 31*r + 591*u^2 ≤ 1/4) (domain : 21*u ≤ 1/4)
    (start : e 0 ≤ 0) (nonneg : ∀ i, 0 ≤ e i)
    (step : ∀ i < 3, let a : ℝ := if i = 0 then 1 else if i = 1 then 5 else 21
                     e (i+1) ≤ (4+2*a*u+e i)*e i + r + (a*u)^2)
    (k : ℕ) (hk : k ≤ 3) : e k ≤ 31*r+591*u^2 := by
  have lin (i : ℕ) (hi : i < 3) (h : e i ≤ 1/4) :
      let a : ℝ := if i = 0 then 1 else if i = 1 then 5 else 21
      e (i+1) ≤ 5*e i+r+(a*u)^2 := by
    apply (step i hi).trans
    refine add_le_add (add_le_add (mul_le_mul_of_nonneg_right ?_ (nonneg i)) le_rfl) le_rfl
    split_ifs <;> linarith
  have h1 := lin 0 (by decide) (by linarith)
  norm_num at h1
  have h2 := lin 1 (by decide) (by nlinarith [sq_nonneg u])
  norm_num at h2
  have h3 := lin 2 (by decide) (by nlinarith [sq_nonneg u])
  norm_num at h3
  have cases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 := by omega
  rcases cases with rfl | rfl | rfl | rfl <;> nlinarith [sq_nonneg u]

/-- A fixed traversal interface. Each admissible jump must be evaluated
by the same format-specific implementation, including returned states. -/
structure Engine (p : Prefix) (f : Precision) (anchor offset : ℂ) where
  scalar : Arithmetic
  errors : ErrorBudget (p := p) scalar anchor offset
  row : ScalarRebase.State p → ℕ → Option (ScalarRebase.State p)
  measurement : ℂ → ℝ
  magnitude : ∀ z, Measured f (Complex.normSq z) (scalar.normSq z)
    (Complex.normSq z) (measurement z)

inductive Route (engine : Engine p f anchor offset) (c : ℂ) :
    ScalarRebase.State p → ℝ → ScalarRebase.State p → ℝ → Prop
  | start (s e) : Route engine c s e s e
  | jump {s e t x u y budget} (level : ℕ) (prev : Route engine c s e t x)
      (ran : engine.row t level = some u) (progress : t.iteration < u.iteration)
      (w : Walk c budget t.iteration t.value x u.iteration u.value y) :
      Route engine c s e u y
  | next {s e t x} (prev : Route engine c s e t x)
      (safe : let z := evaluated engine.scalar offset t
              engine.scalar.normSq z + Escape.uncertainty z
                (engine.errors.beforeReconstruct c t (2*x)+engine.errors.reconstruct t)
                (f.unitRoundoff*Complex.normSq z+engine.measurement z) ≤ 256) :
      Route engine c s e (commit engine.scalar offset t) (engine.errors.carried c t (2*x))

theorem Route.sound {engine : Engine p f anchor offset}
    (path : Route engine target s x t y) (h : Covered f target s x) :
    Covered f target t y := by
  induction path with
  | start => exact h
  | jump _ _ _ _ w ih => exact ih.advance w
  | next _ safe ih => exact ih.scalar engine.errors (engine.magnitude _).allowance safe

/-- A closed result for a fresh pixel. No arithmetic assumptions are
needed when the parameter tile is enclosed before any approximation. -/
theorem period_two_fresh (c : ℂ) (cap : ℕ) (tile : ‖c+1‖ ≤ 1/64) :
    outcome c cap = (cap,false) := by
  let ref : Prefix := ⟨1,fun _ => 0,rfl⟩
  let init : ScalarRebase.State ref := ⟨0,0,0⟩
  have h : Covered .fp32 c init 0 := by
    constructor
    · intro k hk hlast
      change k ≤ 0 at hlast
      omega
    · simp [ScalarRebase.State.value,init,ref,orbit]
  exact period_two h cap tile (by simp [ScalarRebase.State.value,init,ref])

/-- Discharge the endpoint obligation of the repeating block with the
uniform residual of a stored quadratic map. A tile of radius zero
specializes to one pixel. -/
theorem Covered.return_disk (h : Covered f target s x) {L cap : ℕ} {r width E : ℝ}
    (A B center q : ℂ) (pos : 0 < L) (inside : ‖s.value‖+x ≤ r) (hq : ‖q‖ ≤ width)
    (safe : ∀ i, s.iteration ≤ i → ‖orbit target i‖ ≤ r →
      ∀ j, 1 ≤ j → j ≤ L → Complex.normSq (orbit target (i+j)) ≤ 256)
    (residual : ∀ i, s.iteration ≤ i → ‖orbit target i‖ ≤ r →
      ‖orbit target (i+L)-(A*orbit target i^2+center+B*q)‖ ≤ E)
    (ok : ‖A‖*r^2+‖center‖+‖B‖*width+E ≤ r) :
    outcome target cap = (cap,false) :=
  h.trap pos inside (fun i hi hd =>
    ⟨safe i hi hd,tile_disk A B center _ q _ hd hq (residual i hi hd) ok⟩)

theorem Route.count_agrees {engine : Engine p f anchor offset}
    (path : Route engine target s x t y) (h : Covered f target s x)
    {cap : ℕ} (within : t.iteration ≤ cap)
    (g : Guards engine.errors target (cap-t.iteration) t (2*y)) :
    let result := ScalarRebase.run engine.scalar offset (cap-t.iteration) t
    (result.observed.1,result.observed.2.isSome) = outcome target cap :=
  (path.sound h).finish within g

/-- A posteriori audit of a proposed jump. The caller supplies upper
bounds on the actual affine path defects and on final delivery. Setting
e 0 = 0 only audits local error. A global walk needs the carried e 0. -/
theorem audit (path exact : ℕ → ℂ) (c output : ℂ) (e : ℕ → ℝ) (L : ℕ) (R : ℝ)
    (start : ‖path 0-exact 0‖ ≤ e 0)
    (step : ∀ i < L, exact (i+1) = exact i^2+c)
    (peak : ∀ i ≤ L, e i ≤ R)
    (bound : ∀ i < L, (2*‖path i‖+R)*e i + ‖path (i+1)-(path i^2+c)‖ ≤ e (i+1))
    (margin : ∀ i ≤ L, 0 < i → ‖path i‖+R ≤ 16)
    (charge : e L+‖output-path L‖ ≤ R) :
    ‖output-exact L‖ ≤ R ∧ ∀ i ≤ L, 0 < i → ‖exact i‖ ≤ 16 := by
  have each : ∀ i ≤ L, ‖path i-exact i‖ ≤ e i := by
    intro i
    induction i with
    | zero => exact fun _ => start
    | succ i ih =>
      intro hi
      have hin := ih (by omega)
      have sum : ‖path i+exact i‖ ≤ 2*‖path i‖+R := by
        have h := norm_sub_norm_le (exact i) (path i)
        rw [norm_sub_rev] at h
        linarith only [h,hin,peak i (by omega),norm_add_le (path i) (exact i)]
      rw [step i hi,show path (i+1)-(exact i^2+c) =
        (path i+exact i)*(path i-exact i)+(path (i+1)-(path i^2+c)) by ring]
      apply (norm_add_le _ _).trans
      rw [Complex.norm_mul]
      exact (add_le_add (mul_le_mul sum hin (norm_nonneg _) ((norm_nonneg _).trans sum))
        le_rfl).trans (bound i hi)
  constructor
  · have h := norm_add_le (output-path L) (path L-exact L)
    rw [sub_add_sub_cancel] at h
    linarith only [each L le_rfl,h,charge]
  intro i hi pos
  have h := norm_sub_norm_le (exact i) (path i)
  rw [norm_sub_rev] at h
  linarith only [h,each i hi,peak i hi,margin i hi pos]

end
end FractalSharkProofs.ReferenceOrbit.LAv3
