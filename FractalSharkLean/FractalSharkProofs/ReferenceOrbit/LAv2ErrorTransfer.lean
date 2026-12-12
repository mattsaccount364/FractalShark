module

public import FractalSharkProofs.ReferenceOrbit.LAv2Omission
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Compact transfer of an absolute state error over a bounded input interval. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv2ErrorTransfer
open LAv2Handoff LAv2Acceptance ScalarRebase

structure Quad (α : Type) where
  c : α
  a : α
  b : α

namespace Quad
variable {α : Type} [Semiring α]

def identity : Quad α := ⟨0, 1, 0⟩
def eval (p : Quad α) (x : α) := p.c + (p.a + p.b * x) * x

/-- Apply q after p. Only the square of the variable part needs compression. -/
def thenApply (p q : Quad α) (r : α) : Quad α :=
  let slope := q.a + 2 * q.b * p.c
  ⟨q.eval p.c, slope * p.a, slope * p.b + q.b * (p.a + p.b * r) ^ 2⟩

def join [Max α] (p q : Quad α) : Quad α :=
  ⟨max p.c q.c, max p.a q.a, max p.b q.b⟩

def Valid (p : Quad ℝ) := 0 ≤ p.c ∧ 0 ≤ p.a ∧ 0 ≤ p.b

variable {p q : Quad ℝ} {x y r : ℝ}

theorem valid_comp (hp : p.Valid) (hq : q.Valid) (r : ℝ) : (p.thenApply q r).Valid := by
  obtain ⟨_, _, _⟩ := hp
  obtain ⟨_, _, _⟩ := hq
  simp only [Valid, thenApply, eval]
  exact ⟨by positivity, by positivity, by positivity⟩

theorem monotone (hp : p.Valid) (hx : 0 ≤ x) (h : x ≤ y) : p.eval x ≤ p.eval y := by
  obtain ⟨_, ha, hb⟩ := hp
  unfold eval
  exact add_le_add le_rfl (mul_le_mul (add_le_add le_rfl (mul_le_mul_of_nonneg_left h hb))
    h hx (add_nonneg ha (mul_nonneg hb (hx.trans h))))

theorem compose_le (hp : p.Valid) (hq : q.Valid) (hx : 0 ≤ x) (hr : x ≤ r) :
    q.eval (p.eval x) ≤ (p.thenApply q r).eval x := by
  have h := pow_le_pow_left₀ (add_nonneg hp.2.1 (mul_nonneg hp.2.2 hx))
    (add_le_add le_rfl (mul_le_mul_of_nonneg_left hr hp.2.2)) 2
  have h' := mul_le_mul_of_nonneg_left h (mul_nonneg hq.2.2 (sq_nonneg x))
  simp only [thenApply, eval]
  linarith only [h']

theorem domain (hp : p.Valid) (hx : 0 ≤ x) (hr : x ≤ r) (h : p.eval r ≤ y) :
    p.eval x ≤ y := (monotone hp hx hr).trans h

theorem tight (p q : Quad ℝ) (r : ℝ) :
    (p.thenApply q r).eval 0 = q.eval (p.eval 0) ∧
    (p.thenApply q r).eval r = q.eval (p.eval r) := by
  simp only [thenApply, eval]
  constructor <;> ring

theorem join_le (p q : Quad ℝ) (hx : 0 ≤ x) :
    p.eval x ≤ (p.join q).eval x ∧ q.eval x ≤ (p.join q).eval x := by
  unfold eval join
  exact ⟨add_le_add (le_max_left _ _) (mul_le_mul_of_nonneg_right
    (add_le_add (le_max_left _ _) (mul_le_mul_of_nonneg_right (le_max_left _ _) hx)) hx),
    add_le_add (le_max_right _ _) (mul_le_mul_of_nonneg_right
    (add_le_add (le_max_right _ _) (mul_le_mul_of_nonneg_right (le_max_right _ _) hx)) hx)⟩
end Quad

/-- A sequence of scalar updates, including an optional affine endpoint charge. -/
noncomputable def transfer (step : ℕ → Quad ℝ) (r : ℝ) : ℕ → Quad ℝ
  | 0 => .identity
  | k + 1 => (transfer step r k).thenApply (step k) r

noncomputable def replay (step : ℕ → Quad ℝ) (x : ℝ) : ℕ → ℝ
  | 0 => x
  | k + 1 => (step k).eval (replay step x k)

theorem transfer_tight (step : ℕ → Quad ℝ) (r : ℝ) (k : ℕ) :
    (transfer step r k).eval 0 = replay step 0 k ∧ (transfer step r k).eval r = replay step r k := by
  induction k with
  | zero => simp [transfer, Quad.eval, Quad.identity, replay]
  | succ k ih =>
    rw [transfer, replay, replay, (Quad.tight _ _ _).1, (Quad.tight _ _ _).2, ih.1, ih.2]
    exact ⟨rfl, rfl⟩

theorem transfer_bound (step : ℕ → Quad ℝ) {x r : ℝ} (hx : 0 ≤ x) (hr : x ≤ r)
    (hs : ∀ i, (step i).Valid) (k : ℕ) :
    (transfer step r k).Valid ∧ 0 ≤ replay step x k ∧ replay step x k ≤ (transfer step r k).eval x := by
  induction k with
  | zero => simp [transfer, replay, Quad.identity, Quad.Valid, Quad.eval, hx]
  | succ k ih =>
    rw [transfer, replay]
    obtain ⟨hc, ha, hb⟩ := hs k
    have hn := ih.2.1
    exact ⟨Quad.valid_comp ih.1 (hs k) r, by unfold Quad.eval; positivity,
      (Quad.monotone (hs k) hn ih.2.2).trans (Quad.compose_le ih.1 (hs k) hx hr)⟩

noncomputable def peak (step : ℕ → Quad ℝ) (r : ℝ) : ℕ → Quad ℝ
  | 0 => .identity
  | k + 1 => (peak step r k).join (transfer step r (k + 1))

theorem peak_le (step : ℕ → Quad ℝ) (r : ℝ) {x : ℝ} (hx : 0 ≤ x) {k n : ℕ} (hk : k ≤ n) :
    (transfer step r k).eval x ≤ (peak step r n).eval x := by
  induction n with
  | zero => rw [Nat.eq_zero_of_le_zero hk]; exact le_rfl
  | succ n ih =>
    rw [peak]
    rcases Nat.eq_or_lt_of_le hk with he | hl
    · subst k; exact (Quad.join_le _ _ hx).2
    · exact (ih (Nat.le_of_lt_succ hl)).trans (Quad.join_le _ _ hx).1

/-- The first factor follows from w² = Z² + Prepare. Subsequent factors
use the affine prefix caps, including all internal composite junctions. -/
noncomputable def magnitude (z : ℕ → ℂ) (p c : ℝ) : ℕ → ℝ
  | 0 => Real.sqrt (2 * (norm1 (z 0) ^ 2 + p))
  | k + 1 => norm1 (z (k + 1)) + deltaCap z p c k

theorem magnitude_le (z : ℕ → ℂ) (d u : ℂ) {p c : ℝ}
    (hp : norm1 (prepare (z 0) d) ≤ p) (hc : norm1 u ≤ c) (k : ℕ) :
    norm1 (idealValue z d u k) ≤ magnitude z p c k := by
  cases k with
  | succ k => exact (norm1_add_le _ _).trans (add_le_add le_rfl (linearDelta_le z d u k hp hc))
  | zero =>
    let w := z 0 + d
    have he : w ^ 2 = z 0 ^ 2 + prepare (z 0) d := by unfold w prepare; ring
    have h : ‖w‖ ^ 2 ≤ norm1 (z 0) ^ 2 + p := calc
      _ = ‖w ^ 2‖ := (Complex.norm_pow _ _).symm
      _ ≤ ‖z 0 ^ 2‖ + ‖prepare (z 0) d‖ := by rw [he]; exact norm_add_le _ _
      _ ≤ _ := by
        rw [Complex.norm_pow]
        exact add_le_add (pow_le_pow_left₀ (norm_nonneg _) (Complex.norm_le_abs_re_add_abs_im _) 2)
          ((Complex.norm_le_abs_re_add_abs_im _).trans hp)
    change norm1 w ≤ Real.sqrt _
    apply Real.le_sqrt_of_sq_le
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply] at h
    unfold norm1 at *
    nlinarith only [h, sq_abs w.re, sq_abs w.im, sq_nonneg (|w.re| - |w.im|)]

noncomputable def update (z : ℕ → ℂ) (p c : ℝ) (res : ℕ → ℝ) (param : ℝ) (k : ℕ) : Quad ℝ :=
  let omitted := match k with
    | 0 => 0
    | j + 1 => deltaCap z p c j ^ 2
  ⟨param + (res k + omitted), 2 * magnitude z p c k, 1⟩

theorem omission_eq (z : ℕ → ℂ) (p c r : ℝ) (k : ℕ) :
    (transfer (update z p c (fun _ => 0) 0) r k).c = LAv2Omission.envelope z p c k := by
  have h := (transfer_tight (update z p c (fun _ => 0) 0) r k).1
  simp only [Quad.eval, mul_zero, add_zero] at h
  rw [h]
  clear h
  cases k with
  | zero => rfl
  | succ k =>
    induction k with
    | zero => simp [replay, update, Quad.eval]
    | succ k ih =>
      rw [replay, ih, LAv2Omission.envelope_succ]
      simp only [update, magnitude, Quad.eval, LAv2Omission.envelopeStep]
      ring

/-- The constant coefficient inherits the local selector's quadratic
scaling. Incoming amplification is evaluated separately at the scaled gates. -/
theorem scaled_constant (z : ℕ → ℂ) {p c scale : ℝ} (hp : 0 ≤ p) (hc : 0 ≤ c)
    (hs : 0 ≤ scale) (h1 : scale ≤ 1) (r : ℝ) (k : ℕ) :
    (transfer (update z (scale * p) (scale * c) (fun _ => 0) 0) r k).c ≤
      scale ^ 2 * LAv2Omission.envelope z p c k := by
  rw [omission_eq]
  cases k with
  | zero => simp
  | succ k =>
    induction k with
    | zero => simp
    | succ k ih =>
      have hd : 0 ≤ deltaCap z p c k :=
        add_nonneg (mul_nonneg (norm1_nonneg _) hp) (mul_nonneg (norm1_nonneg _) hc)
      have he := LAv2Omission.envelope_nonneg z hp hc (k + 1)
      have he' := LAv2Omission.envelope_nonneg z (mul_nonneg hs hp) (mul_nonneg hs hc) (k + 1)
      have hz := norm1_nonneg (z (k + 1))
      have hbase := ih.trans (mul_le_of_le_one_left he (pow_le_one₀ hs h1))
      have hcap : deltaCap z (scale * p) (scale * c) k = scale * deltaCap z p c k := by
        unfold deltaCap
        ring
      rw [LAv2Omission.envelope_succ, LAv2Omission.envelope_succ, hcap]
      have hf := add_le_add (mul_le_mul_of_nonneg_left
        (add_le_add (le_refl (norm1 (z (k + 1)))) (mul_le_of_le_one_left hd h1)) zero_le_two) hbase
      have hmul := mul_le_mul hf ih he' (by positivity)
      unfold LAv2Omission.envelopeStep
      linarith only [hmul]

theorem block_transfer (z : ℕ → ℂ) (anchor d u target : ℂ) (res : ℕ → ℝ)
    {p c x r : ℝ} (hp : norm1 (prepare (z 0) d) ≤ p) (hc : norm1 u ≤ c)
    (href : ∀ i, 0 ≤ res i) (hx : 0 ≤ x) (hr : x ≤ r) (k : ℕ) :
    blockBound z anchor d u target res p c x k ≤
      (transfer (update z p c res (norm1 (anchor + u - target))) r k).eval x := by
  let step := update z p c res (norm1 (anchor + u - target))
  have hs (i : ℕ) : (step i).Valid := by
    have hm := (norm1_nonneg _).trans (magnitude_le z d u hp hc i)
    have hparam := norm1_nonneg (anchor + u - target)
    have hn := href i
    simp only [step, update, Quad.Valid]
    cases i <;> exact ⟨by positivity, by positivity, by positivity⟩
  apply le_trans _ (transfer_bound step hx hr hs k).2.2
  induction k with
  | zero => exact le_rfl
  | succ k ih =>
    let v := idealValue z d u k
    let prev := blockBound z anchor d u target res p c x k
    have hprev : 0 ≤ prev := by
      unfold prev
      clear ih
      induction k with
      | zero => exact hx
      | succ j hj =>
        have hn := href j
        have hm := norm1_nonneg (idealValue z d u j)
        have ht := norm1_nonneg (anchor + u - target)
        simp only [blockBound]
        cases j <;> positivity
    have hm := magnitude_le z d u hp hc k
    have hf : 2 * norm1 v + prev ≤ 2 * magnitude z p c k + replay step x k :=
      add_le_add (mul_le_mul_of_nonneg_left hm zero_le_two) ih
    have hmul := mul_le_mul hf ih hprev ((add_nonneg (mul_nonneg zero_le_two (norm1_nonneg v)) hprev).trans hf)
    simp only [blockBound, replay]
    simp only [step, update, Quad.eval, one_mul] at *
    unfold v prev at hmul
    cases k <;> dsimp only at * <;> linarith only [hmul]

/-- One pair of compressed polynomials per accepted jump. The peak also
covers the committed state, which can include a reconstruction charge. -/
structure Summary where
  endpoint : Quad ℝ
  maximum : Quad ℝ

variable {p : Prefix} {table : Table p} {anchor offset target : ℂ} {limit : ℕ}
  {s t : Location table}

noncomputable def summarize (step : Transition table anchor offset limit s t)
    (target : ℂ) (ref : Fin p.last → ℝ) (r : ℝ) : Summary :=
  match step with
  | .skipStage .. | .fallback .. => ⟨.identity, .identity⟩
  | .accepted row b _ _ _ _ _ _ _ reset _ _ _ _ =>
    let pc := 2 * row.preparedThreshold + b.preparationError
    let cc := 2 * min (table.stageThreshold s.level) row.offsetThreshold
    let f := update (spanSample p s.state.cursor) pc cc (spanBudget s.state.cursor ref)
      (norm1 (anchor + offset - target))
    let endMap := transfer f r row.length
    let charged := { endMap with c := endMap.c + b.cappedEndpointError pc cc +
      (if reset then b.reconstructionError else 0) }
    ⟨charged, (peak f r row.length).join charged⟩

def CloseStep (step : Transition table anchor offset limit s t) (target : ℂ) (budget : ℝ) : Prop :=
  match step with
  | .skipStage .. | .fallback .. => True
  | .accepted row _ .. => ∀ k, k ≤ row.length →
    norm1 (idealValue (spanSample p s.state.cursor) s.state.delta offset k -
      orbit target (s.state.iteration + k)) ≤ budget

theorem step_sound (step : Transition table anchor offset limit s t) (ref : Fin p.last → ℝ)
    (href : ∀ i, norm1 (p.residual anchor i) ≤ ref i) {x r : ℝ}
    (hin : norm1 (s.state.value - orbit target s.state.iteration) ≤ x) (hr : x ≤ r) :
    norm1 (t.state.value - orbit target t.state.iteration) ≤ (summarize step target ref r).endpoint.eval x ∧
    (summarize step target ref r).endpoint.eval x ≤ (summarize step target ref r).maximum.eval x ∧
    CloseStep step target ((summarize step target ref r).maximum.eval x) := by
  have hx := (norm1_nonneg _).trans hin
  cases step with
  | skipStage _ _ _ heq | fallback _ _ _ _ _ _ _ heq =>
    simp [summarize, CloseStep, heq, Quad.eval, Quad.identity, hin]
  | accepted row b _ _ _ _ hg ho _ reset _ _ readable commit =>
    let pc := 2 * row.preparedThreshold + b.preparationError
    let cc := 2 * min (table.stageThreshold s.level) row.offsetThreshold
    let z := spanSample p s.state.cursor
    let f := update z pc cc (spanBudget s.state.cursor ref) (norm1 (anchor + offset - target))
    have hc : norm1 offset ≤ cc := (norm1_le_twice_chebyshev _).trans
      (mul_le_mul_of_nonneg_left (lt_min hg ho).le zero_le_two)
    have hn (i : ℕ) : 0 ≤ spanBudget s.state.cursor ref i := by
      unfold spanBudget
      split
      · exact (norm1_nonneg _).trans (href _)
      · exact le_rfl
    have hmid (k : ℕ) (hk : k ≤ row.length) :
        norm1 (idealValue z s.state.delta offset k - orbit target (s.state.iteration + k)) ≤
          (transfer f r k).eval x :=
      (b.intermediate_le_of_caps ref href b.prepared_le hc hin hk).trans
        (block_transfer z anchor s.state.delta offset target _ b.prepared_le hc hn hx hr k)
    simp only [summarize, CloseStep]
    refine ⟨?_, (Quad.join_le _ _ hx).2, fun k hk =>
      (hmid k hk).trans ((peak_le f r hx hk).trans (Quad.join_le _ _ hx).1)⟩
    rw [commit]
    apply (b.commit_le_of_intermediate reset readable (hmid row.length le_rfl)).trans
    have hend := b.endpointError_le_of_caps b.prepared_le hc
    change (transfer f r row.length).eval x + b.endpointError + _ ≤ _
    simp only [Quad.eval, f, z, pc, cc] at *
    linarith only [hend]

noncomputable def carry (target : ℂ) (ref : Fin p.last → ℝ) (r x : ℝ) :
    {u v : Location table} → Trace table anchor offset limit u v → ℝ
  | _, _, .nil _ => x
  | _, _, .snoc tr step => (summarize step target ref r).endpoint.eval (carry target ref r x tr)

def Checks (target : ℂ) (ref : Fin p.last → ℝ) (r x budget : ℝ) :
    {u v : Location table} → Trace table anchor offset limit u v → Prop
  | _, _, .nil _ => x ≤ budget
  | _, _, .snoc tr step =>
    Checks target ref r x budget tr ∧ carry target ref r x tr ≤ r ∧
    (summarize step target ref r).maximum.eval (carry target ref r x tr) ≤ budget

def CloseTrace (target : ℂ) (budget : ℝ) :
    {u v : Location table} → Trace table anchor offset limit u v → Prop
  | _, _, .nil u => norm1 (u.state.value - orbit target u.state.iteration) ≤ budget
  | _, v, .snoc tr step => CloseTrace target budget tr ∧ CloseStep step target budget ∧
    norm1 (v.state.value - orbit target v.state.iteration) ≤ budget

theorem trace_sound (tr : Trace table anchor offset limit s t) (ref : Fin p.last → ℝ)
    (href : ∀ i, norm1 (p.residual anchor i) ≤ ref i) {x r budget : ℝ}
    (hin : norm1 (s.state.value - orbit target s.state.iteration) ≤ x)
    (ok : Checks target ref r x budget tr) :
    norm1 (t.state.value - orbit target t.state.iteration) ≤ carry target ref r x tr ∧
      CloseTrace target budget tr := by
  induction tr with
  | nil =>
    simp only [Checks, carry, CloseTrace] at ok ⊢
    exact ⟨hin, hin.trans ok⟩
  | snoc tr step ih =>
    simp only [Checks, carry, CloseTrace] at ok ⊢
    obtain ⟨hprev, hclose⟩ := ih ok.1
    obtain ⟨hend, hmax, hmid⟩ := step_sound step ref href hprev ok.2.1
    refine ⟨hend, hclose, ?_, hend.trans (hmax.trans ok.2.2)⟩
    have h := ok.2.2
    cases step with
    | skipStage | fallback => trivial
    | accepted => exact fun k hk => (hmid k hk).trans h

/-- Use one certified tolerance for every skipped bailout comparison. -/
def StepMargin (step : Transition table anchor offset limit s t) (budget : ℝ) : Prop :=
  match step with
  | .skipStage .. | .fallback .. => True
  | .accepted row _ .. =>
    ∀ k, 1 ≤ k → k ≤ row.length →
      ‖idealValue (spanSample p s.state.cursor) s.state.delta offset k‖ + budget ≤ 16

def Margins (budget : ℝ) :
    {u v : Location table} → Trace table anchor offset limit u v → Prop
  | _, _, .nil _ => True
  | _, _, .snoc tr step => Margins budget tr ∧ StepMargin step budget

theorem safe (tr : Trace table anchor offset limit s t) {budget : ℝ}
    (close : CloseTrace target budget tr) (hm : Margins budget tr) : Escape.TraceSafe target tr := by
  induction tr with
  | nil => trivial
  | @snoc mid last tr step ih =>
    simp only [CloseTrace, Margins] at close hm
    refine ⟨ih close.1 hm.1, ?_⟩
    intro n hlo hhi
    cases step with
    | skipStage _ _ _ eq | fallback _ _ _ _ _ _ _ eq => rw [eq] at hhi; omega
    | accepted row b _ _ _ _ _ _ _ reset _ _ readable eq =>
      have hend : last.state.iteration = mid.state.iteration + row.length := by
        rw [eq]
        unfold Block.commit
        split <;> rfl
      let k := n - mid.state.iteration
      have hk : k ≤ row.length := by unfold k; omega
      have hl : 1 ≤ k := by unfold k; omega
      rw [show n = mid.state.iteration + k by unfold k; omega]
      exact Escape.no_escape_of_enclosure
        ((Complex.norm_le_abs_re_add_abs_im _).trans (close.2.1 k hk)) (hm.2 k hl hk)

theorem scalar_handoff (tr : Trace table anchor offset limit s t) {arith : Arithmetic}
    (b : ErrorBudget (p := p) arith anchor offset) {x r budget : ℝ}
    (hin : norm1 (s.state.value - orbit target s.state.iteration) ≤ x)
    (ok : Checks target b.reference r x budget tr) (hscalar : t.level = 0) :
    t.slot = t.state.cursor.val ∧ (run arith offset (limit - t.state.iteration) t.state).error target ≤
      b.runBound target (limit - t.state.iteration) t.state (carry target b.reference r x tr) :=
  ⟨t.rawIndex hscalar, b.run_le _ _ _ (trace_sound tr b.reference b.reference_le hin ok).1⟩

end FractalSharkProofs.ReferenceOrbit.LAv2ErrorTransfer
