module
public import FractalSharkProofs.ReferenceOrbit.GPU.CertifiedReference
public import FractalSharkProofs.ReferenceOrbit.LAv3NativePipeline

/-! One invariant at every handoff. No source of reference samples is
privileged and the two LA tables need not make the same decisions. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.FullIteration
open ScalarRebase LAv2Handoff LAv3 GPU
noncomputable section
variable {p : Prefix} {anchor dc target : ℂ} {limit : ℕ} {a : Arithmetic}

structure Seed (target : ℂ) (limit : ℕ) where
  value : LAv2AT.Result
  error : ℝ
  fuel : value.iterations ≤ limit
  state : norm1 (value.delta - orbit target value.iterations) ≤ error
  safe : ∀ k, 0 < k → k ≤ value.iterations → Complex.normSq (orbit target k) ≤ 256

/-- No AT does not require a fictitious nonzero coefficient. -/
def fresh (target : ℂ) (limit : ℕ) : Seed target limit :=
  ⟨⟨0,0⟩,0,Nat.zero_le _,by simp [orbit,norm1_zero], fun _ h t => (h.not_ge t).elim⟩

/-- Tie the AT build to the actual delivered row, including composite
coefficients. Use the same reference residuals for AT, LA and scalar. -/
def transform (ref : Residual p anchor) (live : 0 < p.last) (target dc : ℂ) (row : Row)
    (fits : row.length ≤ p.last) (nz : row.stored.zCoeff ≠ 0)
    (build : LAv2Coefficients.Build (spanSample p ⟨0,live⟩) row.tail row.stored) :
    LAv2AT.Model where
  sample := spanSample p ⟨0,live⟩
  anchor := anchor
  target := target
  offset := dc
  stored := row.stored
  tail := row.tail
  build := build
  nonzero := nz
  origin := by simpa [spanSample] using p.origin
  referenceBudget := spanBudget ⟨0,live⟩ ref.bound
  reference_le := by
    intro k hk
    have h : k < p.last := hk.trans_le fits
    simpa [referenceResidual,spanSample,spanBudget,Prefix.residual,h,h.le] using
      ref.valid ⟨k,h⟩

def plainSeed {m : LAv2AT.Model} (op : LAv2AT.Arithmetic m)
    (enabled : Bool) (cap : ℕ) (gate radius : ℝ)
    (checked : ATEscape.InitialMargins op enabled cap gate radius) : Seed m.target cap :=
  ⟨LAv2AT.initializePixel op.step op.measure op.decode enabled m.length cap m.offset 0 gate radius,
    op.initialBound enabled cap 0 gate radius,LAv2AT.initialize_iterations_le _ _ _ _ _ _ _ _ _ _,
    op.initialBound_le _ _ _ _ _,ATEscape.initial_safe _ _ _ _ _ _ checked⟩

def accelerated {m : LAv2AT.Model} (op : LAv2AT.Arithmetic m)
    (enabled : Bool) (cap : ℕ) (gate radius : ℝ)
    (checked : ATEscape.InitialMargins op enabled cap gate radius)
    (same : ℂ → ℂ → Bool) (sound : ∀ x y, same x y = true → x=y) : Seed m.target cap := by
  let base := plainSeed op enabled cap gate radius checked
  refine ⟨Online.startPixel op.step op.measure op.decode enabled m.length cap m.offset 0 gate radius same,
    base.error,?_,?_,?_⟩
  · rw [Online.initialize_eq _ _ _ _ _ _ _ _ _ _ same sound]; exact base.fuel
  · rw [Online.initialize_eq _ _ _ _ _ _ _ _ _ _ same sound]; exact base.state
  · rw [Online.initialize_eq _ _ _ _ _ _ _ _ _ _ same sound]; exact base.safe

structure Checkpoint (p : Prefix) (target : ℂ) (limit : ℕ) where
  state : ScalarRebase.State p
  error : ℝ
  fuel : state.iteration ≤ limit
  close : norm1 (state.value - orbit target state.iteration) ≤ error
  safe : ∀ k, 0 < k → k ≤ state.iteration → Complex.normSq (orbit target k) ≤ 256

def start (live : 0 < p.last) (seed : Seed target limit) : Checkpoint p target limit :=
  ⟨⟨seed.value.iterations,⟨0,live⟩,seed.value.delta⟩,seed.error,seed.fuel,by
    change norm1 (p.sample 0 + _ - _) ≤ _
    rw [p.origin,zero_add]; exact seed.state,seed.safe⟩

/-- Compute the actual descent. The caller supplies no sequence of
accepts, resets or rejections. The numerical obligations refer to that run. -/
def handoff (_ref : Residual p anchor) (dc : ℂ) (r : Pipeline.Recipe p)
    (live : 0 < p.last) (op : Pipeline.Ops) (seed : Seed target limit) :=
  Pipeline.traverse r anchor dc limit live op seed.value seed.fuel

def advance (ref : Residual p anchor) (x : Checkpoint p target limit)
    {tab : Table p} {u v : Location tab} (tr : LAv2Handoff.Trace tab anchor dc limit u v)
    (same : u.state = x.state)
    (margins : Escape.TraceMargins target ref.bound x.error tr) : Checkpoint p target limit := by
  have h : norm1 (u.state.value - orbit target u.state.iteration) ≤ x.error := same.symm ▸ x.close
  refine ⟨v.state,_,(Pipeline.fuel tr (by rw [same]; exact x.fuel)).1,
    tr.bound_le ref.bound ref.valid h,?_⟩
  intro i hi ht
  by_cases hs : i ≤ u.state.iteration
  · rw [same] at hs; exact x.safe i hi hs
  · exact (Escape.TraceMargins.safe ref.bound ref.valid h margins).prefix i (lt_of_not_ge hs) ht

def descends (ref : Residual p anchor) (dc : ℂ) (r : Pipeline.Recipe p)
    (live : 0 < p.last) (op : Pipeline.Ops) (seed : Seed target limit)
    (margins : Escape.TraceMargins target ref.bound seed.error
      (handoff ref dc r live op seed).2.val) : Checkpoint p target limit :=
  advance ref (start live seed) (handoff ref dc r live op seed).2.val rfl margins

/-- Realized update and reconstruction errors, independent of the answer
to the bailout test. A reference conversion is charged just once. -/
def scalarBudget (ref : Residual p anchor) (a : Arithmetic) (dc : ℂ) :
    ErrorBudget (p := p) a anchor dc :=
  ⟨ref.bound,
    fun s => norm1 (nextDelta a dc s - deltaStep (p.sample s.cursor.castSucc) s.delta dc),
    fun s => norm1 (evaluated a dc s - unrounded a dc s),ref.valid,fun _ => le_rfl,fun _ => le_rfl⟩

def observe (result : ScalarRebase.Result p) := (result.observed.1,result.observed.2.isSome)

variable (b : ErrorBudget (p := p) a anchor dc) (x : Checkpoint p target limit)

def checked := Guards b target (limit-x.state.iteration) x.state x.error

theorem finish (g : checked b x) :
    let out := ScalarRebase.run a dc (limit-x.state.iteration) x.state
    observe out = outcome target limit ∧
    out.error target ≤ b.runBound target (limit-x.state.iteration) x.state x.error := by
  refine ⟨?_,b.run_le _ _ _ x.close⟩
  have h := Escape.direct_after_safe_prefix target x.state.iteration (limit-x.state.iteration) 0
    (by intro k hk hk'; rw [Nat.zero_add]; exact x.safe k hk hk')
  rw [Nat.add_sub_of_le x.fuel,Nat.zero_add] at h
  rw [outcome,h]
  exact (guards_tail g x.close).count_agrees

variable (ref : Residual p anchor) (live : 0 < p.last)

theorem perturbation_pixel_correct (a : Arithmetic) (dc target : ℂ) (limit : ℕ)
    (g : checked (scalarBudget ref a dc) (start live (fresh target limit))) :
    observe (ScalarRebase.run a dc limit (⟨0,⟨0,live⟩,0⟩ : ScalarRebase.State p)) =
      outcome target limit :=
  (finish _ _ g).1

variable (r : Pipeline.Recipe p) (op : Pipeline.Ops) (seed : Seed target limit)
  (margins : Escape.TraceMargins target ref.bound seed.error (handoff ref dc r live op seed).2.val)

theorem lav2_pixel_correct (g : checked (scalarBudget ref a dc)
    (descends ref dc r live op seed margins)) :
    let s := (handoff ref dc r live op seed).1.state
    observe (ScalarRebase.run a dc (limit-s.iteration) s) = outcome target limit :=
  (finish _ _ g).1

theorem lav3_pixel_correct (w : ScalarScreen.Inputs p a dc)
    (g : checked (scalarBudget ref a dc) (descends ref dc r live op seed margins)) :
    let s := (handoff ref dc r live op seed).1.state
    let out := FastTail.loop (ScalarScreen.policy w) (limit-s.iteration) s
    observe out = outcome target limit ∧
    out.error target ≤ (scalarBudget ref a dc).runBound target (limit-s.iteration) s
      ((handoff ref dc r live op seed).2.val.bound target ref.bound seed.error) := by
  dsimp only
  rw [ScalarScreen.same_tail]
  exact finish _ _ g

end
end FractalSharkProofs.ReferenceOrbit.FullIteration
