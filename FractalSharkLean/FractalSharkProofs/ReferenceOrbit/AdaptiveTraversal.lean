module
public import FractalSharkProofs.ReferenceOrbit.AdaptiveExecution
public import FractalSharkProofs.ReferenceOrbit.PeriodExecution

/-! A reusable bound on each physical iteration and raw cursor. Stage changes
keep this index. A reset can revisit a row with a different incoming error. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.AdaptiveBudget
open LAv2Handoff ScalarRebase FullIteration
noncomputable section
variable {p : Prefix} {anchor target dc : ℂ} {f : Precision} {cap : ℕ}
  (ref : GPU.Residual p anchor) (r : Pipeline.Recipe p) (op : Pipeline.Ops)

/-- Fixed table fields must work for *every* visit in the domain. The
envelope and local arithmetic bounds are proof data, not extra device fields. -/
structure Box where
  P : ℝ
  C : ℝ
  R : ℝ
  entry : ℝ
  charge : ℝ
  fee : ℝ
  hp : 0 < P
  hc : 0 < C
  hr : 0 < R

variable {s : ScalarRebase.State p} {row : Row}
def admissible (target : ℂ) (d : Box) (x y : ℝ) (b : Block s row anchor dc)
    (reset : Bool) : Prop :=
  let w := data (s := s) (row := row) (dc := dc) ref target d.P d.C d.R d.entry d.charge
  let lim := chosen w x y d.fee
  ‖s.value‖ ≤ d.entry ∧ y ≤ d.R ∧
  b.preparationError ≤ d.fee ∧
  b.endpointError + (if reset then b.reconstructionError else 0) ≤ d.charge ∧
  (∀ k ≤ row.length, ‖idealValue (spanSample p s.cursor) s.delta dc k‖ + y ≤ 16) ∧
  floorCost w.maximum x < y ∧ row.preparedThreshold ≤ lim.prepared ∧
  row.offsetThreshold ≤ lim.offset

theorem transfer (d : Box) {x y : ℝ} (b : Block s row anchor dc) (reset : Bool)
    (next : reset = false → s.cursor.val+row.length < p.last)
    (start : Covered f target s x) (off : chebyshev dc < row.offsetThreshold)
    (h : admissible ref target d x y b reset) :
    Covered f target (b.commit reset next) y := by
  obtain ⟨he,domain,cost,charge,margin,room,hp,hc⟩ := h
  let w := data (s := s) (row := row) (dc := dc) ref target d.P d.C d.R d.entry d.charge
  have out := accepted_block ref b reset next start he d.hp d.hc d.hr domain cost charge
    margin off room hp hc
  have hc' := contract b ref (target := target) reset next d.hp d.hc d.hr he charge
  have entry : idealValue (spanSample p s.cursor) s.delta dc 0 = s.value := by
    rw [idealValue,spanSample,dite_eq_left (by have := s.cursor.isLt; omega)]
    rfl
  have hin := start.bound
  rw [← entry] at hin
  let m := shift w.maximum x w.P w.C y
  obtain ⟨a,b'⟩ := gate b (P := w.P) (C := w.C) (j := m) (k := m) cost
    ⟨b.prepared_lt.trans_le hp,lt_min (off.trans_le hc) (off.trans_le hc)⟩
  have bound := (corner w.maximum (maximum_valid w d.hr) (le_refl x)
    (norm_nonneg _) (norm_nonneg _) a b').trans ((optimal w.maximum room m).mp le_rfl)
  exact ⟨out.safe,out.bound.trans (w.sound hc' hin bound domain).2.2⟩

/-- All obligations use the specified evaluator, with no free choice of the
observed coefficients or output. Rejected rows have no numerical premise. -/
def Uniform (target dc : ℂ) (cap : ℕ) (box : ℕ → ℕ → Box)
    (budget : ScalarRebase.State p → ℝ) : Prop :=
  ∀ (loc : Location r.table), Pipeline.Active r dc cap loc → 0 < loc.level →
    loc.state.iteration < cap → chebyshev dc < r.gate loc.level →
    let u := r.entry loc.level loc.slot
    loc.state.iteration + u.length ≤ cap → chebyshev dc < u.offsetThreshold →
    ∀ (fits : loc.state.cursor.val + u.length ≤ p.last)
      (prep : chebyshev (r.prepare loc.state) < u.preparedThreshold),
    let b := Pipeline.observe r anchor dc op loc.state u fits prep
    let reset := decide (chebyshev b.reconstructed < chebyshev b.output ∨
      r.table.macroCount loc.level ≤ loc.slot+1)
    ∀ next, admissible ref target (box loc.level loc.slot) (budget loc.state)
      (budget (b.commit reset next)) b reset

variable {box : ℕ → ℕ → Box} {budget : ScalarRebase.State p → ℝ}

theorem traversal (live : 0 < p.last) (seed : Seed target cap)
    (entry : seed.error ≤ budget (start live seed).state)
    (all : Uniform ref r op target dc cap box budget) :
    let endpt := (handoff ref dc r live op seed).1.state
    Covered f target endpt (budget endpt) := by
  let first := LAv2AT.seed r.table live (r.generated.origin_boundary live le_rfl) seed.value
  let I := fun l : Location r.table => Covered f target l.state (budget l.state)
  have initial : I first := ⟨seed.safe,
    (Complex.norm_le_abs_re_add_abs_im _).trans ((start live seed).close.trans entry)⟩
  have keep : ∀ l h pos left, I l → I (Pipeline.next r anchor dc cap op l h pos left).1 := by
    intro l h pos left ok
    rw [Pipeline.next]
    split
    next stage =>
      dsimp only
      split
      next allowed =>
        unfold Pipeline.accept
        dsimp only [I]
        exact transfer ref _ _ _ _ ok allowed.2.1
          (all l h pos left stage (by omega) allowed.2.1 _ _ _)
      next => exact ok
    next => exact ok
  exact invariant r anchor dc cap op first seed.fuel I keep (cap+r.height) first
    (.nil first) ⟨le_rfl,seed.fuel,.inl rfl⟩ (Nat.add_le_add_right (Nat.sub_le _ _) _) initial

/-- No list of accepted rows, precomputed final state or TraceMargins input. -/
theorem render (live : 0 < p.last) (seed : Seed target cap) (a : Arithmetic) (precision : Precision)
    (entry : seed.error ≤ budget (start live seed).state)
    (all : Uniform ref r op target dc cap box budget) :
    let z := (handoff ref dc r live op seed).1.state
    Guards (scalarBudget ref a dc) target (cap-z.iteration) z (2*budget z) →
    FullIteration.observe (ScalarRebase.run a dc (cap-z.iteration) z) = outcome target cap := by
  intro z tail
  exact complete ref (traversal ref r op (f := precision) live seed entry all)
    (Pipeline.fuel (handoff ref dc r live op seed).2.val seed.fuel).1 tail

end
end FractalSharkProofs.ReferenceOrbit.LAv3.AdaptiveBudget
