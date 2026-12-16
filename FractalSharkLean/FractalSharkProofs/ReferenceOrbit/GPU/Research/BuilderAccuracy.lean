module
public import FractalSharkProofs.ReferenceOrbit.LAv2ErrorTransfer
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RowAudit
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.FrontierBridge
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat
public import FractalSharkProofs.ReferenceOrbit.CpuArithmetic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! LA v2 uses prepared deltas, two stored coefficients and optional
rebasing. A residual is charged at every physical reference transition.
The final certificate concerns the target pixel, not a rounded input. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.BuilderAccuracy
open ScalarRebase LAv2Handoff
noncomputable section

-- Construct the numerical witness from the actual tree and the local
-- operations, rather than assuming already-correct endpoint coefficients.
def fromBuild {p : Prefix} {s : ScalarRebase.State p} {row : Row} (anchor dc : ℂ)
    (fits : s.cursor.val+row.length ≤ p.last)
    (build : LAv2Coefficients.Build (spanSample p s.cursor) row.tail row.stored)
    (twice : RoundedProduct 2 (p.sample s.cursor.castSucc))
    (sum : RoundedSum twice.value s.delta) (prep : RoundedProduct s.delta sum.value)
    (z : RoundedProduct prep.value row.stored.zCoeff)
    (c : RoundedProduct dc row.stored.cCoeff) (out : RoundedSum z.value c.value)
    (reset : RoundedSum (spanSample p s.cursor row.length) out.value)
    (accept : chebyshev prep.value < row.preparedThreshold) : Block s row anchor dc :=
  let cost := sum.bound twice.localError 0
  let estimated := 2 * p.sample s.cursor.castSucc + s.delta
  { fits := fits, prepared := prep.value, output := out.value, reconstructed := reset.value
    preparationError := prep.bound estimated 0 cost
    zCoeffError := build.bound.zError, cCoeffError := build.bound.cError
    evaluationError := out.bound z.localError c.localError
    reconstructionError := reset.localError
    preparation_le := prep.bound_le (zero_error s.delta)
      (sum.bound_le twice.error_le (zero_error s.delta))
    zCoeff_le := build.bound_le.1, cCoeff_le := build.bound_le.2
    evaluation_le := out.bound_le z.error_le c.error_le
    reconstruction_le := reset.error_le, prepared_lt := accept }

-- Native component rounding can feed the local complex operation budget
-- for either format, including subnormals. Prior operations must still
-- charge their own error. This is not a single rounding of a whole row.
theorem native {f : CpuArithmetic.Mantissa} {x y : ℂ}
    (re : f.round x.re = some y.re) (im : f.round x.im = some y.im) :
    norm1 (y-x) ≤ f.unit x.re/2 + f.unit x.im/2 :=
  add_le_add (CpuArithmetic.Mantissa.round_error re) (CpuArithmetic.Mantissa.round_error im)

-- Evaluate the residual of the ordered double-float operations. A bit
-- count alone cannot bound cancellation in the cross terms.
theorem paired (a b out : DoubleFloat.Pair) (h t u v w : ℚ) :
    |DoubleFloat.value out - DoubleFloat.value a * DoubleFloat.value b| ≤
    |t-(a.hi*b.hi-h)| + |u-(a.lo*b.lo+t)| + |v-(a.hi*b.lo+u)| +
    |w-(a.lo*b.hi+v)| + |DoubleFloat.value out-(h+w)| := by
  rw [DoubleFloat.product_error a b out h t u v w]
  apply (abs_add_le ..).trans
  refine add_le_add ?_ le_rfl
  apply (abs_add_le ..).trans
  refine add_le_add ?_ le_rfl
  apply (abs_add_le ..).trans
  refine add_le_add ?_ le_rfl
  exact abs_add_le ..

-- The AT error seeds the compressed polynomial transfer. Once the
-- endpoint enclosure is inside, the escape window certifies *all*
-- skipped returns. Scalar decisions retain their own measurement error.
theorem count {p : Prefix} {table : Table p} {m : LAv2AT.Model}
    (init : LAv2AT.Arithmetic m) (enabled : Bool) (cap : ℕ)
    (fallback : ℂ) (threshold radius : ℝ)
    (live : 0 < p.last) (align : table.boundary table.levels 0 = some ⟨0,live⟩)
    {t : Location table}
    (tr : Trace table m.anchor m.offset cap
      (LAv2AT.seed table live align (LAv2AT.initializePixel init.step init.measure init.decode
        enabled m.length cap m.offset fallback threshold radius)) t)
    {arith : Arithmetic} (b : ErrorBudget (p := p) arith m.anchor m.offset)
    {r budget : ℝ} (ok : LAv2ErrorTransfer.Checks m.target b.reference r
      (init.initialBound enabled cap fallback threshold radius) budget tr)
    (raw : t.level = 0) (within : t.state.iteration ≤ cap)
    (slack : ‖t.state.value‖ + LAv2ErrorTransfer.carry m.target b.reference r
      (init.initialBound enabled cap fallback threshold radius) tr ≤ 16)
    (tail : LAv3.Guards b m.target (cap-t.state.iteration) t.state
      (LAv2ErrorTransfer.carry m.target b.reference r
        (init.initialBound enabled cap fallback threshold radius) tr)) :
    let result := ScalarRebase.run arith m.offset (cap-t.state.iteration) t.state
    t.slot = t.state.cursor.val ∧
      (result.observed.1,result.observed.2.isSome) = LAv3.outcome m.target cap := by
  refine ⟨t.rawIndex raw,?_⟩
  have bound := (LAv2ErrorTransfer.trace_sound tr b.reference b.reference_le
    (by
      let z := LAv2AT.initializePixel init.step init.measure init.decode enabled m.length
        cap m.offset fallback threshold radius
      change norm1 (p.sample 0 + z.delta - orbit m.target z.iterations) ≤ _
      rw [p.origin, zero_add]
      exact init.initialBound_le enabled cap fallback threshold radius) ok).1
  have safe := LAv3.Window.safePrefix (LAv3.Window.inside
    ((Complex.norm_le_abs_re_add_abs_im _).trans bound) slack)
  have direct := Escape.direct_after_safe_prefix m.target t.state.iteration
    (cap-t.state.iteration) 0 (by intro i _ hi; rw [Nat.zero_add]; exact safe i hi)
  rw [Nat.add_sub_of_le within,Nat.zero_add] at direct
  unfold LAv3.outcome
  rw [direct]
  exact (LAv3.guards_tail tail bound).count_agrees

-- A row can be declined even after evaluating it. Its checkpoint stays
-- authoritative until an entire accepted row has cleared the margin.
theorem capped {c x : ℂ} {cap : ℕ} {e : ℝ} (near : ‖x-orbit c cap‖ ≤ e)
    (inside : ‖x‖+e ≤ 16) : LAv3.outcome c cap = (cap,false) := by
  have safe := LAv3.Window.safePrefix (LAv3.Window.inside near inside)
  have h := Escape.direct_after_safe_prefix c cap 0 0
    (by intro i _ hi; rw [Nat.zero_add]; exact safe i hi)
  simp only [Nat.add_zero,Nat.zero_add] at h
  simp [LAv3.outcome,h,direct]

-- After retaining the quadratic terms of two successive rows, charge
-- both the omitted polynomial and finite coefficient/evaluation error.
theorem corrected (r t : FrontierBridge.Row) (x y observed : ℂ) (err : ℝ)
    (localBound : ‖observed-(FrontierBridge.lin (FrontierBridge.compose r t) x y +
      FrontierBridge.quad (FrontierBridge.compose r t) x y)‖ ≤ err) :
    let u := FrontierBridge.lin r x y
    let q := FrontierBridge.quad r x y
    ‖observed-(FrontierBridge.lin t (u+q) y+FrontierBridge.quad t (u+q) y)‖ ≤
      err + ‖q‖*(2*‖t.xx‖*‖u‖+‖t.xx‖*‖q‖+‖t.xy‖*‖y‖) := by
  dsimp only
  simp only [← dist_eq_norm]
  apply (dist_triangle _ (FrontierBridge.lin (FrontierBridge.compose r t) x y +
    FrontierBridge.quad (FrontierBridge.compose r t) x y) _).trans
  simp only [dist_eq_norm]
  refine add_le_add localBound ?_
  rw [norm_sub_rev, FrontierBridge.omitted, norm_mul]
  apply mul_le_mul_of_nonneg_left _ (norm_nonneg _)
  apply (norm_add_le ..).trans
  refine add_le_add ((norm_add_le ..).trans ?_) ?_
  all_goals simp only [norm_mul,Complex.norm_ofNat]; exact le_rfl

end

-- The first ambiguous or unexamined comparison is a hard boundary.
-- A short diagnostic horizon is distinct from the requested pixel cap.
inductive Verdict where
  | escaped (count : ℕ)
  | capped
  | unresolved
  deriving BEq, Repr

def classify (cap stop n clear : ℕ) : Verdict :=
  if clear ≠ stop ∨ stop > cap ∨ n > stop then .unresolved
  else if n < stop then .escaped n
  else if stop = cap then .capped else .unresolved

theorem fullCap (cap stop n clear : ℕ) :
    classify cap stop n clear = .capped ↔ clear = stop ∧ n = stop ∧ stop = cap := by
  unfold classify
  split_ifs <;> simp_all <;> omega

theorem firstEscape (cap stop n clear i : ℕ) :
    classify cap stop n clear = .escaped i ↔
      clear = stop ∧ n < stop ∧ stop ≤ cap ∧ i = n := by
  unfold classify
  split_ifs <;> simp_all <;> omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.BuilderAccuracy
