module

public import FractalSharkProofs.PerturbPrecision
public import FractalSharkProofs.ReferenceOrbit.ScalarRebase

/-! The two-precision viewport model. The exact comparison and the scalar
perturbation update use the same checked control-flow interpreter. -/

@[expose] public section

namespace FractalSharkProofs.PerturbPrecision

open DirectPrecision ReferenceOrbit.PrecisionEstimate

def squaredNorm (x y : Expr) := Expr.add (.sq x) (.sq y)

/-- Registers 4,5 receive the new coordinates before either old coordinate
is discarded. The direct comparison uses exact squared magnitude. -/
def directProgram (_cursor : ℕ) : Program :=
  .write 4 (.add (.sub (.sq (.reg 0)) (.sq (.reg 1))) (.reg 2)) <|
  .write 5 (.add (.mul (.lit 2) (.mul (.reg 0) (.reg 1))) (.reg 3)) <|
  .branch (.lit 256) (squaredNorm (.reg 4) (.reg 5)) .escape (.keep 0 4 5)

/-- The comparison program attempts the exact Cartesian Mandelbrot update and
tests its squared Euclidean norm before advancing the count. -/
theorem direct_attempt (bits : ℕ) (cx cy : ℚ) (s : State ℚ) :
    (directProgram s.cursor).run (points (.exact bits)) (registers s cx cy) =
      let x := s.x ^ 2 - s.y ^ 2 + cx
      let y := 2 * (s.x * s.y) + cy
      some (if 256 < x ^ 2 + y ^ 2 then .escape else .keep ⟨0,x,y⟩) := by
  by_cases h : 256 < (s.x ^ 2 - s.y ^ 2 + cx) ^ 2 + (2 * (s.x * s.y) + cy) ^ 2 <;>
    simp [directProgram, Program.run, Expr.eval, squaredNorm, registers, points, Arithmetic.scalar, h]

/-- The two rectangles passed to the checker come from the same pixel indices.
Subtracting the center exactly precedes the working-format conversion. -/
theorem offset_pixel (s : Screen) (x y : ℕ) :
    ({s with center := ⟨0,0⟩}.pixel x y) = ReturnMap.sub (s.pixel x y) s.center := by
  simp [Screen.pixel, Screen.pitch, Screen.spanY, ReturnMap.sub]

structure Reference where
  samples : Array Parameter
  stop : String
  /-- A work cutoff is not a natural end of the orbit. It must never force a rebase. -/
  complete : Bool

def maxComponent (z : Parameter) := max |z.x| |z.y|

/-- Generate once per reference format. The derivative shadow is used only
for choosing a prefix; its overflow disables that heuristic. The checker
is valid for any finite prefix beginning at zero. -/
def generate (screen : Screen) (f : Format) (cap steps : ℕ) (periodicity : Bool) : Reference := Id.run do
  let zero : Parameter := ⟨0,0⟩
  let some c := f.parameter screen.center | return ⟨#[zero],"reference_overflow",false⟩
  let mut samples := #[zero]
  let mut z := zero
  let mut derivative := some zero
  for _ in [:min cap steps] do
    let some next := f.step c z | return ⟨samples,"reference_overflow",false⟩
    samples := samples.push next
    if ReturnMap.normSq next > 256 then return ⟨samples,"escape",true⟩
    if periodicity then
      derivative := derivative.bind fun d =>
        f.parameter (ReturnMap.add (ReturnMap.two (ReturnMap.mul z d)) ⟨1,0⟩)
      if derivative.any (fun d => decide (maxComponent next < screen.spanY * maxComponent d)) then
        return ⟨samples,"near_return",true⟩
    z := next
  if cap ≤ steps then return ⟨samples,"cap",true⟩
  return ⟨samples,"work_limit",false⟩

structure Delivered where
  samples : Array (Option Parameter)
  stop : String
  complete : Bool

def Reference.deliver (ref : Reference) (f : Format) : Delivered :=
  ⟨ref.samples.map f.parameter, ref.stop, ref.complete⟩

/-- Evaluate d*(2R+d)+offset in working precision. Temporaries 4,5 hold
2R+d, 6,7 the next delta, 8,9 the reconstructed position, and 10 its
rounded squared norm. Bailout precedes either rebase decision. -/
def Delivered.program (ref : Delivered) (rebase : Bool) (cursor : ℕ) : Program := Id.run do
  let some first := ref.samples[cursor]? | return .exhausted ref.stop
  let some second := ref.samples[cursor+1]? |
    return .exhausted (if ref.complete then "prefix_exhausted" else ref.stop)
  let some r := first | return .exhausted "storage_overflow"
  let some s := second | return .exhausted "storage_overflow"
  let keep := Program.keep (cursor+1) 6 7
  let reset := Program.keep 0 8 9
  let commit := if !rebase then keep
    else if ref.complete && cursor+2 == ref.samples.size then reset
    else .branch (.reg 10) (squaredNorm (.reg 6) (.reg 7)) reset keep
  return .write 4 (.add (.mul (.lit 2) (.lit r.x)) (.reg 0)) <|
    .write 5 (.add (.mul (.lit 2) (.lit r.y)) (.reg 1)) <|
    .write 6 (.add (.sub (.mul (.reg 0) (.reg 4)) (.mul (.reg 1) (.reg 5))) (.reg 2)) <|
    .write 7 (.add (.add (.mul (.reg 0) (.reg 5)) (.mul (.reg 1) (.reg 4))) (.reg 3)) <|
    .write 8 (.add (.lit s.x) (.reg 6)) <|
    .write 9 (.add (.lit s.y) (.reg 7)) <|
    .write 10 (squaredNorm (.reg 8) (.reg 9)) <|
    .branch (.lit 256) (.reg 10) .escape commit

/-- Before scalar roundoff, perturbing the delivered reference has an error
proportional to the working delta. This includes both the generation error
and the conversion error. -/
theorem delivery_error (generated stored exactRef delta offset : ℂ) :
    ‖ReferenceOrbit.ScalarRebase.deltaStep stored delta offset -
      ReferenceOrbit.ScalarRebase.deltaStep exactRef delta offset‖ ≤
    2 * ‖delta‖ * (‖stored - generated‖ + ‖generated - exactRef‖) := by
  have h : ReferenceOrbit.ScalarRebase.deltaStep stored delta offset -
      ReferenceOrbit.ScalarRebase.deltaStep exactRef delta offset = 2 * delta * (stored - exactRef) := by
    unfold ReferenceOrbit.ScalarRebase.deltaStep
    ring
  rw [h, Complex.norm_mul, Complex.norm_mul, Complex.norm_ofNat]
  exact mul_le_mul_of_nonneg_left (norm_sub_le_norm_sub_add_norm_sub _ _ _) (by positivity)

def checkTile (m : Arithmetic) (program : ℕ → Program) (b : Region) (cap work : ℕ) : Observation :=
  trace (boxes m) program b.x b.y cap (min cap work) 0 ⟨0,.point 0,.point 0⟩

/-- A successful enclosure of input conversion covers each rounded offset in
the rectangle. An uncertain comparison, overflow, or missing sample propagates
as an unresolved result, with the number of preceding accepted steps. -/
def checkPerturb (f : Format) (ref : Delivered) (rebase : Bool) (offset : Region)
    (cap work : ℕ) : Observation := Id.run do
  let m := Arithmetic.binary f
  let some x := m.enclose offset.x | return .stopped "offset_range" 0
  let some y := m.enclose offset.y | return .stopped "offset_range" 0
  return checkTile m (ref.program rebase) ⟨x,y⟩ cap work

/-- The result checked by the CSV classifier: the exact-direct and rounded
perturbation point programs produce the reported counts for every contained
pixel, including all reference-cursor resets along the path. -/
theorem tile_counts {f : Format} {ref : Delivered} {rebase : Bool} {bits cap work a b : ℕ}
    {tile offset : Region} {c dc : Parameter}
    (hc : tile.Contains c) (hd : offset.Contains dc)
    (ha : checkTile (.exact bits) directProgram tile cap work = .count a)
    (hb : checkPerturb f ref rebase offset cap work = .count b) :
    ∃ x y, f.checked dc.x = some x ∧ f.checked dc.y = some y ∧
      trace (points (.exact bits)) directProgram c.x c.y cap (min cap work) 0 ⟨0,0,0⟩ = .count a ∧
      trace (points (.binary f)) (ref.program rebase) x y cap (min cap work) 0 ⟨0,0,0⟩ = .count b := by
  cases hx : (Arithmetic.binary f).enclose offset.x with
  | none => simp [checkPerturb, hx] at hb
  | some ix =>
    cases hy : (Arithmetic.binary f).enclose offset.y with
    | none => simp [checkPerturb, hx, hy] at hb
    | some iy =>
      have cov {i : Interval} {q : ℚ} (h : i.Contains q) : Covers i q := by
        simpa [Covers, Interval.Contains] using h
      obtain ⟨x,hx',hx''⟩ := Arithmetic.enclose_sound (cov hd.1) hx
      obtain ⟨y,hy',hy''⟩ := Arithmetic.enclose_sound (cov hd.2) hy
      exact ⟨x,y,hx',hy',count_error (cov hc.1) (cov hc.2) hx'' hy'' ha
        (by simpa [checkPerturb, hx, hy, checkTile] using hb)⟩

end FractalSharkProofs.PerturbPrecision
