module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dynamics
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Execution
public import FractalSharkProofs.ReferenceOrbit.ResetFrame
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Renderer

/-! The direct schedules, the perturbation reference and the per-pixel
    arithmetic need separate error accounts. All variables in these
    identities denote *decoded* finite values, including any HDR scale.
    A local residual is signed, so cancellation is preserved. -/

theorem direct_cpu (x y u v xx yy xy re im outX outY : ℝ) :
    outX-(x*x-y*y+u) = (xx-x*x)-(yy-y*y)+(re-(xx-yy))+(outX-(re+u)) ∧
    outY-(2*x*y+v) = 2*(xy-x*y)+(im-2*xy)+(outY-(im+v)) := by
  constructor <;> ring

-- LowPrecisionKernels evaluates yTemp = fma_rd(-y,y,u) first.
theorem direct_gpu (x y u v yTemp twice outX outY : ℝ) :
    outX-(x*x-y*y+u) = (yTemp-(u-y*y))+(outX-(x*x+yTemp)) ∧
    outY-(2*x*y+v) = (twice-2*x)*y+(outY-(twice*y+v)) := by
  constructor <;> ring

open DirectPrecision
def down (f : Format) (x : ℚ) := (⌊x/f.spacing x⌋ : ℚ)*f.spacing x

theorem directed (f : Format) (x : ℚ) :
    down f x ≤ x ∧ x < down f x + f.spacing x := by
  have h : 0 < f.spacing x := pow2_pos _
  unfold down
  refine ⟨(le_div_iff₀ h).mp (Int.floor_le _), ?_⟩
  simpa only [add_mul,one_mul] using (div_lt_iff₀ h).mp (Int.lt_floor_add_one (x/f.spacing x))

-- The direct double-float kernel tests only square heads. A decision is
-- stable if the signed tail and final addition residual fit the margin.
theorem head_guard (h tail ε : ℚ) (margin : |tail| ≤ ε)
    (away : h+ε < 4 ∨ 4 ≤ h-ε) : h < 4 ↔ h+tail < 4 := by
  have e := abs_le.mp margin
  rcases away with u|u <;> constructor <;> intro <;> linarith

theorem head_counterexample :
    ¬ ((4:ℚ) < 4 ↔ (4:ℚ)-1/2^25 < 4) := by norm_num

-- Includes coefficient/waypoint decoding errors on *both* sides of a
-- transition. Changing compression can move the reset even at equal dc.
theorem perturb (z next δ out anchor offset dz dn : ℂ) :
    (next+dn+out) - ((z+dz+δ)^2+(anchor+offset)) =
      (next-(z^2+anchor)) + (dn-2*z*dz-dz^2) +
      (out-(δ*(2*(z+dz)+δ)+offset)) := by ring

theorem scaled (s t z δ offset out : ℂ) :
    t*out - (s*δ*(2*z+s*δ)+offset) =
      (t-s)*out + s*(out-δ*(2*z+s*δ))-offset := by ring

-- A BLA combines two affine maps. The first local residual is multiplied
-- by the second gain. An LA uses the same composition *after* preparation.
theorem compose (a b c d δ offset first out : ℂ) :
    out-(c*a*δ+(c*b+d)*offset) =
      (out-(c*first+d*offset))+c*(first-(a*δ+b*offset)) := by ring

theorem prepare (a b z δ offset prep out : ℂ) :
    out-(a*(δ*(2*z+δ))+b*offset) =
      (out-(a*prep+b*offset))+a*(prep-δ*(2*z+δ)) := by ring

-- LA-only output has no scalar continuation. Perturbation-only uses an
-- empty prefix. In the combined case a handoff is charged exactly once.
theorem handoff (prefixErr copyErr gain tailErr : ℂ) (a b c d : ℝ)
    (hp : ‖prefixErr‖ ≤ a) (hc : ‖copyErr‖ ≤ b)
    (hg : ‖gain‖ ≤ c) (ht : ‖tailErr‖ ≤ d) :
    ‖gain*(prefixErr+copyErr)+tailErr‖ ≤ c*(a+b)+d := by
  refine (norm_add_le ..).trans (add_le_add ?_ ht)
  rw [norm_mul]
  exact mul_le_mul hg ((norm_add_le ..).trans (add_le_add hp hc)) (norm_nonneg _)
    ((norm_nonneg _).trans hg)

theorem inside {a b : ℂ} {r e : ℝ} (err : ‖a-b‖ ≤ e) (h : ‖b‖+e ≤ r) : ‖a‖ ≤ r := by
  have u := norm_add_le (a-b) b
  rw [sub_add_cancel] at u
  linarith

theorem outside {a b : ℂ} {r e : ℝ} (err : ‖a-b‖ ≤ e) (h : r+e < ‖b‖) : r < ‖a‖ := by
  have u := norm_add_le (b-a) a
  rw [sub_add_cancel,norm_sub_rev] at u
  linarith

-- The six concrete trials. Reset detection starts at an untransformed
-- stage origin. A transformed job falls back to its underlying policy.
inductive Policy | classic | plain | carry | screen | reset | both
  deriving DecidableEq, Repr

def route (compressed pair hasAT : Bool) (p : Policy) : Policy :=
  if compressed || pair then .classic else
  if hasAT then match p with
    | .both => .carry
    | .reset => .classic
    | q => q
  else p

theorem reset_domain (c pair atUsed : Bool) (p : Policy)
    (h : route c pair atUsed p = .reset ∨ route c pair atUsed p = .both) :
    c = false ∧ pair = false ∧ atUsed = false := by
  cases c <;> cases pair <;> cases atUsed <;> cases p <;> simp_all [route]

-- A successful slot leaves the raw endpoint from the *same* stage.
-- End-of-row and norm resets invalidate that cache. A stage descent calls
-- the next traversal with no carry, even for a nonzero child index.
variable {α β : Type}
def cache (row : ℕ → α) (slot : ℕ) (reset : Bool) : Option α :=
  if reset then none else some (row (slot+1))

theorem carried (row : ℕ → α) (slot : ℕ) (reset : Bool) (prepare : α → β) :
    let i := if reset then 0 else slot+1
    prepare ((cache row slot reset).getD (row i)) = prepare (row i) := by
  cases reset <;> rfl

def trace (row : ℕ → α) (step : ℕ → α → β → Bool × β) :
    ℕ → ℕ → Option α → β → β
  | 0,_,_,x => x
  | n+1,i,k,x =>
    let (r,y) := step i (k.getD (row i)) x
    trace row step n (if r then 0 else i+1) (cache row i r) y

def reload (row : ℕ → α) (step : ℕ → α → β → Bool × β) : ℕ → ℕ → β → β
  | 0,_,x => x
  | n+1,i,x =>
    let (r,y) := step i (row i) x
    reload row step n (if r then 0 else i+1) y

theorem trajectory (row : ℕ → α) (step : ℕ → α → β → Bool × β)
    (fuel slot : ℕ) (k : Option α) (x : β) (ok : k.getD (row slot) = row slot) :
    trace row step fuel slot k x = reload row step fuel slot x := by
  induction fuel generalizing slot k x with
  | zero => rfl
  | succ fuel ih =>
    simp only [trace,ok,reload]
    apply ih
    exact carried row slot _ id

-- The sentinel unconditionally resets. Outside the normalized bin the
-- old reduced comparison is evaluated, including zero and exceptional data.
theorem sentinel (last separate : Bool) (x d : ℝ) (a b : ℤ)
    (safe : separate = true → 1 ≤ x ∧ d < 2 ∧ b < a) :
    (last || (!separate && decide (x*2^a < d*2^b))) =
    (last || decide (x*2^a < d*2^b)) := by
  cases separate
  · simp
  · obtain ⟨u,v,w⟩ := safe rfl
    simp [Execution.screen x d a b u v w]

theorem fuel {count length limit : ℕ} (fit : count ≤ limit) :
    (0 < length ∧ length ≤ limit-count) ↔
      (count < count+length ∧ count+length ≤ limit) := by omega

-- Raw-key equality includes decoder position. The same high word is
-- insufficient to reuse a low word or resume a compressed stream.
theorem key {a b : ℕ × ℕ × ℤ × ℕ} {decode : ℕ × ℕ × ℤ × ℕ → α}
    (same : a == b) : decode a = decode b := by rw [eq_of_beq same]

theorem threshold_flip : (1:ℚ) < 1+1/2^30 ∧ ¬ (1:ℚ) < 1-1/2^30 := by norm_num

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Renderer
