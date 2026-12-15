module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Disk
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.View
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Two different uses of an associative scan. For rendering, a linear
correction to a cheap pilot needs a nonlinear remainder check at *every*
step. For Newton, only the proposal matters. Local segment endpoints can
be discontinuous until the final independent check succeeds. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Dynamics

open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap

structure Segment where
  a : ℂ -- derivative with respect to entering state
  b : ℂ -- derivative with respect to c
  r : ℂ -- outgoing mismatch relative to the next anchor

def apply (s : Segment) (u dc : ℂ) := s.a*u+s.b*dc+s.r
def join (s t : Segment) : Segment := ⟨t.a*s.a,t.a*s.b+t.b,t.a*s.r+t.r⟩
def chain : List Segment → Segment
  | [] => ⟨1,0,0⟩
  | s::ss => join s (chain ss)

theorem inside (s t : Segment) (u dc : ℂ) :
    apply (join s t) u dc = apply t (apply s u dc) dc := by
  simp only [apply,join]; ring

theorem assoc (s t q : Segment) : join (join s t) q = join s (join t q) := by
  simp only [join,Segment.mk.injEq]
  exact ⟨by ring,by ring,by ring⟩

theorem regroup (ss ts : List Segment) : chain (ss ++ ts) = join (chain ss) (chain ts) := by
  induction ss with
  | nil => simp [chain,join]
  | cons s ss ih => simp only [List.cons_append,chain,ih,assoc]

theorem propagate (ss : List Segment) (u dc : ℂ) :
    apply (chain ss) u dc = ss.foldl (fun v s => apply s v dc) u := by
  induction ss generalizing u with
  | nil => simp [chain,apply]
  | cons s ss ih => rw [chain,inside,ih,List.foldl_cons]

/-- The predicted correction forces the last shooting node to zero,
starting with the fixed critical point. No matrix solve is needed. -/
theorem shooting (ss : List Segment) (h : (chain ss).b ≠ 0) (dc : ℂ) :
    ss.foldl (fun v s => apply s v dc) 0 = 0 ↔ dc = -(chain ss).r/(chain ss).b := by
  rw [← propagate,apply,eq_div_iff h]
  simp only [mul_zero,zero_add,add_eq_zero_iff_eq_neg,mul_comm dc]

def pilot (z next c : ℂ) : Segment := ⟨2*z,1,z^2+c-next⟩

theorem omitted (z next c e dc : ℂ) :
    (z+e)^2+(c+dc) - (next+apply (pilot z next c) e dc) = e^2 := by
  simp only [apply,pilot]; ring

theorem pilot_error {z next c e dc delivered : ℂ} {δ : ℝ}
    (h : ‖next+apply (pilot z next c) e dc-delivered‖ ≤ δ) :
    ‖(z+e)^2+(c+dc)-delivered‖ ≤ ‖e‖^2+δ := by
  rw [← sub_add_sub_cancel _ (next+apply (pilot z next c) e dc) delivered,omitted]
  exact (norm_add_le ..).trans (add_le_add (norm_pow _ _).le h)

/-- Independently round a copy of the orbit to derivative precision.
Charge this loss only to the derivative update. The caller separately
budgets state and HDR second derivative using Refinement.endpoint_bounds. -/
theorem split_error {z copy d exactZ exactD next : ℂ} {ez ec ed δ : ℝ}
    (hz : norm1 (z - exactZ) ≤ ez) (hc : norm1 (copy-z) ≤ ec)
    (hd : norm1 (d - exactD) ≤ ed)
    (hn : norm1 (next - FeatureEndpoint.firstUpdate copy d 1) ≤ δ) :
    norm1 (next - FeatureEndpoint.firstUpdate exactZ exactD 1) ≤
      δ + 2*(norm1 copy*ed+(ec+ez)*(norm1 d+ed)) :=
  FeatureEndpoint.firstUpdate_error ((norm1_sub_triangle _ z _).trans (add_le_add hc hz)) hd hn

/-- Audit a delivered internal orbit against the exact parameter, including
the final published sample. A shared target permits an independent MPIR,
baseline or redesigned producer. List element zero here represents z₁. -/
def audit (g : DirectPrecision.ReturnMap.Grid) (c : Parameter) (ε : ℚ) : Disk.Box → List Parameter → Bool
  | _, [] => true
  | b, x::xs =>
    let a := Disk.advance g c 0 b
    if g.normUp (sub x a.z)+a.e ≤ ε then audit g c ε a xs else false

theorem audit_sound {g : DirectPrecision.ReturnMap.Grid} {c : Parameter} {ε : ℚ} {b : Disk.Box} {i : ℕ}
    {xs : List Parameter} (h : Disk.Valid c 0 i b) (ok : audit g c ε b xs = true) :
    ∀ k x, xs[k]? = some x → ‖x.value - orbit c.value (i+k+1)‖ ≤ (ε : ℝ) := by
  induction xs generalizing i b with
  | nil => simp
  | cons x xs ih =>
    rw [audit] at ok
    split at ok
    · rename_i bound
      have v := Disk.advance_valid g h
      intro k y hy
      cases k with
      | zero =>
        simp only [List.getElem?_cons_zero,Option.some.injEq] at hy
        subst y
        let z := (Disk.advance g c 0 b).z
        have u := g.normUp_bound (sub x z)
        rw [value_sub] at u
        rw [Nat.add_zero,← sub_add_sub_cancel _ z.value (orbit c.value (i+1))]
        refine (norm_add_le ..).trans ((add_le_add u (show ‖_ - _‖ ≤ ((Disk.advance g c 0 b).e : ℝ) from ?_)).trans ?_)
        · rw [norm_sub_rev]
          exact v.center
        · exact_mod_cast bound
      | succ k =>
        rw [show i+k.succ+1 = i+1+k+1 by omega]
        exact ih v ok k y (by simpa using hy)
    · contradiction

/-- A cheap fixed point pilot plus its linearized correction, evaluated
sequentially here as a scan oracle. Both phases include rounding. -/
def experiment (bits coarse n : ℕ) (linear : Bool) : List Parameter := Id.run do
  let s := bits-coarse
  let up (z : View.Point) : View.Point := ⟨z.x <<< s,z.y <<< s⟩
  let c := View.encode bits View.center
  let p := View.encode coarse View.center
  let mut z := View.zero
  let mut y := View.zero
  let mut result := []
  for _ in [:n] do
    let a := up z
    let ex := y.x-a.x
    let ey := y.y-a.y
    let f := View.update bits c a
    z := View.update coarse p z
    y := if linear then
      ⟨f.x+((2*(a.x*ex-a.y*ey)) >>> bits),f.y+((2*(a.x*ey+a.y*ex)) >>> bits)⟩
      else up z
    result := View.decode bits y :: result
  return result.reverse

-- All times below are whole cooperative passes. Include verification
-- even on successful runs and account for the fresh replay on rejection.
theorem solver_break_even (fresh frozen four two verification replay base : ℕ) :
    fresh*four + frozen*two + verification + replay < base*four ↔
      frozen*two + verification + replay < base*four - fresh*four := by omega

/-- A segment costs rounds p k steps on its share of the resident grid.
The price of a step changes with the number of blocks assigned per segment.
All groups pad to equal length before a grid-wide join. -/
theorem shooting_break_even (p k localStep serialStep joinCost verify : ℕ) :
    rounds p k * localStep + joinCost + verify < p*serialStep ↔
    joinCost + verify < p*serialStep - rounds p k * localStep := by omega

/-- Costs have one common unit. Charge certification, replay of rejected
proposals and workspace setup on the side that actually incurs each cost.
The integer comparison implements a five percent minimum time saving. -/
def qualifies (oldTime newTime : ℕ) :=
  decide (0 < oldTime ∧ 100 * newTime ≤ 95 * oldTime)

theorem solver_gate (old fresh frozen four two check replay setup : ℕ) :
    qualifies old (fresh*four + frozen*two + check + replay + setup) = true ↔
      0 < old ∧ 100*(fresh*four + frozen*two) ≤ 95*old ∧
      100*(check+replay+setup) ≤ 95*old - 100*(fresh*four + frozen*two) := by
  simp only [qualifies, decide_eq_true_eq]
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Dynamics
