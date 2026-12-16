module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Certified
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Control
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Ring

/-! A shared final test for proposals produced by arbitrary precision
ladders, checkpoint resumes and recovery. The incumbent is an independent
point, not an assumption about the path of a convergent iteration. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.FinalAcceptance
open PrecisionEstimate hiding Box
open FractalSharkProofs.DirectPrecision.ReturnMap Disk

-- ScaledNorm sees integer grid components. Rounding arbitrary off-grid
-- inputs outward makes the evaluator total without assuming alignment.
def magnitude (g : DirectPrecision.ReturnMap.Grid) (x : ℚ) := ⌈|x| * g.scale⌉.toNat

theorem square (g : DirectPrecision.ReturnMap.Grid) (x : ℚ) :
    x^2*g.scale^2 ≤ ((magnitude g x:ℚ)^2) := by
  have h : |x| * g.scale ≤ (magnitude g x : ℚ) := by
    unfold magnitude
    exact (Int.le_ceil _).trans (by exact_mod_cast Int.self_le_toNat _)
  rw [← sq_abs,← mul_pow]
  exact pow_le_pow_left₀ (mul_nonneg (abs_nonneg _) g.scale_pos.le) h _

def scaled (g : DirectPrecision.ReturnMap.Grid) (keep : ℕ) : Certified.Norm g where
  eval z :=
    let x := magnitude g z.x
    let y := magnitude g z.y
    let j := if keep = 0 then 0 else max x.log2 y.log2+1-keep
    ((Certified.upper (Certified.ceilDiv x (2^j)) (Certified.ceilDiv y (2^j)) * 2^j : ℕ) : ℚ) /
      g.scale
  dominates z := by
    let x := magnitude g z.x
    let y := magnitude g z.y
    have bound : normSq z * g.scale^2 ≤ ((x*x+y*y : ℕ) : ℚ) := by
      rw [normSq,add_mul]
      push_cast
      simpa only [sq,x,y] using add_le_add (square g z.x) (square g z.y)
    have k : ⌈normSq z * g.scale^2⌉.toNat ≤ x*x+y*y := by
      rw [Int.toNat_le]
      apply Int.ceil_le.mpr
      exact_mod_cast bound
    unfold DirectPrecision.ReturnMap.Grid.normUp
    dsimp only
    apply div_le_div_of_nonneg_right _ g.scale_pos.le
    exact_mod_cast (Nat.succ_le_succ (Nat.sqrt_le_sqrt k)).trans
      (Certified.scaled x y (if keep = 0 then 0 else max x.log2 y.log2+1-keep))

theorem shrink {a b : Box} (h : Certified.Covers a b) {g : DirectPrecision.ReturnMap.Grid} {c x : Parameter}
    {ρ ε : ℚ} (ok : accepts g c b ρ ε x = true) : accepts g c a ρ ε x = true := by
  simp only [accepts,decide_eq_true_eq] at ok ⊢
  obtain ⟨hx,he,step⟩ := ok
  rw [h.z,h.d]
  refine ⟨hx,he,le_trans (add_le_add (add_le_add (le_refl _) h.e.2)
    (mul_le_mul_of_nonneg_left h.t.2 (Certified.nonneg _ _))) (step.trans ?_)⟩
  exact mul_le_mul_of_nonneg_right (sub_le_sub_left h.t.2 _) he

-- The corrected point x can differ from the expansion center c. In that
-- case both off-center residual tests must survive the norm refinement.
theorem reduce {g : DirectPrecision.ReturnMap.Grid} {u : Certified.Norm g} {c x y : Parameter} {ρ ε : ℚ}
    {p : ℕ} {b : Box} (good : Certified.run g u c ρ p p 0 initial = some b)
    (pass : acceptPair g c b ρ ε x y = true) :
    ∃ a, Disk.scan g c ρ p p 0 initial = some a ∧ a.d = b.d ∧ acceptPair g c a ρ ε x y = true := by
  simp only [acceptPair,Bool.and_eq_true] at pass ⊢
  obtain ⟨⟨test,hc⟩,hy⟩ := pass
  simp only [selfTest,decide_eq_true_eq] at test
  obtain ⟨hr,hs,hf⟩ := test
  obtain ⟨a,exactRun,h⟩ := Certified.simulation hr (a := initial)
    (by constructor <;> simp [initial]) good
  refine ⟨a,exactRun,h.d,⟨?_,shrink h hc⟩,shrink h hy⟩
  simp only [selfTest,decide_eq_true_eq,h.z,h.d]
  refine ⟨hr,h.t.2.trans_lt hs,le_trans (add_le_add (le_refl _) h.e.2) (hf.trans ?_)⟩
  exact mul_le_mul_of_nonneg_right (sub_le_sub_left h.t.2 _) hr

structure Request where
  seed : Parameter
  radius : ℚ
  period : ℕ
  bits : ℕ
  incumbent : Parameter

def Request.ε (r : Request) : ℚ := 1/2^r.bits

-- Retry may change the proposed coordinate and isolation radius. It
-- cannot change the incumbent, target, period or error budget.
structure Attempt (g : DirectPrecision.ReturnMap.Grid) where
  proposal : Parameter
  radius : ℚ
  norm : Certified.Norm g
  completed : Bool

def check (r : Request) (g : DirectPrecision.ReturnMap.Grid) (a : Attempt g) : Option Box :=
  if a.completed && 0 < r.period && 0 < r.bits &&
      g.normUp (sub a.proposal r.seed) + r.ε ≤ r.radius then
    match Certified.run g a.norm a.proposal a.radius r.period r.period 0 initial with
    | none => none
    | some b =>
      if acceptPair g a.proposal b a.radius r.ε a.proposal r.incumbent then some b else none
  else none

def Valid (r : Request) (c : Parameter) (ρ : ℚ) (b : Box) : Prop :=
  ∃ root ∈ ball c ρ, Period.LeastPeriod root r.period ∧ dist root r.seed.value ≤ r.radius ∧
    (∀ z ∈ ball c ρ, orbit z r.period = 0 → z = root) ∧
    (∀ z ∈ [c,r.incumbent], z.value ∈ ball c ρ ∧
      ‖b.d.value⁻¹ * orbit z.value r.period‖ ≤ (r.ε : ℝ) ∧ dist z.value root ≤ (r.ε : ℝ)) ∧
    dist c.value r.incumbent.value ≤ 2*(r.ε : ℝ)

theorem sound {r : Request} {g : DirectPrecision.ReturnMap.Grid} {a : Attempt g} {b : Box}
    (h : check r g a = some b) : Valid r a.proposal a.radius b := by
  unfold check at h
  split at h
  · rename_i inside
    simp only [Bool.and_eq_true,decide_eq_true_eq] at inside
    cases e : Certified.run g a.norm a.proposal a.radius r.period r.period 0 initial with
    | none => simp [e] at h
    | some out =>
      by_cases ok : acceptPair g a.proposal out a.radius r.ε a.proposal r.incumbent = true
      · simp [e,ok] at h
        subst out
        obtain ⟨z,hz,hd,pass⟩ := reduce e ok
        obtain ⟨root,mem,least,unique,pair,close⟩ := pair_sound inside.1.1.2 hz pass
        rw [hd] at pair
        refine ⟨root,mem,least,?_,unique,pair,close⟩
        have distP := (pair a.proposal (by simp)).2.2
        have near := g.normUp_bound (sub a.proposal r.seed)
        rw [value_sub,← dist_eq_norm] at near
        have allowed : (g.normUp (sub a.proposal r.seed) : ℝ) + (r.ε : ℝ) ≤ r.radius := by
          exact_mod_cast inside.2
        rw [dist_comm] at distP
        exact (dist_triangle root a.proposal.value r.seed.value).trans
          (by linarith only [near,allowed,distP])
      · simp [e,ok] at h
  · contradiction

def accept (r : Request) (g : DirectPrecision.ReturnMap.Grid) : List (Attempt g) → Option (Parameter × ℚ × Box)
  | [] => none
  | a :: rest =>
    match check r g a with
    | none => accept r g rest
    | some b => some (a.proposal,a.radius,b)

theorem attempts {r : Request} {g : DirectPrecision.ReturnMap.Grid} {xs : List (Attempt g)}
    {c : Parameter} {ρ : ℚ} {b : Box} (h : accept r g xs = some (c,ρ,b)) :
    Valid r c ρ b := by
  induction xs with
  | nil => contradiction
  | cons a rest ih =>
    rw [accept] at h
    split at h
    · exact ih h
    · rename_i out ok
      cases h
      exact sound ok

theorem incomplete (r : Request) (g : DirectPrecision.ReturnMap.Grid) (a : Attempt g) (h : a.completed = false) :
    check r g a = none := by simp [check,h]

theorem checkpoint {α : Type} (key saved : Control.Key) (n p : ℕ) (seed value : α)
    (f : α → α) (valid : key = saved → 0 < n → n < p → value = f^[n] seed)
    (store : α → Parameter) :
    let item := Control.start key saved n p seed value
    store (f^[p-item.1] item.2) = store (f^[p] seed) :=
  congrArg store (Control.checkpoint key saved n p seed value f valid)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.FinalAcceptance
