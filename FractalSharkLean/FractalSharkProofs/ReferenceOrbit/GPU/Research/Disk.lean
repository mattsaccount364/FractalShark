module

public import FractalSharkProofs.DirectPrecision.ReturnMap
public import FractalSharkProofs.ReferenceOrbit.GPU.Refinement
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.GCongr

/-! A common a posteriori test for arbitrary solver proposals. A rational
center trajectory encloses both a disk of trajectories and *all secants*
of the return function on that disk. The secant recurrence works even on
the diagonal. The independent check uses one extra forward pass. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Disk
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap

structure Box where
  z : Parameter
  d : Parameter
  e : ℚ -- center orbit error
  r : ℚ -- uniform orbit error on parameter disk
  t : ℚ -- uniform secant error on parameter disk

def initial : Box := ⟨⟨0,0⟩,⟨0,0⟩,0,0,0⟩
def one : Parameter := ⟨1,0⟩
def advance (g : Grid) (c : Parameter) (ρ : ℚ) (b : Box) : Box :=
  let u := g.normUp b.z
  let v := g.normUp b.d
  ⟨g.quantize (add (mul b.z b.z) c), g.quantize (add (two (mul b.z b.d)) one),
   g.up ((2*u+b.e)*b.e+g.slack), g.up ((2*u+b.r)*b.r+ρ+g.slack),
   g.up (2*u*b.t+2*b.r*(v+b.t)+g.slack)⟩

def lower (a : Parameter) := max |a.x| |a.y|
def separated (b : Box) : Bool := decide (b.r < lower b.z)

/-- No divisor table to trust. Reject a failed enclosure early to bound
growth on escaping inputs. The last index is checked by the caller. -/
def scan (g : Grid) (c : Parameter) (ρ : ℚ) (p : ℕ) : ℕ → ℕ → Box → Option Box
  | 0, _, b => some b
  | n+1, i, b =>
    if b.r > 1 || (i > 0 && p % i == 0 && !separated b) then none
    else scan g c ρ p n (i+1) (advance g c ρ b)

-- The center correction is bounded by (1-q)ρ. Each proposal must also
-- pass a fresh residual test relative to the requested precision ε.
def selfTest (g : Grid) (b : Box) (ρ : ℚ) : Bool :=
  decide (0 ≤ ρ ∧ b.t < lower b.d ∧ g.normUp b.z + b.e ≤ (lower b.d - b.t)*ρ)

def accepts (g : Grid) (c : Parameter) (b : Box) (ρ ε : ℚ) (x : Parameter) : Bool :=
  let h := g.normUp (sub x c)
  decide (h ≤ ρ ∧ 0 ≤ ε ∧
    g.normUp (add b.z (mul (sub x c) b.d)) + b.e + h*b.t ≤ (lower b.d - b.t)*ε)

noncomputable def secant (x y : ℂ) : ℕ → ℂ
  | 0 => 0
  | n+1 => (orbit x n + orbit y n) * secant x y n + 1

theorem factor (x y : ℂ) (n : ℕ) :
    orbit x n - orbit y n = (x-y)*secant x y n := by
  induction n with
  | zero => simp [orbit,secant]
  | succ n ih =>
    rw [orbit,orbit,secant]
    linear_combination (orbit x n + orbit y n)*ih

theorem lower_bound (a : Parameter) : (lower a : ℝ) ≤ ‖a.value‖ := by
  unfold lower
  push_cast
  exact max_le (Complex.abs_re_le_norm a.value) (Complex.abs_im_le_norm a.value)

noncomputable def ball (c : Parameter) (ρ : ℚ) := Metric.closedBall c.value (ρ : ℝ)

structure Valid (c : Parameter) (ρ : ℚ) (n : ℕ) (b : Box) : Prop where
  center : ‖orbit c.value n - b.z.value‖ ≤ (b.e : ℝ)
  disk : ∀ x ∈ ball c ρ, ‖orbit x n - b.z.value‖ ≤ (b.r : ℝ)
  slope : ∀ x ∈ ball c ρ, ∀ y ∈ ball c ρ, ‖secant x y n - b.d.value‖ ≤ (b.t : ℝ)

theorem start (c : Parameter) (ρ : ℚ) : Valid c ρ 0 initial := by
  constructor <;> simp [initial,Parameter.value,orbit,secant,Complex.ext_iff]

private theorem step_bound {x z a c w : ℂ} {u e r δ : ℝ}
    (hz : ‖z‖ ≤ u) (he : ‖x-z‖ ≤ e) (hr : ‖a-c‖ ≤ r)
    (hw : ‖z*z+c-w‖ ≤ δ) : ‖x^2+a-w‖ ≤ (2*u+e)*e+r+δ := by
  rw [show x^2+a-w = ((z+z+(x-z))*(x-z)+(a-c))+(z*z+c-w) by ring]
  refine (norm_add_le ..).trans (add_le_add ((norm_add_le ..).trans (add_le_add ?_ hr)) hw)
  rw [norm_mul]
  exact mul_le_mul ((norm_add_le ..).trans (add_le_add
    ((norm_add_le ..).trans (by linarith)) he)) he (norm_nonneg _) (by
      have := (norm_nonneg _).trans hz
      have := (norm_nonneg _).trans he
      linarith)

private theorem slope_bound {x y z s d w : ℂ} {u v t r δ : ℝ}
    (hz : ‖z‖ ≤ u) (hd : ‖d‖ ≤ v) (hx : ‖x-z‖ ≤ r) (hy : ‖y-z‖ ≤ r)
    (hs : ‖s-d‖ ≤ t) (hw : ‖2*(z*d)+1-w‖ ≤ δ) :
    ‖(x+y)*s+1-w‖ ≤ 2*u*t+2*r*(v+t)+δ := by
  rw [show (x+y)*s+1-w = ((z+z)*(s-d)+((x-z)+(y-z))*(d+(s-d)))+(2*(z*d)+1-w) by ring]
  refine (norm_add_le ..).trans (add_le_add ((norm_add_le ..).trans (add_le_add ?_ ?_)) hw)
  · rw [norm_mul]
    exact mul_le_mul ((norm_add_le ..).trans (by linarith)) hs (norm_nonneg _)
      (by linarith [norm_nonneg z])
  · rw [norm_mul]
    exact mul_le_mul ((norm_add_le ..).trans (by linarith)) ((norm_add_le ..).trans
      (add_le_add hd hs)) (norm_nonneg _) (by linarith [norm_nonneg (x-z)])

private theorem round_up (g : Grid) (u : ℚ) : (u : ℝ) ≤ (g.up u : ℝ) := by
  exact_mod_cast g.le_up u

theorem advance_valid (g : Grid) {c : Parameter} {ρ : ℚ} {n : ℕ} {b : Box}
    (h : Valid c ρ n b) : Valid c ρ (n+1) (advance g c ρ b) := by
  have hz := g.quantize_error (add (mul b.z b.z) c)
  have hd := g.quantize_error (add (two (mul b.z b.d)) one)
  have ho : one.value = 1 := by simp [one,Parameter.value,Complex.ext_iff]
  rw [value_add,value_mul] at hz
  rw [value_add,value_two,value_mul,ho] at hd
  constructor
  · rw [orbit]
    refine le_trans ?_ (round_up g ((2*g.normUp b.z+b.e)*b.e+g.slack))
    push_cast
    simpa only [advance,add_zero] using step_bound (g.normUp_bound b.z) h.center
      (show ‖c.value-c.value‖ ≤ 0 by simp) hz
  · intro x hx
    rw [orbit]
    refine le_trans ?_ (round_up g ((2*g.normUp b.z+b.r)*b.r+ρ+g.slack))
    push_cast
    exact step_bound (g.normUp_bound b.z) (h.disk _ hx) (by rwa [← dist_eq_norm]) hz
  · intro x hx y hy
    rw [secant]
    refine le_trans ?_ (round_up g (2*g.normUp b.z*b.t+2*b.r*(g.normUp b.d+b.t)+g.slack))
    push_cast
    exact slope_bound (g.normUp_bound b.z) (g.normUp_bound b.d)
      (h.disk _ hx) (h.disk _ hy) (h.slope _ hx _ hy) hd

theorem scan_sound {g : Grid} {c : Parameter} {ρ : ℚ} {p n i : ℕ} {b out : Box}
    (startAt : Valid c ρ i b) (hp : i+n = p) (h : scan g c ρ p n i b = some out) :
    Valid c ρ p out ∧
    ∀ x ∈ ball c ρ, ∀ j, i ≤ j → 0 < j → j < p → j ∣ p → orbit x j ≠ 0 := by
  induction n generalizing i b with
  | zero =>
    simp only [scan,Option.some.injEq] at h
    subst out
    simp only [Nat.add_zero] at hp
    subst p
    exact ⟨startAt,by intros; omega⟩
  | succ n ih =>
    rw [scan] at h
    split at h
    · contradiction
    rename_i ok
    obtain ⟨v,s⟩ := ih (advance_valid g startAt) (by omega) h
    refine ⟨v,?_⟩
    intro x hx j ij pos lt dvd
    by_cases eq : j = i
    · subst j
      have hsep : b.r < lower b.z := by
        by_contra hn
        simp [pos,Nat.mod_eq_zero_of_dvd dvd,separated,hn] at ok
      have hb := startAt.disk _ hx
      intro hz
      rw [hz,zero_sub,norm_neg] at hb
      exact (not_le.mpr (show (b.r : ℝ) < (lower b.z : ℝ) by exact_mod_cast hsep))
        ((lower_bound _).trans hb)
    exact s x hx j (by omega) pos lt dvd

-- Expose the unscaled residual as well as the frozen inverse test.
-- A diagonal secant then bounds the actual Newton step at a stored copy.
theorem residual {g : Grid} {c x : Parameter} {ρ ε : ℚ} {p : ℕ} {b : Box}
    (v : Valid c ρ p b) (hc : c.value ∈ ball c ρ) (h : accepts g c b ρ ε x = true) :
    x.value ∈ ball c ρ ∧ 0 ≤ (ε : ℝ) ∧
    ‖orbit x.value p‖ ≤ (‖b.d.value‖ - (b.t : ℝ))*(ε : ℝ) := by
  simp only [accepts,decide_eq_true_eq] at h
  obtain ⟨hx,he,hf⟩ := h
  have hu := g.normUp_bound (sub x c)
  rw [value_sub] at hu
  have hx' : x.value ∈ ball c ρ := by
    rw [ball, Metric.mem_closedBall,dist_eq_norm]
    exact hu.trans (by exact_mod_cast hx)
  have he' : (0 : ℝ) ≤ ε := by exact_mod_cast he
  refine ⟨hx',he',?_⟩
  have hm := g.normUp_bound (add b.z (mul (sub x c) b.d))
  rw [value_add,value_mul,value_sub] at hm
  have hid : orbit x.value p = (b.z.value+(x.value-c.value)*b.d.value +
      (orbit c.value p - b.z.value)) +
      (x.value-c.value)*(secant x.value c.value p - b.d.value) := by
    linear_combination factor x.value c.value p
  rw [hid]
  refine (norm_add_le ..).trans ((add_le_add ((norm_add_le ..).trans
    (add_le_add hm v.center)) (show ‖_ * _‖ ≤ (g.normUp (sub x c) : ℝ) * b.t by
      rw [norm_mul]
      exact mul_le_mul hu (v.slope _ hx' _ hc) (norm_nonneg _) ((norm_nonneg _).trans hu))).trans ?_)
  refine le_trans ?_ (mul_le_mul_of_nonneg_right (sub_le_sub (lower_bound b.d) (le_refl (b.t : ℝ))) he')
  exact_mod_cast hf

/-- Each accepted result has a verified correction with the *same* frozen
inverse. The geometric tail bounds the distance to the unique least-period
center, independently of the path taken by the solver. -/
theorem common_root {g : Grid} {c : Parameter} {ρ : ℚ} {p : ℕ} {b : Box}
    (hp : 0 < p) (run : scan g c ρ p p 0 initial = some b)
    (test : selfTest g b ρ = true) :
    ∃ root ∈ ball c ρ, Period.LeastPeriod root p ∧
      (∀ y ∈ ball c ρ, orbit y p = 0 → y = root) ∧
      ∀ (x : Parameter) (ε : ℚ), accepts g c b ρ ε x = true →
        x.value ∈ ball c ρ ∧ ‖b.d.value⁻¹ * orbit x.value p‖ ≤ (ε : ℝ) ∧
        dist x.value root ≤ (ε : ℝ) := by
  obtain ⟨v,excl⟩ := scan_sound (start c ρ) (by omega) run
  simp only [selfTest,decide_eq_true_eq] at test
  obtain ⟨hr,ht,hs⟩ := test
  have hr' : (0 : ℝ) ≤ ρ := by exact_mod_cast hr
  have hc : c.value ∈ ball c ρ := Metric.mem_closedBall_self hr'
  let D := b.d.value
  let T : ℝ := b.t
  have ht0 : 0 ≤ T := (norm_nonneg _).trans (v.slope _ hc _ hc)
  have ht' : T < ‖D‖ := lt_of_lt_of_le (by unfold T; exact_mod_cast ht) (lower_bound b.d)
  have hd := ht0.trans_lt ht'
  have hne : D ≠ 0 := norm_pos_iff.mp hd
  let f := Refinement.correctionMap p D⁻¹
  let q : NNReal := ⟨T/‖D‖, div_nonneg ht0 hd.le⟩
  have hq : (q : ℝ) < 1 := (div_lt_one hd).mpr ht'
  have lip (x : ℂ) (hx : x ∈ ball c ρ) (y : ℂ) (hy : y ∈ ball c ρ) :
      dist (f x) (f y) ≤ (q : ℝ) * dist x y := by
    have iden : f x - f y = -(secant x y p - D) / D * (x-y) := by
      dsimp only [f,Refinement.correctionMap]
      field_simp
      linear_combination -factor x y p
    rw [dist_eq_norm,iden,norm_mul,norm_div,norm_neg,dist_eq_norm]
    exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (v.slope x hx y hy) hd.le)
      (norm_nonneg _)
  have correction (x : ℂ) (e : ℝ)
      (h : ‖orbit x p‖ ≤ (‖D‖-T)*e) : dist x (f x) ≤ (1-(q:ℝ))*e := by
    rw [dist_eq_norm]
    dsimp only [f,Refinement.correctionMap]
    rw [sub_sub_cancel,norm_mul,norm_inv,inv_mul_eq_div]
    apply (div_le_iff₀ hd).mpr
    change _ ≤ (1-T/‖D‖)*e*‖D‖
    exact h.trans_eq (by field_simp)
  have move : dist c.value (f c.value) ≤ (1-(q:ℝ))*(ρ:ℝ) := by
    apply correction
    have u := norm_add_le b.z.value (orbit c.value p - b.z.value)
    rw [add_sub_cancel] at u
    refine u.trans ((add_le_add (g.normUp_bound _) v.center).trans ?_)
    refine le_trans ?_ (mul_le_mul_of_nonneg_right (sub_le_sub (lower_bound b.d) (le_refl (b.t : ℝ))) hr')
    exact_mod_cast hs
  have hm : Set.MapsTo f (ball c ρ) (ball c ρ) := by
    intro x hx
    apply Metric.mem_closedBall.mpr
    refine (dist_triangle _ (f c.value) _).trans ?_
    rw [dist_comm (f c.value)]
    have l := (lip x hx _ hc).trans (mul_le_mul_of_nonneg_left (Metric.mem_closedBall.mp hx)
      q.coe_nonneg)
    linarith only [l,move]
  have contract : ContractingWith q (hm.restrict _ _ _) :=
    ⟨by exact_mod_cast hq, LipschitzWith.of_dist_le_mul (fun x y => lip _ x.property _ y.property)⟩
  obtain ⟨root,⟨inside,hroot⟩,unique⟩ := Refinement.root_in_disk (inv_ne_zero hne) hr' hm contract
  refine ⟨root,inside,Period.of_proper_divisors hp hroot
    (fun j => excl root inside j (Nat.zero_le _)),fun y hy h => unique y ⟨hy,h⟩,?_⟩
  intro x ε ok
  obtain ⟨hx,he,hδ⟩ := residual v hc ok
  have step := correction _ _ hδ
  refine ⟨hx,?_,?_⟩
  · have u := step.trans (show (1-(q:ℝ))*(ε:ℝ) ≤ ε by
      nlinarith only [mul_nonneg q.coe_nonneg he])
    rw [dist_eq_norm] at u
    simpa only [f,D,Refinement.correctionMap,sub_sub_cancel] using u
  · have l := lip _ hx _ inside
    have fixed : f root = root := (Refinement.fixed_iff_root (inv_ne_zero hne)).mpr hroot
    rw [fixed] at l
    apply le_of_mul_le_mul_left _ (sub_pos.mpr hq)
    linarith only [step,l,dist_triangle x.value (f x.value) root]

/-- Share exactly one verified run and one target tolerance across an
incumbent and a proposal. No information about their update paths is used. -/
def acceptPair (g : Grid) (c : Parameter) (b : Box) (ρ ε : ℚ) (x y : Parameter) :=
  selfTest g b ρ && accepts g c b ρ ε x && accepts g c b ρ ε y

theorem pair_sound {g : Grid} {c x y : Parameter} {ρ ε : ℚ} {p : ℕ} {b : Box}
    (hp : 0 < p) (run : scan g c ρ p p 0 initial = some b)
    (pass : acceptPair g c b ρ ε x y = true) :
    ∃ root ∈ ball c ρ, Period.LeastPeriod root p ∧
      (∀ z ∈ ball c ρ, orbit z p = 0 → z = root) ∧
      (∀ z ∈ [x,y], z.value ∈ ball c ρ ∧ ‖b.d.value⁻¹ * orbit z.value p‖ ≤ (ε : ℝ) ∧
        dist z.value root ≤ (ε : ℝ)) ∧ dist x.value y.value ≤ 2*(ε : ℝ) := by
  simp only [acceptPair, Bool.and_eq_true] at pass
  obtain ⟨⟨test,hx⟩,hy⟩ := pass
  obtain ⟨root,inside,period,unique,bounds⟩ := common_root hp run test
  have a := bounds x ε hx
  have d := bounds y ε hy
  refine ⟨root,inside,period,unique,?_,?_⟩
  · intro z hz
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hz
    rcases hz with rfl | rfl
    · exact a
    · exact d
  · rw [two_mul]
    exact (dist_triangle_right _ _ root).trans (add_le_add a.2.2 d.2.2)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Disk
