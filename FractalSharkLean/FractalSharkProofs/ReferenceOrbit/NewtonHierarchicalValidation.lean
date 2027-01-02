module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalOptions
public import FractalSharkProofs.ReferenceOrbit.NewtonHybridIsolation
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Validation at the represented parameter. The linearization is about
the last solved parameter, whether the proposed update was Newton,
Halley, rounded in storage, or an unchanged point. No derivative of the
rounding function is used. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalValidation

noncomputable section

open HierarchicalEngines FeatureEndpoint NewtonHierarchicalTransport NewtonHierarchicalOptions
open NewtonHierarchicalPublication

variable {a b : ℂ} {i j p : ℕ} {G S U L H T h u : ℝ}

/-- At the entrance to row i, the budget has consumed exactly the rows
1,...,i-1. A gap at i is only necessary to advance beyond i. The last
row can vanish. Inequalities permit directed rounding. -/
inductive Budget (a : ℂ) : ℕ → ℝ → ℝ → Prop
  | first : Budget a 1 1 0
  | more {i : ℕ} {G S H T L U : ℝ} (prev : Budget a i G S)
      (pos : 0 < L) (lower : L ≤ ‖orbit a i‖) (upper : ‖orbit a i‖ ≤ U)
      (gain : 2 * U * G + 1 ≤ H) (paid : S + G / (2 * L) ≤ T) :
      Budget a (i+1) H T

theorem Budget.positive (w : Budget a i G S) : 0 < i ∧ 0 < G ∧ 0 ≤ S := by
  induction w with
  | first => norm_num
  | more _ pos lower upper gain paid ih =>
    have hup := (norm_nonneg _).trans upper
    exact ⟨by omega, lt_of_lt_of_le (by have := ih.2.1; positivity) gain,
      le_trans (by have := ih.2.1; have := ih.2.2; positivity) paid⟩

def Earlier (b : ℂ) (p : ℕ) (u : ℝ) :=
  ∀ j, 0 < j → j < p → u * ‖exactDerivative b j‖ < ‖orbit b j‖

/-- Quadratic value remainder and linear slope remainder, both charged
to the same trajectory. -/
structure Response (a b : ℂ) (p : ℕ) (G S h u : ℝ) : Prop where
  slope : ‖exactDerivative a p‖ ≤ G
  value : ‖orbit b p - orbit a p - exactDerivative a p * (b-a)‖ ≤ 2*G*S*h^2
  change : ‖exactDerivative b p - exactDerivative a p‖ ≤ 4*G*S*h
  earlier : Earlier b p u

private theorem via (x y : ℂ) : ‖x‖ ≤ ‖x-y‖ + ‖y‖ := by
  simpa using norm_add_le (x-y) y

/-- Reserve one eighth for the accumulated nonlinear response. The
resulting factors close the induction because (5/4)² ≤ 2 and
2·(5/4)·(3/2) ≤ 4. -/
theorem Response.shift (r : Response a b i G S h u)
    (hg : 0 ≤ G) (hs : 0 ≤ S) (hu : 0 ≤ u) (move : ‖b-a‖ ≤ h)
    (reserve : 8*S*(h+u) < 1) :
    ‖orbit b i - orbit a i‖ ≤ 5/4*G*h ∧ ‖exactDerivative b i‖ ≤ 3/2*G := by
  have hh := (norm_nonneg _).trans move
  have small : 8*S*h ≤ 1 := by
    linarith only [reserve, mul_nonneg hs hu]
  constructor
  · have lin : ‖exactDerivative a i * (b-a)‖ ≤ G*h := by
      rw [norm_mul]
      exact mul_le_mul r.slope move (norm_nonneg _) hg
    refine (via _ (exactDerivative a i * (b-a))).trans ((add_le_add r.value lin).trans ?_)
    linarith only [mul_le_mul_of_nonneg_right small (mul_nonneg hg hh), mul_nonneg hg hh]
  · refine (via _ (exactDerivative a i)).trans ((add_le_add r.change r.slope).trans ?_)
    linarith only [mul_le_mul_of_nonneg_right small hg]

/-- The product of the final two counters dominates both inherited
curvature and the square of the old sensitivity. -/
private theorem absorb {v : ℝ} (hg : 0 ≤ G) (hs : 0 ≤ S)
    (pos : 0 < L) (lower : L ≤ v) (upper : v ≤ U)
    (gain : 2*U*G+1 ≤ H) (paid : S + G/(2*L) ≤ T) :
    2*v*G+1 ≤ H ∧ S ≤ T ∧ G ≤ 2*L*T ∧ 2*v*G*S+G^2 ≤ H*T := by
  have hstep : 2*v*G+1 ≤ H := by
    linarith only [gain,mul_le_mul_of_nonneg_right upper hg]
  have rise := (div_le_iff₀ (by positivity : 0 < 2*L)).mp
    (show G/(2*L) ≤ T-S by linarith only [paid])
  have st : S ≤ T := le_trans (le_add_of_nonneg_right (by positivity)) paid
  have vg : G ≤ 2*v*(T-S) := by
    linarith only [rise,mul_le_mul_of_nonneg_right lower (sub_nonneg.mpr st)]
  refine ⟨hstep,st,by linarith only [rise,mul_nonneg pos.le hs],?_⟩
  have t := hs.trans st
  linarith only [mul_le_mul_of_nonneg_right vg hg,
    mul_le_mul_of_nonneg_right hstep t,t]


theorem Budget.response (w : Budget a i G S) (hu : 0 ≤ u)
    (move : ‖b-a‖ ≤ h) (reserve : 8*S*(h+u) < 1) :
    Response a b i G S h u := by
  have hh := (norm_nonneg _).trans move
  induction w with
  | first =>
    constructor
    · simp [exactDerivative]
    · simp [orbit,exactDerivative]
    · simp [exactDerivative]
    · intro j hj lt; omega
  | @more n g s g' s' l v prev pos lower upper gain paid ih =>
    obtain ⟨_,gp,sp⟩ := prev.positive
    obtain ⟨first,mono,ticket,square⟩ := absorb gp.le sp pos lower upper gain paid
    have old := lt_of_le_of_lt (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left mono (by norm_num : (0:ℝ) ≤ 8)) (add_nonneg hh hu)) reserve
    have r := ih old
    obtain ⟨dz,db⟩ := r.shift gp.le sp hu move old
    have twice : ‖(2:ℂ)‖ = 2 := by norm_num
    constructor
    · rw [exactDerivative]
      apply (norm_add_le _ _).trans
      rw [norm_mul,norm_mul,norm_one,twice]
      exact (add_le_add_left (mul_le_mul_of_nonneg_left r.slope (by positivity)) 1).trans first
    · rw [orbit,orbit,exactDerivative]
      rw [show orbit b n ^ 2 + b - (orbit a n ^ 2 + a) -
            (2 * orbit a n * exactDerivative a n + 1) * (b-a) =
            2 * orbit a n * (orbit b n - orbit a n - exactDerivative a n * (b-a)) +
            (orbit b n - orbit a n)^2 by ring]
      apply (norm_add_le _ _).trans
      rw [norm_mul,norm_mul,norm_pow,twice]
      have h₁ := mul_le_mul_of_nonneg_left r.value
        (by positivity : 0 ≤ 2*‖orbit a n‖)
      have h₂ := pow_le_pow_left₀ (norm_nonneg _) dz 2
      linarith only [h₁,h₂,mul_le_mul_of_nonneg_right square (sq_nonneg h),
        mul_nonneg (sq_nonneg g) (sq_nonneg h)]
    · rw [exactDerivative,exactDerivative]
      rw [show 2 * orbit b n * exactDerivative b n + 1 - (2 * orbit a n * exactDerivative a n + 1) =
            2 * orbit a n * (exactDerivative b n - exactDerivative a n) +
            2 * (orbit b n - orbit a n) * exactDerivative b n by ring]
      apply (norm_add_le _ _).trans
      rw [norm_mul,norm_mul,norm_mul,norm_mul,twice]
      have h₁ := mul_le_mul_of_nonneg_left r.change
        (by positivity : 0 ≤ 2*‖orbit a n‖)
      have h₂ := mul_le_mul dz db (norm_nonneg _) (by positivity)
      linarith only [h₁,h₂,mul_le_mul_of_nonneg_right square hh,
        mul_nonneg (sq_nonneg g) hh]
    · intro k hk ks
      by_cases same : k = n
      · subst k
        have sep := via (orbit a n) (orbit b n)
        rw [norm_sub_rev] at sep
        linarith only [mul_lt_mul_of_pos_left reserve pos, pos, lower, sep, dz,
          mul_le_mul_of_nonneg_left db hu,
          mul_le_mul_of_nonneg_right ticket (add_nonneg hh hu),mul_nonneg gp.le hh,mul_nonneg gp.le hu]
      · exact r.earlier k hk (by omega)


/-- The mathematical analogue of the full scan's numerical test. This
does not assert that the stored dyadic is an exact periodic center. -/
def Validated (b : ℂ) (p : ℕ) (u : ℝ) :=
  0 < p ∧ 0 < ‖exactDerivative b p‖ ∧
    ‖orbit b p‖ < u * ‖exactDerivative b p‖ ∧ Earlier b p u

/-- A bound at the stored point also pays for an entire target disk.
Earlier returns cannot vanish anywhere on the disk. This is stronger
than passing the residual comparison just at its center. -/
theorem Budget.disk (w : Budget a p G S) (move : ‖b-a‖ ≤ h)
    (reserve : 8*S*(h+u) < 1) {z : ℂ} (inside : ‖z-b‖ ≤ u) :
    ‖exactDerivative z p - exactDerivative a p‖ ≤ 4*G*S*(h+u) ∧
    ∀ j, 0 < j → j < p → orbit z j ≠ 0 := by
  have upper : ‖z-a‖ ≤ h+u := by
    rw [show z-a = (b-a) + (z-b) by ring]
    exact (norm_add_le _ _).trans (add_le_add move inside)
  have r := w.response (le_refl 0) upper (by rwa [add_zero])
  refine ⟨r.change,fun j pos lt => norm_pos_iff.mp ?_⟩
  simpa using r.earlier j pos lt

/-- The represented output b is within one absolute target unit of
a unique exact center of least period p. Isolation is local to that
disk and makes no claim about other roots in the search region. -/
def Isolated (b : ℂ) (p : ℕ) (u : ℝ) :=
  Validated b p u ∧ ∃ root, ‖b-root‖ ≤ u ∧ GPU.Period.LeastPeriod root p ∧
    (∀ z, ‖z-b‖ ≤ u → orbit z p = 0 → z = root)

/-- Distinguish the distance to the root from the radius in which
no second root can occur. Both are absolute parameter distances. -/
def Located (b : ℂ) (p : ℕ) (u r : ℝ) :=
  Validated b p u ∧ r < u ∧ ∃ root, ‖b-root‖ ≤ r ∧ GPU.Period.LeastPeriod root p ∧
    (∀ z, ‖z-b‖ ≤ u → orbit z p = 0 → z = root)

theorem Located.isolated {r : ℝ} (h : Located b p u r) : Isolated b p u := by
  obtain ⟨ok,lt,root,close,least,unique⟩ := h
  exact ⟨ok,root,close.trans lt.le,least,unique⟩

/-- Compare two independently rounded answers. Containment of the
first, tighter root enclosure in the other isolation disk identifies
their exact center. Simple overlap of the disks would not suffice. -/
theorem Located.common {r v : ℝ} {c : ℂ} (left : Located b p u r)
    (right : Isolated c p v) (room : ‖b-c‖ + r ≤ v) :
    ∃ root, GPU.Period.LeastPeriod root p ∧ ‖b-root‖ ≤ r ∧ ‖c-root‖ ≤ v ∧
      ∀ z, (‖z-b‖ ≤ u ∨ ‖z-c‖ ≤ v) → orbit z p = 0 → z = root := by
  obtain ⟨_,_,root,near,least,unique⟩ := left
  obtain ⟨_,other,close,_,only⟩ := right
  have inside : ‖root-c‖ ≤ v := by
    rw [show root-c = (b-c) + (root-b) by ring]
    exact (norm_add_le _ _).trans
      ((add_le_add le_rfl ((norm_sub_rev root b).le.trans near)).trans room)
  have eq := only root inside least.2.1
  subst other
  refine ⟨root,least,near,close,?_⟩
  rintro z (first | second) zero
  · exact unique z first zero
  · exact only z second zero

/-- Put R = h+u and V = 4GS R. The cost V R covers the Taylor
remainder at b and u V for the slope throughout the ball. The
frozen inverse in the proof is mathematical, with no extra solve. -/
theorem Budget.accept (w : Budget a p G S) (hu : 0 < u)
    (move : ‖b-a‖ ≤ h) (reserve : 8*S*(h+u) < 1)
    {E d : ℝ}
    (linear : ‖orbit a p - exactDerivative a p * (a-b)‖ ≤ E)
    (floorBound : d ≤ ‖exactDerivative a p‖)
    (paid : E + 4*G*S*(h+u)^2 < u*d) :
    Located b p u ((E+2*G*S*h^2)/(d-4*G*S*(h+u))) := by
  have r := w.response hu.le move reserve
  obtain ⟨hp,g,s⟩ := w.positive
  have hh := (norm_nonneg _).trans move
  let V := 4*G*S*(h+u)
  have value := via (orbit b p) (orbit a p - exactDerivative a p * (a-b))
  rw [show orbit b p - (orbit a p - exactDerivative a p * (a-b)) =
      orbit b p - orbit a p - exactDerivative a p * (b-a) by ring] at value
  let residual := E + 2*G*S*h^2
  have atCenter : ‖orbit b p‖ ≤ residual := by
    dsimp [residual]
    linarith only [value,r.value,linear]
  have strict : residual < u*(d-V) := by
    dsimp [residual,V]
    linarith only [paid,mul_nonneg (mul_nonneg g.le s) (sq_nonneg h),
      mul_nonneg (mul_nonneg g.le s) (mul_nonneg hh hu.le)]
  have positive := (norm_nonneg _).trans atCenter
  have denom : 0 < d-V := pos_of_mul_pos_right (positive.trans_lt strict) hu.le
  have safe := (sub_pos.mp denom).trans_le floorBound
  have room : ‖orbit b p‖ < (‖exactDerivative a p‖-V)*u := by
    rw [mul_comm]
    exact (atCenter.trans_lt strict).trans_le
      (mul_le_mul_of_nonneg_left (sub_le_sub floorBound (le_refl V)) hu.le)
  have disk := fun z (hz : ‖z-b‖ ≤ u) => w.disk move reserve hz
  have change := (disk b (by simpa using hu.le)).1
  have greater : ‖exactDerivative a p‖ - V ≤ ‖exactDerivative b p‖ := by
    have slope := via (exactDerivative a p) (exactDerivative b p)
    rw [norm_sub_rev] at slope
    exact sub_le_iff_le_add'.mpr (slope.trans (add_le_add change le_rfl))
  have close := room.trans_le (mul_le_mul_of_nonneg_right greater hu.le)
  -- Apply the same contraction at two radii. The smaller proves
  -- the error estimate, while the larger gives stronger uniqueness.
  have small := (div_lt_iff₀ denom).mpr strict
  have nn := div_nonneg positive denom.le
  have paidSmall : ‖orbit b p‖ ≤ (‖exactDerivative a p‖-V)*(residual/(d-V)) := by
    calc
      _ ≤ residual := atCenter
      _ = (d-V)*(residual/(d-V)) := by rw [mul_comm,div_mul_cancel₀ _ denom.ne']
      _ ≤ _ := mul_le_mul_of_nonneg_right (sub_le_sub floorBound (le_refl V)) nn
  obtain ⟨root,near,least,_⟩ := NewtonHybridIsolation.isolate_disk hp nn
    (fun z hz => (disk z (hz.trans small.le)).1) safe paidSmall
    (fun z hz j hj lt _ => (disk z (hz.trans small.le)).2 j hj lt)
  obtain ⟨other,_,_,only⟩ := NewtonHybridIsolation.isolate_disk hp hu.le
    (fun z hz => (disk z hz).1) safe room.le
    (fun z hz j hj lt _ => (disk z hz).2 j hj lt)
  have eq := only root ((norm_sub_rev root b).le.trans (near.trans small.le)) least.2.1
  subst other
  exact ⟨⟨hp,(sub_pos.mpr safe).trans_le greater,by rwa [mul_comm] at close,r.earlier⟩,
    small,root,near,least,only⟩

/-- If a bound goes missing inside a return block, its contribution to
the budget cannot be inferred from the endpoint alone. -/
theorem rejects_earlier (accepted : Validated b p u) (hu : 0 ≤ u)
    (jpos : 0 < j) (jp : j < p) : orbit b j ≠ 0 := by
  have no := accepted.2.2.2 j jpos jp
  intro zero
  rw [zero,norm_zero] at no
  exact (not_lt_of_ge (mul_nonneg hu (norm_nonneg _))) no


/-- The GPU or CPU observation of one nonzero component reserves half
of its leading power of two for uncertainty. -/
theorem head_gap {x y : ℂ} (head : 2*L ≤ ‖x‖) (error : ‖x-y‖ < L) : L ≤ ‖y‖ := by
  linarith only [head,error,via x y]

/-- A prefix disk of mass M has no constant term. At normalized size
rho at most one half the new magnitude is at most U + M/2. The
precomputed maximum of 2M/L protects half the original positive gap. -/
theorem translated_gap {x y : ℂ} {M ρ K : ℝ}
    (lower : L ≤ ‖x‖) (upper : ‖x‖ ≤ U) (pos : 0 < L)
    (mass : 0 ≤ M) (ratio : 0 ≤ ρ) (small : ρ ≤ 1/2)
    (travel : ‖x-y‖ ≤ M*ρ) (stored : 2*M ≤ K*L) (fits : K*ρ < 1) :
    L/2 ≤ ‖y‖ ∧ ‖y‖ ≤ U+M/2 := by
  constructor
  · linarith only [lower,travel,via x y,mul_le_mul_of_nonneg_right stored ratio,
      mul_lt_mul_of_pos_right fits pos]
  · have t := via y x
    rw [norm_sub_rev] at t
    linarith only [t,travel,upper,mul_le_mul_of_nonneg_left small mass]

/-- Each interior acts by G ↦ A G + B and S ↦ S + C G + D.
The empty case, append and application include outward slack. -/
structure Summary where
  A : ℝ
  B : ℝ
  C : ℝ
  D : ℝ
  positive : 0 ≤ A ∧ 0 ≤ B ∧ 0 ≤ C ∧ 0 ≤ D

def Summary.gain (f : Summary) (g : ℝ) := f.A*g+f.B
def Summary.cost (f : Summary) (g : ℝ) := f.C*g+f.D
def Summary.empty : Summary := ⟨1,0,0,0,by norm_num⟩

/-- A stored row may overestimate both the slope and the running sum. -/
theorem Budget.inflate (w : Budget a i G S) (more : G ≤ H) (extra : S ≤ T)
    (advanced : 1 < i) : Budget a i H T := by
  cases w with
  | first => omega
  | more prev gap lower upper gain paid =>
    exact .more prev gap lower upper (gain.trans more) (paid.trans extra)

/-- The predicate composes with any incoming budget. A summary does
not depend on the derivative or the precision at its next use. -/
def Carries (a : ℂ) (i j : ℕ) (f : Summary) :=
  ∀ {g s : ℝ}, Budget a i g s → Budget a j (f.gain g) (s + f.cost g)

theorem begin_block (a : ℂ) (i : ℕ) : Carries a i i .empty := by
  intro g s w
  simpa [Summary.empty,Summary.gain,Summary.cost] using w

theorem append_block {f f' : Summary} (q : Carries a i j f)
    (pos : 0 < L) (lower : L ≤ ‖orbit a j‖) (upper : ‖orbit a j‖ ≤ U)
    (wa : 2*U*f.A ≤ f'.A) (wb : 2*U*f.B+1 ≤ f'.B)
    (wc : f.C+f.A/(2*L) ≤ f'.C) (wd : f.D+f.B/(2*L) ≤ f'.D) :
    Carries a i (j+1) f' := by
  intro g s w
  have hg := w.positive.2.1.le
  apply Budget.more (q w) pos lower upper
  · unfold Summary.gain
    linarith only [mul_le_mul_of_nonneg_right wa hg,wb]
  · unfold Summary.gain Summary.cost
    rw [add_div, mul_div_right_comm]
    linarith only [mul_le_mul_of_nonneg_right wc hg,wd]

theorem use_block {f : Summary} (q : Carries a i j f)
    (w : Budget a i G S) (length : 1 < j)
    (gain : f.gain G ≤ H) (cost : S + f.cost G ≤ T) : Budget a j H T :=
  (q w).inflate gain cost length


variable {choice : Choice} {bits k : ℕ} {used : List Engine} {x : Jet} {e : Radii}

/-- A receipt for the computation of the actual linear residual. The
MPIR product and difference may both round. No exact subtraction of
the stored coordinates is assumed. -/
structure ResidualReceipt (a b : ℂ) (bits : ℕ) (x : Jet) (e : Radii) (G S : ℝ) where
  delta : ℂ
  copyError : ℝ
  copy : ‖(a-b) - delta‖ ≤ copyError
  displacement : ℝ
  travel : ‖delta‖ + copyError ≤ displacement
  linear : ℝ
  charged : ‖x.z - x.d * delta‖ + (e.z + e.d*displacement + ‖x.d‖*copyError) ≤ linear
  floor : ℝ
  separated : floor + e.d ≤ ‖x.d‖
  reserve : 8*S*(displacement + (2:ℝ)⁻¹ ^ bits) < 1
  finalTest : linear + 4*G*S*(displacement + (2:ℝ)⁻¹ ^ bits)^2 <
    ((2:ℝ)⁻¹ ^ bits)*floor

/-- Connect the actual Hierarchical path, including its trained jumps,
tables and heterogeneous arithmetic, to the terminal acceptance gate. -/
theorem stored (trail : Trail choice bits a 0 p used k x e)
    (budget : Budget a p G S) (r : ResidualReceipt a b bits x e G S) :
    Located b p ((2:ℝ)⁻¹ ^ bits)
      ((r.linear+2*G*S*r.displacement^2)/(r.floor-4*G*S*(r.displacement+(2:ℝ)⁻¹ ^ bits))) := by
  obtain ⟨value,slope,_⟩ := trail.path.sound
  change ‖x.z - orbit a p‖ ≤ e.z at value
  change ‖x.d - exactDerivative a p‖ ≤ e.d at slope
  have dz : ‖a-b‖ ≤ r.displacement := by
    linarith only [via (a-b) r.delta,r.copy,r.travel]
  apply budget.accept (by positivity) (by rwa [norm_sub_rev] : ‖b-a‖ ≤ r.displacement)
    r.reserve _ _ r.finalTest
  · rw [show orbit a p - exactDerivative a p * (a-b) =
      (x.z - x.d*r.delta) + ((orbit a p - x.z) +
        (x.d - exactDerivative a p)*(a-b) + x.d*(r.delta-(a-b))) by ring]
    refine (norm_add_le _ _).trans ((add_le_add le_rfl ?_).trans r.charged)
    refine (norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add ?_ ?_)) ?_)
    · rwa [norm_sub_rev]
    · rw [norm_mul]
      exact mul_le_mul slope dz (norm_nonneg _) ((norm_nonneg _).trans slope)
    · rw [norm_mul,norm_sub_rev]
      exact mul_le_mul_of_nonneg_left r.copy (norm_nonneg _)
  · linarith only [r.separated,slope,via x.d (exactDerivative a p)]



/-- Construct the final receipt directly from the two rounded complex
operations in ProvesStoredResidual. The product disk charges the input
cross term just once, through (‖D‖ + e.d) * copyError. The implementation
may have rounded the upper bound on the displacement further outward. -/
theorem rounded_end {δ product residual : ℂ} {copyError mulError subError linear floor : ℝ}
    (trail : Trail choice bits a 0 p used k x e) (budget : Budget a p G S)
    (copy : ‖(a-b) - δ‖ ≤ copyError) (travel : ‖δ‖ + copyError ≤ h)
    (mul : ‖product - x.d * δ‖ ≤ mulError)
    (sub : ‖(x.z - product) - residual‖ ≤ subError)
    (upper : ‖residual‖ + (subError + (e.z + (mulError +
      ((‖x.d‖ + e.d)*copyError + ‖δ‖*e.d)))) ≤ linear)
    (head : 2*floor ≤ ‖x.d‖) (gap : e.d < floor)
    (reserve : 8*S*(h + (2:ℝ)⁻¹ ^ bits) < 1)
    (test : linear + 4*G*S*(h + (2:ℝ)⁻¹ ^ bits)^2 <
      ((2:ℝ)⁻¹ ^ bits)*floor) :
    Isolated b p ((2:ℝ)⁻¹ ^ bits) := by
  obtain ⟨_,g,s⟩ := budget.positive
  have copyPos := (norm_nonneg _).trans copy
  have movePos : 0 ≤ ‖δ‖ + copyError := by positivity
  have parts : ‖x.z - x.d * δ‖ ≤ ‖residual‖ + subError + mulError := by
    rw [show x.z - x.d * δ = (residual + ((x.z - product) - residual)) +
      (product - x.d * δ) by ring]
    exact (norm_add_le _ _).trans
      (add_le_add ((norm_add_le _ _).trans (add_le_add le_rfl sub)) mul)
  have grow := mul_le_mul_of_nonneg_left
    (add_le_add travel (le_refl ((2:ℝ)⁻¹ ^ bits))) (show 0 ≤ 8*S by positivity)
  have radius := add_le_add travel (le_refl ((2:ℝ)⁻¹ ^ bits))
  have sq := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) radius 2)
    (show 0 ≤ 4*G*S by positivity)
  exact (stored trail budget
    ⟨δ,copyError,copy,‖δ‖+copyError,le_rfl,linear,by linarith only [parts,upper],
      floor,by linarith only [head,gap],grow.trans_lt reserve,
      (add_le_add le_rfl sq).trans_lt test⟩).isolated

/-- Interior row k+1 of a jump starting at s. Enclose against an old
prefix at a, allowing both the entrance square and a parameter change.
The normalized input rho scales *every* interior bound. In particular
this argument is independent of the polynomial degree and also covers
accepted divided differences. -/
theorem interior {s n : ℕ} {M Z : ℕ → ℝ} {R ρ : ℝ}
    (domain : 0 ≤ R) (ratio : 0 ≤ ρ) (small : ρ ≤ 1)
    (entrance : ‖orbit b s‖^2 ≤ R * ρ) (offset : ‖a-b‖ ≤ R * ρ)
    (initial : 2*R ≤ M 0)
    (base : ∀ j < n, ‖orbit a (j+1)‖ ≤ Z j)
    (step : ∀ j < n, (2 * Z j + M j) * M j + R ≤ M (j+1)) :
    0 ≤ M n ∧ ‖orbit a (n+1) - orbit b (s+(n+1))‖ ≤ M n * ρ := by
  induction n with
  | zero =>
    refine ⟨le_trans (by positivity) initial, ?_⟩
    simp only [orbit]
    rw [show (0:ℂ)^2 + a - (orbit b s ^ 2 + b) = (a-b) - orbit b s ^ 2 by ring]
    refine (norm_sub_le _ _).trans ?_
    rw [norm_pow]
    linarith only [entrance,offset,mul_le_mul_of_nonneg_right initial ratio]
  | succ n ih =>
    obtain ⟨mp,prev⟩ := ih (fun j hj => base j (by omega)) (fun j hj => step j (by omega))
    have top := base n (by omega)
    have zp := (norm_nonneg _).trans top
    have next := step n (by omega)
    refine ⟨le_trans (by positivity) next, ?_⟩
    rw [Nat.add_succ s, show orbit a (n+1+1) = orbit a (n+1)^2+a by rw [orbit],
      show orbit b (s+(n+1)+1) = orbit b (s+(n+1))^2+b by rw [orbit], add_sub_add_comm]
    refine (norm_add_le _ _).trans ((add_le_add (square_disk top prev) offset).trans ?_)
    have sub := mul_le_of_le_one_right mp small
    have shrink := mul_le_mul_of_nonneg_right (add_le_add_right sub (2*Z n)) (mul_nonneg mp ratio)
    linarith only [shrink,mul_le_mul_of_nonneg_right next ratio]


/-- What Enclose must retain about its one precomputed transfer. Row j
here refers to Z_(j+1) of the stored critical prefix. No bound on the
last endpoint is required for the interior. The same data can be applied
at a different entrance, derivative, precision or parameter. -/
structure Enclosure (a : ℂ) (n : ℕ) where
  radius : ℝ
  upper : ℕ → ℝ
  gap : ℕ → ℝ
  mass : ℕ → ℝ
  relative : ℝ
  map : ℕ → Summary
  domain : 0 ≤ radius
  initial : 2*radius ≤ mass 0
  start : map 0 = Summary.empty
  base : ∀ j < n, ‖orbit a (j+1)‖ ≤ upper j
  positive : ∀ j < n, 0 < gap j
  lower : ∀ j < n, gap j ≤ ‖orbit a (j+1)‖
  move : ∀ j < n, (2 * upper j + mass j) * mass j + radius ≤ mass (j+1)
  peak : ∀ j < n, 2 * mass j ≤ relative * gap j
  row : ∀ j < n, let g := 2 * (upper j + mass j / 2)
                  let x := map j
                  let y := map (j+1)
                  g*x.A ≤ y.A ∧ g*x.B+1 ≤ y.B ∧
                  x.C+x.A/gap j ≤ y.C ∧ x.D+x.B/gap j ≤ y.D

/-- Compose the displacement estimate, borrowed gaps and four stored
affine coefficients. The dispatcher only checks one maximum at use time.
In particular the premises do not assume lower bounds along the new
interior, or access to new interior samples. -/
theorem Enclosure.transfer {n s : ℕ} (v : Enclosure a n) {ρ : ℝ}
    (ratio : 0 ≤ ρ) (small : ρ ≤ 1/2) (fits : v.relative*ρ < 1)
    (entrance : ‖orbit b s‖^2 ≤ v.radius * ρ) (offset : ‖a-b‖ ≤ v.radius * ρ) :
    Carries b (s+1) (s+n+1) (v.map n) := by
  suffices each : ∀ j ≤ n, Carries b (s+1) (s+j+1) (v.map j) from
    fun {_ _} prev => each n le_rfl prev
  intro j hj
  induction j with
  | zero => rw [v.start]; exact begin_block b (s+1)
  | succ j ih =>
    have hj' : j < n := hj
    obtain ⟨pos,drift⟩ := interior (n := j) (Z := v.upper) (M := v.mass) v.domain ratio
      (by linarith only [small]) entrance offset v.initial
      (fun k hk => v.base k (hk.trans hj')) (fun k hk => v.move k (hk.trans hj'))
    obtain ⟨lo,hi⟩ := translated_gap (v.lower j hj') (v.base j hj') (v.positive j hj')
      pos ratio small drift (v.peak j hj') fits
    rw [← Nat.add_assoc] at lo hi
    obtain ⟨wa,wb,wc,wd⟩ := v.row j hj'
    have gap := v.positive j hj'
    have half : 2 * (v.gap j / 2) = v.gap j := by ring
    intro g t prev
    exact append_block (ih hj'.le) (by positivity) lo hi wa wb
      (by rwa [half]) (by rwa [half]) prev

/-- A conditional forecast for changing block lengths. X bounds the
squared *actual* entrance at the new parameter, and the budget covers
all rows through s. The planner can chain this witness without seeing
the next orbit. The runtime can instead use a tighter observed endpoint. -/
def Entrance (b : ℂ) (s : ℕ) (X G S : ℝ) : Prop :=
  ‖orbit b s‖^2 ≤ X ∧ Budget b (s+1) G S

/-- A nonterminal block may be followed by a different length trained
at a different parameter. Interior coverage uses the stored maximum.
Only the old endpoint needs one more positive gap. The outgoing squared
radius, slope and variation sum may all be rounded up. -/
theorem Entrance.follow {s n : ℕ} {X Y ρ P Q : ℝ}
    (prior : Entrance b s X G S) (v : Enclosure a n) (pos : 0 < n)
    (ratio : 0 ≤ ρ) (small : ρ ≤ 1/2) (fits : v.relative*ρ < 1)
    (inside : X ≤ v.radius*ρ) (offset : ‖a-b‖ ≤ v.radius*ρ)
    (base : ‖orbit a (n+1)‖ ≤ U) (gap : L ≤ ‖orbit a (n+1)‖)
    (clear : v.mass n * ρ < L/2)
    (squared : (U+v.mass n*ρ)^2 ≤ Y)
    (gain : (v.map n).gain G ≤ H) (cost : S+(v.map n).cost G ≤ T)
    (step : 2*(U+v.mass n*ρ)*H+1 ≤ P) (paid : T+H/L ≤ Q) :
    Entrance b (s+(n+1)) Y P Q := by
  have input := prior.1.trans inside
  obtain ⟨nonneg,move⟩ := interior v.domain ratio (by linarith only [small]) input
    offset v.initial v.base v.move
  have lo : L/2 ≤ ‖orbit b (s+(n+1))‖ := by
    linarith only [via (orbit a (n+1)) (orbit b (s+(n+1))),gap,clear,move]
  have hi : ‖orbit b (s+(n+1))‖ ≤ U + v.mass n*ρ := by
    have h := via (orbit b (s+(n+1))) (orbit a (n+1))
    rw [norm_sub_rev] at h
    linarith only [h,move,base]
  have covered := use_block (v.transfer ratio small fits input offset)
    prior.2 (by omega) gain cost
  refine ⟨(pow_le_pow_left₀ (norm_nonneg _) hi 2).trans squared, ?_⟩
  rw [← Nat.add_assoc] at lo hi ⊢
  exact .more covered ((mul_nonneg nonneg ratio).trans_lt clear) lo hi step
    (by rwa [show 2*(L/2) = L by ring])

/-- The last block needs no lower bound on its own endpoint. It can
land exactly at zero. No future observed interior is a hypothesis. -/
theorem Entrance.last {s n : ℕ} {X ρ : ℝ}
    (prior : Entrance b s X G S) (v : Enclosure a n) (pos : 0 < n)
    (ratio : 0 ≤ ρ) (small : ρ ≤ 1/2) (fits : v.relative*ρ < 1)
    (inside : X ≤ v.radius*ρ) (offset : ‖a-b‖ ≤ v.radius*ρ)
    (gain : (v.map n).gain G ≤ H) (cost : S+(v.map n).cost G ≤ T) :
    Budget b (s+(n+1)) H T := by
  rw [← Nat.add_assoc]
  exact use_block (v.transfer ratio small fits (prior.1.trans inside) offset)
    prior.2 (by omega) gain cost

/-- A continuous traversal has consumed exactly the first i rows.
An interior skips n positive indices after s. Its endpoint is consumed
by a separate observation unless it is the final row. A checkpoint with
a missing prefix has no constructor for beginning at a positive index. -/
inductive Covered (b : ℂ) : ℕ → ℝ → ℝ → Prop
  | initial : Covered b 0 1 0
  | ordinary {s : ℕ} {g t h w l u : ℝ} {z : ℂ}
      (prev : Covered b s g t) (pos : 0 < l)
      (head : 2*l ≤ ‖z‖) (error : ‖z - orbit b (s+1)‖ < l)
      (upper : ‖orbit b (s+1)‖ ≤ u)
      (gain : 2*u*g+1 ≤ h) (cost : t+g/(2*l) ≤ w) : Covered b (s+1) h w
  | skip {s n : ℕ} {g t h w ρ : ℝ} {a : ℂ}
      (prev : Covered b s g t) (block : Enclosure a n) (positive : 0 < n)
      (ratio : 0 ≤ ρ) (small : ρ ≤ 1/2) (fits : block.relative*ρ < 1)
      (entrance : ‖orbit b s‖^2 ≤ block.radius*ρ) (offset : ‖a-b‖ ≤ block.radius*ρ)
      (gain : (block.map n).gain g ≤ h) (cost : t+(block.map n).cost g ≤ w) :
      Covered b (s+n) h w

theorem Covered.budget (evidence : Covered b i G S) : Budget b (i+1) G S := by
  induction evidence with
  | initial => exact .first
  | ordinary _ pos head error upper gain cost ih =>
    exact .more ih pos (head_gap head error) upper gain cost
  | skip _ block positive ratio small fits entrance offset gain cost ih =>
    exact use_block (block.transfer ratio small fits entrance offset) ih (by omega) gain cost

/-- Certification from the sequence the producer actually reports. A
stored period of one has no preceding rows, so the empty case works too. -/
theorem Covered.publish (evidence : Covered a i G S)
    (trail : Trail choice bits a 0 (i+1) used k x e) (r : ResidualReceipt a b bits x e G S) :
    Isolated b (i+1) ((2:ℝ)⁻¹ ^ bits) :=
  (stored trail evidence.budget r).isolated


/-- Sign of the exact squared-norm comparison at a divisor. The factors
are in the same order as the finite readout. -/
def comparison (b : ℂ) (bits j : ℕ) : ℝ :=
  ‖orbit b j‖^2 * (2:ℝ)^(2*bits) - ‖exactDerivative b j‖^2

theorem Validated.sign (ok : Validated b p ((2:ℝ)⁻¹ ^ bits)) (listed : Listed p j) :
    if j = p then comparison b bits j < 0 else 0 < comparison b bits j := by
  obtain ⟨pos,dvd⟩ := (divisors ok.1).mp listed
  have scaled : ‖orbit b j‖^2 * (2:ℝ)^(2*bits) = (‖orbit b j‖ * (2:ℝ)^bits)^2 := by
    rw [Nat.mul_comm 2 bits, pow_mul, mul_pow]
  unfold comparison
  rw [scaled]
  split
  · next eq =>
      subst j
      have bound := ok.2.2.1
      rw [inv_pow, ← div_eq_inv_mul, lt_div_iff₀ (by positivity)] at bound
      exact sub_neg.mpr ((sq_lt_sq₀ (by positivity) (norm_nonneg _)).mpr bound)
  · next ne =>
      have bound := ok.2.2.2 j pos (lt_of_le_of_ne (Nat.le_of_dvd ok.1 dvd) ne)
      rw [inv_pow, ← div_eq_inv_mul, div_lt_iff₀ (by positivity)] at bound
      exact sub_pos.mpr ((sq_lt_sq₀ (norm_nonneg _) (by positivity)).mpr bound)

/-- Connect the mathematical discharge to the existing guard without
identifying GPU, MPIR and exact arithmetic. A finite scan agrees whenever
its error in the signed comparison is smaller than the strict margin.
This includes an exact scan. Close finite comparisons need not agree. -/
theorem Validated.scan {guard : Guard} {point : Jet}
    (ok : Validated b p ((2:ℝ)⁻¹ ^ bits)) (listed : Listed p j)
    (nonneg : 0 ≤ (guard.read point).value ∧ 0 ≤ (guard.read point).slope)
    (zeroZ : point.z = 0 → (guard.read point).value = 0)
    (zeroD : point.d = 0 → (guard.read point).slope = 0)
    (error : |(guard.read point).value * (2:ℝ)^(2*bits) -
        (guard.read point).slope - comparison b bits j| < |comparison b bits j|) :
    Test guard bits p j point := by
  have sign := ok.sign listed
  have positive := mul_nonneg nonneg.1 (show (0:ℝ) ≤ 2^(2*bits) by positivity)
  unfold Test
  split
  · next h =>
      rw [ite_eq_left h] at sign
      rw [abs_of_neg sign, abs_lt] at error
      have strict : (guard.read point).value * (2:ℝ)^(2*bits) < (guard.read point).slope :=
        by linarith only [error.2]
      have slope := positive.trans_lt strict
      exact ⟨fun eq => slope.ne' (zeroD eq),slope,strict.le⟩
  · next h =>
      rw [ite_eq_right h] at sign
      rw [abs_of_pos sign, abs_lt] at error
      have strict : (guard.read point).slope < (guard.read point).value * (2:ℝ)^(2*bits) :=
        by linarith only [error.1]
      refine ⟨?_,fun small => strict.not_ge small.2⟩
      intro eq
      rw [zeroZ eq,zero_mul] at strict
      exact strict.not_ge nonneg.2

open NewtonHybridSolve NewtonHybridCorrection NewtonHierarchicalPath NewtonHierarchicalWork
open NewtonHierarchicalSolver NewtonHierarchicalCorrection

variable {es : List Engine} {seed c result : ℂ} {radiusSq : ℝ} {g : Guard}
  {n len : ℕ} {phase : Phase} {rs : List Report}

/-- Publication by the continuous bound can retain the old coordinate
or apply one final charged correction. In the second case its rounding
cost is covered like all earlier corrections. -/
inductive Last (a : ℂ) (x : Jet) (e : Radii) : ℕ → ℂ → List Report → Prop where
  | same {n : ℕ} : Last a x e n a []
  | move {n : ℕ} {b q : ℂ} {m : Method} {tol : ℝ}
      (separated : 0 < margin m x e)
      (paid : ‖(a-b)-q‖ + cost m x e q / margin m x e ≤ tol) :
      Last a x e (n+1) b [⟨m,a,b,tol⟩]

/-- Same retry edges, finite arithmetic and accounting as Solve. Only
a continuous terminal traversal can replace the scan. A partial resume
cannot simply assert that its missing earlier rows were separated. -/
inductive Bounded (choice : Choice) (g : Guard) (seed : ℂ) (radiusSq : ℝ) (bits p : ℕ) :
    ℕ → Phase → ℂ → ℕ → List Report → List Engine → ℂ → Prop where
  | finish {n k : ℕ} {a b : ℂ} {u : Phase} {rs : List Report} {used : List Engine}
      {x : Jet} {e : Radii} {G S : ℝ}
      (allowed : u = .mapped ∨ u = .rebuilt) (within : g.distanceSq seed b ≤ radiusSq)
      (trail : Trail choice bits a 0 p used k x e) (charged : Last a x e n b rs)
      (history : ∃ i, p = i+1 ∧ Covered a i G S) (r : ResidualReceipt a b bits x e G S) :
      Bounded choice g seed radiusSq bits p n u a 1 rs used b
  | retry {n len : ℕ} {u v : Phase} {a result : ℂ} {rs : List Report} {es : List Engine}
      (edge : Edge n u n v) (discarded : List (Receipt choice bits))
      (rest : Bounded choice g seed radiusSq bits p n v a len rs es result) :
      Bounded choice g seed radiusSq bits p n u a (len+1) rs (discarded.map Receipt.engine ++ es) result
  | ordinary {n len : ℕ} {u v : Phase} {a next result : ℂ} {rs : List Report} {es : List Engine}
      (plain : u = .ordinary ∨ u = .validation)
      (edge : Edge (n+1) u n v) (within : g.distanceSq seed next ≤ radiusSq)
      (attempt : List (Receipt choice bits))
      (rest : Bounded choice g seed radiusSq bits p n v next len rs es result) :
      Bounded choice g seed radiusSq bits p (n+1) u a (len+1) rs (attempt.map Receipt.engine ++ es) result
  | hierarchical {n len start k : ℕ} {u v : Phase} {a next result q : ℂ} {rs : List Report}
      {used es : List Engine} {x : Jet} {e : Radii} {m : Method} {tol : ℝ}
      (edge : Edge (n+1) u n v) (within : g.distanceSq seed next ≤ radiusSq)
      (trail : Trail choice bits a start p used k x e) (separated : 0 < margin m x e)
      (paid : ‖(a-next)-q‖ + cost m x e q / margin m x e ≤ tol)
      (rest : Bounded choice g seed radiusSq bits p n v next len rs es result) :
      Bounded choice g seed radiusSq bits p (n+1) u a (len+1) (⟨m,a,next,tol⟩ :: rs) (used ++ es) result

theorem Bounded.manual {engine : Engine}
    (s : Bounded (.pin engine) g seed radiusSq bits p n phase c len rs es result) :
    ∀ actual ∈ es, actual = engine := by
  induction s with
  | finish _ _ t _ _ _ => exact t.manual
  | retry _ _ _ ih | ordinary _ _ _ _ _ ih =>
    intro actual h
    rcases List.mem_append.mp h with here | later
    · obtain ⟨r,_,rfl⟩ := List.mem_map.mp here
      exact r.pinned
    · exact ih _ later
  | hierarchical _ _ t _ _ _ ih =>
    intro actual h
    rcases List.mem_append.mp h with here | later
    · exact t.manual _ here
    · exact ih _ later


theorem Bounded.sound (s : Bounded choice g seed radiusSq bits p n phase c len rs es result) :
    g.distanceSq seed result ≤ radiusSq ∧ Isolated result p ((2:ℝ)⁻¹ ^ bits) ∧
    (∀ r ∈ rs, Reliable p r ∧ g.distanceSq seed r.after ≤ radiusSq) ∧
    rs.length ≤ n ∧ len ≤ budget n phase := by
  induction s with
  | finish allowed within trail charged history r =>
    obtain ⟨i,eq,coverage⟩ := history
    subst p
    have cert := coverage.publish trail r
    refine ⟨within,cert,?_,?_,?_⟩
    · cases charged with
      | same => simp
      | move sep paid =>
        intro report mem
        obtain rfl := List.mem_singleton.mp mem
        exact ⟨update trail.path sep paid,within⟩
    · cases charged <;> simp
    · rcases allowed with rfl | rfl <;> simp [budget,Phase.fuel]
  | retry edge _ _ ih =>
    exact ⟨ih.1,ih.2.1,ih.2.2.1,ih.2.2.2.1,ih.2.2.2.2.trans_lt (decreases edge)⟩
  | ordinary _ edge _ _ _ ih =>
    exact ⟨ih.1,ih.2.1,ih.2.2.1,Nat.le_succ_of_le ih.2.2.2.1,
      ih.2.2.2.2.trans_lt (decreases edge)⟩
  | hierarchical edge within t sep paid _ ih =>
    refine ⟨ih.1,ih.2.1,?_,Nat.succ_le_succ ih.2.2.2.1,ih.2.2.2.2.trans_lt (decreases edge)⟩
    intro r h
    rcases List.mem_cons.mp h with rfl | later
    · exact ⟨update t.path sep paid,within⟩
    · exact ih.2.2.1 _ later

/-- Both publication routes have an explicit obligation. A numerical
scan at a finite precision is not assumed to decide a strict inequality
on the exact orbit. Conversely the bound does not predict what that scan
would round to. The shared promises hold whichever route succeeds. -/
def Finished (choice : Choice) (g : Guard) (seed result : ℂ) (radiusSq : ℝ) (bits p len : ℕ)
    (rs : List Report) (es : List Engine) :=
  Bounded choice g seed radiusSq bits p 32 .mapped seed len rs es result ∨
  Solve choice g seed radiusSq bits p 32 .mapped seed len rs es result

def Postcondition (choice : Choice) (g : Guard) (seed result : ℂ) (radiusSq : ℝ) (bits p len : ℕ)
    (rs : List Report) (es : List Engine) :=
  g.distanceSq seed result ≤ radiusSq ∧
  (∀ r ∈ rs, Reliable p r ∧ g.distanceSq seed r.after ≤ radiusSq) ∧
  rs.length ≤ 32 ∧ len ≤ 198 ∧
  (∀ engine, choice = .pin engine → ∀ actual ∈ es, actual = engine) ∧
  (Isolated result p ((2:ℝ)⁻¹ ^ bits) ∨
    Contract choice g seed result radiusSq bits p len rs es)

theorem end_to_end (s : Finished choice g seed result radiusSq bits p len rs es) :
    Postcondition choice g seed result radiusSq bits p len rs es := by
  rcases s with bounded | scanned
  · obtain ⟨inside,cert,reports,steps,limit⟩ := bounded.sound
    refine ⟨inside,reports,steps,limit,?_,Or.inl cert⟩
    rintro engine rfl
    exact bounded.manual
  · have complete := NewtonHierarchicalOptions.end_to_end scanned
    obtain ⟨inside,_,_,reports,steps,limit,pinned,_⟩ := complete
    exact ⟨inside,reports,steps,limit,pinned,Or.inr (NewtonHierarchicalOptions.end_to_end scanned)⟩


/-- CPU validation can leave the second derivative uncomputed. For any
start and any initialization the observed value and slope are identical
to those of the full row at every divisor. No condition on the curvature
function is needed. -/
theorem omit_curvature (rows : ℕ → CpuRow) (c : ℂ) (start count : ℕ)
    (x y : Jet) (value : x.z = y.z) (slope : x.d = y.d) :
    let a := runSteps (fun i => (rows i).serial c) start count x
    let b := runSteps (fun i => ({rows i with curvature := fun _ => 0} : CpuRow).serial c)
      start count y
    a.z = b.z ∧ a.d = b.d := by
  induction count with
  | zero => exact ⟨value,slope⟩
  | succ n ih =>
    dsimp only [runSteps]
    simp only [CpuRow.serial,ih.1,ih.2, and_self]

theorem same_scan {x y : Jet}
    (reading : ∀ v w : Jet, v.z = w.z → v.d = w.d → g.read v = g.read w)
    (same : x.z = y.z ∧ x.d = y.d) :
    Test g bits p j x ↔ Test g bits p j y := by
  simp only [Test,Final,ShortClear,reading x y same.1 same.2,same.1,same.2]

theorem auto (s : Finished .auto g seed result radiusSq bits p len rs es) :
    Postcondition .auto g seed result radiusSq bits p len rs es := end_to_end s

theorem st (s : Finished (.pin .st) g seed result radiusSq bits p len rs es) :
    Postcondition (.pin .st) g seed result radiusSq bits p len rs es := end_to_end s

theorem mt (s : Finished (.pin .team) g seed result radiusSq bits p len rs es) :
    Postcondition (.pin .team) g seed result radiusSq bits p len rs es := end_to_end s

theorem direct (s : Finished (.pin .gpuDirect) g seed result radiusSq bits p len rs es) :
    Postcondition (.pin .gpuDirect) g seed result radiusSq bits p len rs es := end_to_end s

theorem ntt (s : Finished (.pin .ntt) g seed result radiusSq bits p len rs es) :
    Postcondition (.pin .ntt) g seed result radiusSq bits p len rs es := end_to_end s

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalValidation
