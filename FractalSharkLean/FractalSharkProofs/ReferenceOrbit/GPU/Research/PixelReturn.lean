module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelBlocks
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A near-critical return in TestLAAccuracy is a polynomial in u=z² and
v=dc. Fix a pixel and evaluate each homogeneous part at its exact u,v.
The proof bounds the removed ordered products and every intermediate
iterate. A return requires neither periodicity nor a trapping assumption. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelReturn
open PixelBlocks

variable {d : ℕ}

noncomputable def kept (p : Fin (d+1) → ℂ) :=
  ∑ i, ∑ j, if i.val+j.val ≤ d then p i*p j else 0

noncomputable def omitted (b : Fin (d+1) → ℝ) :=
  ∑ i, ∑ j, if i.val+j.val ≤ d then 0 else b i*b j

theorem square (p : Fin (d+1) → ℂ) (b : Fin (d+1) → ℝ) (major : ∀ i, ‖p i‖ ≤ b i) :
    ‖(∑ i, p i)^2-kept p‖ ≤ omitted b := by
  unfold kept omitted
  rw [sq,Finset.sum_mul]
  simp only [Finset.mul_sum,← Finset.sum_sub_distrib]
  refine (norm_sum_le ..).trans (Finset.sum_le_sum fun i _ => ?_)
  refine (norm_sum_le ..).trans (Finset.sum_le_sum fun j _ => ?_)
  split
  · simp
  · rw [sub_zero,norm_mul]
    exact mul_le_mul (major i) (major j) (norm_nonneg _) ((norm_nonneg _).trans (major i))

-- Squaring a disk costs the linear and quadratic terms in its radius.
-- The extra error k can represent either omitted monomials or the two
-- fixed-grid floors (parameter and iteration) of the scalar fallback.
theorem propagate {z p c next : ℂ} {r s k : ℝ} (close : ‖z-p‖ ≤ r) (size : ‖p‖ ≤ s)
    (lost : ‖p^2+c-next‖ ≤ k) :
    ‖z^2+c-next‖ ≤ (2*s+r)*r+k := by
  have top : ‖z+p‖ ≤ 2*s+r := by
    rw [show z+p = z-p+(p+p) by ring]
    linarith [norm_add_le (z-p) (p+p),norm_add_le p p]
  rw [show z^2+c-next = (z+p)*(z-p)+(p^2+c-next) by ring]
  refine (norm_add_le ..).trans (add_le_add ?_ lost)
  rw [norm_mul]
  exact mul_le_mul top close (norm_nonneg _) ((norm_nonneg _).trans top)

theorem scalar {z p c grid next : ℂ} {r s unit : ℝ} (close : ‖z-p‖ ≤ r)
    (size : ‖p‖ ≤ s) (pixel : ‖c-grid‖ ≤ 2*unit)
    (step : ‖p^2+grid-next‖ ≤ 2*unit) :
    ‖z^2+c-next‖ ≤ (2*s+r)*r+4*unit := by
  refine propagate close size ?_
  rw [show p^2+c-next = c-grid+(p^2+grid-next) by ring]
  exact (norm_add_le ..).trans (by linarith)

-- The inductive certificate is per domain, instantiated here at an
-- arbitrary member z,c. The host bounds the sums over all members by
-- coefficient magnitudes weighted by U^a V^b for each retained term.
inductive Return (z c : ℂ) : ℕ → ℂ → ℝ → Prop
  | first (safe : ‖z^2+c‖ < 2) : Return z c 1 (z^2+c) 0
  | push {n d : ℕ} {r r' : ℝ} {p : Fin (d+1) → ℂ} {b : Fin (d+1) → ℝ}
      (before : Return z c n (∑ i, p i) r)
      (major : ∀ i, ‖p i‖ ≤ b i)
      (tail : (2*(∑ i, b i)+r)*r + omitted b ≤ r')
      (safe : ‖kept p+c‖ + r' < 2) :
      Return z c (n+1) (kept p+c) r'

theorem sound {z c p : ℂ} {n : ℕ} {r : ℝ} (w : Return z c n p r) :
    ∃ y, safePath c n z y ∧ ‖y-p‖ ≤ r := by
  induction w with
  | first safe => exact ⟨_,⟨safe,rfl⟩,by simp⟩
  | @push n d r r' p b _ major tail safe ih =>
    obtain ⟨x,path,hx⟩ := ih
    have size : ‖∑ i, p i‖ ≤ ∑ i, b i :=
      (norm_sum_le ..).trans (Finset.sum_le_sum fun i _ => major i)
    have lost : ‖(∑ i, p i)^2+c-(kept p+c)‖ ≤ omitted b := by
      rw [add_sub_add_right_eq_sub]
      exact square p b major
    have close := (propagate hx size lost).trans tail
    have bound : ‖x^2+c‖ < 2 := lt_of_le_of_lt (Renderer.inside close le_rfl) safe
    exact ⟨_,append path (show safePath c 1 x (x^2+c) from ⟨bound,rfl⟩),close⟩

-- Horner evaluation encloses the retained polynomial. Its radius and
-- the uniform remainder must both be paid before the next block.
theorem chain {start z c p : ℂ} {m n : ℕ} {r : ℝ} {eval output : Ball}
    (before : safePath c m start z) (w : Return z c n p r)
    (horner : eval.has p) (same : output.center = eval.center)
    (charge : r+eval.radius ≤ output.radius) :
    ∃ y, safePath c (m+n) start y ∧ output.has y := by
  obtain ⟨y,safe,close⟩ := sound w
  refine ⟨y,append before safe,?_⟩
  unfold Ball.has
  rw [same,show y-eval.center = y-p+(p-eval.center) by ring]
  exact (norm_add_le ..).trans ((add_le_add close horner).trans charge)

-- Two successful passes on the same exact pixel cannot disagree even
-- when they partition the walk differently or one is entirely scalar.
def Decided (c : ℂ) (cap count : ℕ) :=
  count ≤ cap ∧ (∀ i < count, ‖(point c i 0)^2+c‖ < 2) ∧
    (count < cap → 2 ≤ ‖(point c count 0)^2+c‖)

theorem agree {c : ℂ} {cap a b : ℕ} (ha : Decided c cap a) (hb : Decided c cap b) : a = b := by
  rcases lt_trichotomy a b with lt | eq | gt
  · exact False.elim ((ha.2.2 (lt.trans_le hb.1)).not_gt (hb.2.1 a lt))
  · exact eq
  · exact False.elim ((hb.2.2 (gt.trans_le ha.1)).not_gt (ha.2.1 b gt))

theorem capped {c y : ℂ} {cap : ℕ} (all : safePath c cap 0 y) : Decided c cap cap :=
  ⟨le_rfl,(checked all).2,fun h => (Nat.lt_irrefl _ h).elim⟩

theorem escaped {c x : ℂ} {cap n : ℕ} {b : Ball} (before : safePath c n 0 x)
    (last : b.has (x^2+c)) (outside : 2+b.radius ≤ ‖b.center‖) (lt : n < cap) :
    Decided c cap n :=
  ⟨lt.le,(firstEscape before last outside).1,fun _ => (firstEscape before last outside).2⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelReturn
