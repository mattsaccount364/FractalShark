module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelWitness
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Independent disk oracle in TestLAAccuracy. A span proves every
strictly positive prefix through its endpoint stays in the closed
open radius-2 disk. An overlapping final test gives no certificate. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelBlocks

structure Ball where
  center : ℂ
  radius : ℝ
  positive : 0 ≤ radius

def Ball.has (b : Ball) (x : ℂ) := ‖x-b.center‖ ≤ b.radius
noncomputable def Ball.top (b : Ball) := ‖b.center‖ + b.radius

theorem magnitude {x : ℂ} {b : Ball} (h : b.has x) : ‖x‖ ≤ b.top :=
  Renderer.inside h le_rfl

theorem sum {x y : ℂ} {a b c : Ball} (hx : a.has x) (hy : b.has y)
    (round : a.radius+b.radius+‖a.center+b.center-c.center‖ ≤ c.radius) :
    c.has (x+y) := by
  unfold Ball.has at *
  rw [show x+y-c.center = (x-a.center+(y-b.center))+(a.center+b.center-c.center) by ring]
  exact (norm_add_le _ _).trans ((add_le_add_left
    ((norm_add_le _ _).trans (add_le_add hx hy)) _).trans round)

theorem product {x y : ℂ} {a b c : Ball} (hx : a.has x) (hy : b.has y)
    (round : a.top*b.radius+b.top*a.radius - b.radius*a.radius +
      ‖a.center*b.center-c.center‖ ≤ c.radius) :
    c.has (x*y) := by
  have h := magnitude hx
  unfold Ball.has at *
  rw [show x*y-c.center = (x*(y-b.center)+b.center*(x-a.center))+
     (a.center*b.center-c.center) by ring]
  refine (norm_add_le _ _).trans ?_
  have e := norm_add_le (x*(y-b.center)) (b.center*(x-a.center))
  rw [norm_mul,norm_mul] at e
  have u := mul_le_mul h hy (norm_nonneg _) ((norm_nonneg _).trans h)
  have v := mul_le_mul_of_nonneg_left hx (norm_nonneg b.center)
  unfold Ball.top at *
  nlinarith

def safePath (c : ℂ) : ℕ → ℂ → ℂ → Prop
  | 0, x, y => x = y
  | n+1, x, y => ‖x^2+c‖ < 2 ∧ safePath c n (x^2+c) y

theorem append {c x y z : ℂ} {n m : ℕ}
    (l : safePath c n x y) (r : safePath c m y z) : safePath c (n+m) x z := by
  induction n generalizing x with
  | zero => simp only [safePath] at l; simpa [l] using r
  | succ n ih =>
    rw [Nat.succ_add,safePath]
    rw [safePath] at l
    exact ⟨l.1,ih l.2⟩

structure Block where
  A : Ball
  B : Ball
  E : ℝ
  domain : ℝ

noncomputable def image (b : Block) (k h : ℝ) := b.A.top*h + b.B.top*k + b.E

def represents (b : Block) (d dc t : ℂ) :=
  ∃ a u e : ℂ, b.A.has a ∧ b.B.has u ∧ ‖e‖ ≤ b.E ∧ t = a*d+u*dc+e

theorem bound {b : Block} {d dc t : ℂ} {k h : ℝ} (r : represents b d dc t)
    (hd : ‖d‖ ≤ h) (hc : ‖dc‖ ≤ k) : ‖t‖ ≤ image b k h := by
  obtain ⟨a,u,e,ha,hu,he,rfl⟩ := r
  refine (norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans ?_) he)
  rw [norm_mul,norm_mul]
  exact add_le_add (mul_le_mul (magnitude ha) hd (norm_nonneg _) ((norm_nonneg _).trans (magnitude ha)))
    (mul_le_mul (magnitude hu) hc (norm_nonneg _) ((norm_nonneg _).trans (magnitude hu)))

-- z and w are the exact grid anchors, not claimed to be exact orbit
-- values. E pays for the local residual at every leaf.
def valid (b : Block) (k : ℝ) (C z w : ℂ) (n : ℕ) :=
  ∀ d dc : ℂ, ‖d‖ ≤ b.domain → ‖dc‖ ≤ k →
    ∃ t : ℂ, safePath (C+dc) n (z+d) (w+t) ∧ represents b d dc t

theorem leaf {b : Block} {C z w : ℂ} {k : ℝ}
    (a : ‖2*z-b.A.center‖ + b.domain ≤ b.A.radius) (one : b.B.has 1)
    (res : ‖z^2+C-w‖ ≤ b.E) (safe : ‖w‖ + image b k b.domain < 2) :
    valid b k C z w 1 := by
  intro d dc hd hc
  let t := (z+d)^2+(C+dc)-w
  have r : represents b d dc t := by
    refine ⟨2*z+d,1,z^2+C-w,?_,one,res,by dsimp [t]; ring⟩
    unfold Ball.has
    rw [show 2*z+d-b.A.center = 2*z-b.A.center+d by ring]
    exact (norm_add_le _ _).trans ((add_le_add (le_refl _) hd).trans a)
  refine ⟨t,?_,r⟩
  have eq : (z+d)^2+(C+dc) = w+t := by dsimp [t]; ring
  rw [safePath,safePath,eq]
  exact ⟨lt_of_le_of_lt ((norm_add_le _ _).trans (add_le_add (le_refl _) (bound r hd hc))) safe,rfl⟩

-- Composition domains are tested on a full disk, including parameter
-- offset and the left residual. A test on the midpoint alone is unsafe.
theorem join {l r b : Block} {C x y z : ℂ} {k : ℝ} {n m : ℕ}
    (left : valid l k C x y n) (right : valid r k C y z m)
    (sub : b.domain ≤ l.domain) (fit : image l k b.domain ≤ r.domain)
    (prod : ∀ a u, r.A.has a → l.A.has u → b.A.has (a*u))
    (affine : ∀ a u v, r.A.has a → l.B.has u → r.B.has v → b.B.has (a*u+v))
    (err : r.A.top*l.E+r.E ≤ b.E) : valid b k C x z (n+m) := by
  intro d dc hd hc
  obtain ⟨t,p,rep⟩ := left d dc (hd.trans sub) hc
  obtain ⟨v,q,out⟩ := right t dc ((bound rep hd hc).trans fit) hc
  refine ⟨v,append p q,?_⟩
  obtain ⟨a,u,e,ha,hu,he,et⟩ := rep
  obtain ⟨j,w,f,hj,hw,hf,ev⟩ := out
  refine ⟨j*a,j*u+w,j*e+f,prod j a hj ha,affine j u w hj hu hw,?_,?_⟩
  · refine (norm_add_le _ _).trans (le_trans (add_le_add ?_ hf) err)
    rw [norm_mul]
    exact mul_le_mul (magnitude hj) he (norm_nonneg _) ((norm_nonneg _).trans (magnitude hj))
  · rw [ev,et]; ring

-- A computed endpoint disk is sufficient even if it contains spurious
-- points. They cannot invalidate the checks on the true safePath.
theorem evaluate {b : Block} {D P left right sumBall output : Ball} {d dc t : ℂ}
    (rep : represents b d dc t) (hd : D.has d) (hc : P.has dc)
    (first : ∀ a x, b.A.has a → D.has x → left.has (a*x))
    (second : ∀ u x, b.B.has u → P.has x → right.has (u*x))
    (add : ∀ x y, left.has x → right.has y → sumBall.has (x+y))
    (keep : output.center = sumBall.center) (pay : sumBall.radius+b.E ≤ output.radius) :
    output.has t := by
  obtain ⟨a,u,e,ha,hu,he,rfl⟩ := rep
  have h := add _ _ (first _ _ ha hd) (second _ _ hu hc)
  unfold Ball.has at *
  rw [keep,show a*d+u*dc+e-sumBall.center = a*d+u*dc-sumBall.center+e by ring]
  exact (norm_add_le _ _).trans ((add_le_add h he).trans pay)

-- If no composable block fits, the code evaluates the quadratic and
-- adds the same local residual. At a rebase the next anchor is zero.
theorem scalar {C z w d dc : ℂ} {computed output : Ball} {e : ℝ}
    (localError : ‖z^2+C-w‖ ≤ e)
    (h : computed.has ((2*z+d)*d+dc))
    (same : output.center = computed.center)
    (pay : computed.radius+e ≤ output.radius) :
    output.has ((z+d)^2+(C+dc)-w) := by
  unfold Ball.has at *
  rw [same,show (z+d)^2+(C+dc)-w-computed.center =
    (2*z+d)*d+dc-computed.center + (z^2+C-w) by ring]
  exact (norm_add_le _ _).trans ((add_le_add h localError).trans pay)

theorem rebase {a b c : Ball} {z d : ℂ} (hz : a.has z) (hd : b.has d)
    (charge : a.radius+b.radius+‖a.center+b.center-c.center‖ ≤ c.radius) :
    c.has ((z+d)-0) := by simpa only [sub_zero] using sum hz hd charge

-- Each Euclidean component truncation costs less than one unit, so two
-- units suffice for the pair even when the components have opposite signs.
theorem trim (x y u : ℝ) (hx : |x| ≤ u) (hy : |y| ≤ u) :
    x^2 + y^2 ≤ (2*u)^2 := by
  rw [abs_le] at hx hy
  nlinarith [mul_nonneg (sub_nonneg.mpr hx.2) (show 0 ≤ u+x by linarith),
    mul_nonneg (sub_nonneg.mpr hy.2) (show 0 ≤ u+y by linarith)]

-- Any strictly positive tail of a nonnegative significand contributes
-- one unit even when its alignment distance exceeds a machine word.
theorem sticky (x k : ℕ) (h : 0 < x) (lt : x < 2^k) :
    (x+(2^k-1))/2^k = 1 := by
  apply Nat.div_eq_of_lt_le
  · omega
  · omega

def point (c : ℂ) : ℕ → ℂ → ℂ
  | 0, z => z
  | n+1, z => point c n (z^2+c)

theorem checked {c x y : ℂ} {n : ℕ} (p : safePath c n x y) :
    point c n x = y ∧ ∀ i < n, ‖(point c i x)^2+c‖ < 2 := by
  induction n generalizing x with
  | zero => exact ⟨p,by simp⟩
  | succ n ih =>
    rw [safePath] at p
    obtain ⟨a,b⟩ := ih p.2
    refine ⟨a,?_⟩
    rintro (_ | i) hi
    · exact p.1
    · exact b i (Nat.lt_of_succ_lt_succ hi)

theorem firstEscape {c x y : ℂ} {n : ℕ} {b : Ball} (p : safePath c n x y)
    (inside : b.has (y^2+c)) (outside : 2+b.radius ≤ ‖b.center‖) :
    (∀ i < n, ‖(point c i x)^2+c‖ < 2) ∧ 2 ≤ ‖(point c n x)^2+c‖ := by
  obtain ⟨a,before⟩ := checked p
  rw [a]
  refine ⟨before,?_⟩
  have u := norm_add_le (b.center - (y^2+c)) (y^2+c)
  rw [sub_add_cancel,norm_sub_rev] at u
  unfold Ball.has at inside
  linarith

theorem coordinate (lo hi i w : ℚ) (hw : 0 < w) :
    (lo+hi)/2 + (hi-lo)*(2*i-w)/(2*w) = lo+(hi-lo)/w*i := by
  field_simp
  ring

end FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelBlocks
