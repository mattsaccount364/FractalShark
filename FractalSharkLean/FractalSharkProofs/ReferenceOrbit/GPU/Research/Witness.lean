module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Control
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Integer triangle truncation and the independent trajectory witness.
All integer products use a common scale before sign/magnitude normalization. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Witness

def omitted (b : ℕ) : ℕ → ℕ
  | 0 => 0
  | k+1 => omitted b k+(k+1)*(b-1)^2*b^k

theorem triangle (b k : ℕ) (h : 1 ≤ b) : omitted b k ≤ k*(b-1)*(b^k-1) := by
  induction k with
  | zero => simp [omitted]
  | succ k ih =>
    have one : 1 ≤ b^k := Nat.one_le_pow _ _ h
    have e : b^(k+1)-1 = (b^k-1)+(b-1)*b^k := by
      rw [Nat.sub_mul,one_mul,pow_succ,mul_comm (b^k)]
      have := Nat.mul_le_mul_right (b^k) h
      omega
    rw [omitted,e]
    have more := Nat.mul_le_mul_right (b^k-1) (Nat.mul_le_mul_right (b-1) (Nat.le_succ k))
    exact (Nat.add_le_add_right (ih.trans more) _).trans (by rw [Nat.succ_eq_add_one]; apply le_of_eq; ring)

-- The head may already be R away from the exact coefficient. Testing
-- only R around the exact result understates the repair opportunity.
theorem guard {x head lo hi R : ℤ} (near : |x-head| ≤ R)
    (l : lo ≤ x-2*R) (h : x+2*R ≤ hi) : lo ≤ head-R ∧ head+R ≤ hi := by
  rw [abs_le] at near
  omega

theorem closer {a b w x : ℂ} {r : ℝ} (witness : dist w x ≤ r)
    (pos : 0 < dist b w ^ 2-dist a w ^ 2-4*r^2)
    (sq : 16*r^2*dist a w ^ 2 < (dist b w ^ 2-dist a w ^ 2-4*r^2)^2) :
    dist a x < dist b x := by
  have gap : 4*r*dist a w < dist b w ^ 2-dist a w ^ 2-4*r^2 := by
    by_contra! h
    have := pow_le_pow_left₀ pos.le h 2
    nlinarith
  have strict : dist a w + 2*r < dist b w := by
    by_contra! h
    nlinarith [pow_le_pow_left₀ dist_nonneg h 2]
  linarith [dist_triangle a w x,dist_triangle b x w,dist_comm x w]

theorem grow {x z c d z' : ℂ} {u r δ : ℝ} (old : ‖x-z‖ ≤ r) (up : ‖z‖ ≤ u)
    (rounding : ‖(z*z+d)-z'‖+‖c-d‖ ≤ δ) :
    ‖(x*x+c)-z'‖ ≤ (2*u+r)*r+δ := by
  have h : ‖x+z‖ ≤ 2*u+r := by
    calc
      _ = ‖z+z+(x-z)‖ := by ring_nf
      _ ≤ _ := by linarith [norm_add_le z z,norm_add_le (z+z) (x-z)]
  rw [show x*x+c-z' = (x+z)*(x-z)+((z*z+d-z')+(c-d)) by ring]
  apply (norm_add_le _ _).trans
  rw [norm_mul]
  exact add_le_add (mul_le_mul h old (norm_nonneg _) ((norm_nonneg _).trans h))
    ((norm_add_le _ _).trans rounding)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Witness
