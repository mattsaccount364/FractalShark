module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatShift
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.BoundedLift
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! From sampled products to signed, unwrapped integer multiplication.
The direct sums specify the transform. No primality, floating rounding,
faithful CUDA evaluation, or uncharged recovery step is postulated. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatProduct
open FermatShift

structure Plan where
  K : ℕ
  k : ℕ
  stride : ℕ
  size : ℕ
  width : stride * 2^k = K
  enough : k+1 ≤ K
  padded : ∀ i < size, ∀ j < size, i+j < 2^(k+1)

def Plan.n (p : Plan) := 2^(p.k+1)
def Plan.w (p : Plan) := root p.K p.stride
def Plan.factor (p : Plan) := scale p.K (p.k+1)

def sample (p : Plan) (a : ℕ → ℤ) (f : ℕ) : RingAt p.K :=
  ∑ i ∈ Finset.range p.size, (a i : RingAt p.K)*p.w^(f*i)

def read (p : Plan) (t : ℕ) (v : ℕ → RingAt p.K) : RingAt p.K :=
  p.factor * ∑ f ∈ Finset.range p.n, v f * p.w^(f*(p.n-t))

theorem basis (p : Plan) {i t : ℕ} (hi : i < p.n) (ht : t < p.n) (x : RingAt p.K) :
    read p t (fun f => x*p.w^(f*i)) = if i = t then x else 0 := by
  have sum : (∑ f ∈ Finset.range p.n, x*p.w^(f*i) * p.w^(f*(p.n-t))) =
      x * kernel p.w p.n (i+(p.n-t)) := by
    simp only [kernel,Finset.mul_sum, ← mul_assoc, Nat.mul_add, pow_add]
  rw [read,sum]
  have h : kernel p.w p.n (i+(p.n-t)) = (if i = t then (p.n : RingAt p.K) else 0) := by
    have mo : kernel p.w p.n (i+(p.n-t)) =
        if p.n ∣ i+(p.n-t) then (p.n : RingAt p.K) else 0 := modes p.width _
    simpa only [orthogonal hi ht] using mo
  rw [h, mul_left_comm]
  have sc : p.factor * (p.n : RingAt p.K) = 1 := scale_ok p.enough
  split <;> simp [sc]

theorem read_sum (p : Plan) (t m : ℕ) (v : ℕ → ℕ → RingAt p.K) :
    read p t (fun f => ∑ i ∈ Finset.range m, v i f) =
      ∑ i ∈ Finset.range m, read p t (v i) := by
  simp only [read,Finset.sum_mul,← Finset.mul_sum]
  rw [Finset.sum_comm]

def diagonal (m : ℕ) (a b : ℕ → ℤ) (t : ℕ) :=
  ∑ i ∈ Finset.range m, ∑ j ∈ Finset.range m, if i+j = t then a i*b j else 0

def product (p : Plan) (a b : ℕ → ℤ) := fun f => sample p a f * sample p b f

theorem read_product (p : Plan) (a b : ℕ → ℤ) {t : ℕ} (ht : t < p.n) :
    read p t (product p a b) = (↑(diagonal p.size a b t) : RingAt p.K) := by
  have expand : product p a b = fun f =>
      ∑ i ∈ Finset.range p.size, ∑ j ∈ Finset.range p.size,
        (↑(a i*b j) : RingAt p.K)*p.w^(f*(i+j)) := by
    funext f
    rw [product,sample,sample,Finset.sum_mul]
    simp only [Finset.mul_sum,Nat.mul_add,pow_add,Int.cast_mul]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [expand,read_sum,diagonal,Int.cast_sum]
  apply Finset.sum_congr rfl
  intro i hi
  rw [read_sum,Int.cast_sum]
  apply Finset.sum_congr rfl
  intro j hj
  rw [basis p (p.padded i (Finset.mem_range.mp hi) j (Finset.mem_range.mp hj)) ht]
  split <;> simp

def packed (m : ℕ) (B : ℤ) (a : ℕ → ℤ) :=
  ∑ i ∈ Finset.range m, a i * B^i

theorem multiply (p : Plan) (a b : ℕ → ℤ) (B : ℤ) :
    packed p.n B (diagonal p.size a b) = packed p.size B a * packed p.size B b := by
  unfold packed diagonal
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i hi
  rw [Finset.sum_comm,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j hj
  have hmem : i+j ∈ Finset.range p.n :=
    Finset.mem_range.mpr (p.padded i (Finset.mem_range.mp hi) j (Finset.mem_range.mp hj))
  simp only [ite_mul,zero_mul,Finset.sum_ite_eq,ite_eq_left hmem,pow_add]
  ring

-- Each coefficient contains at most m products, even when padded to
-- substantially more than twice m. The signs need not be uniform.
theorem bound {m : ℕ} {a b : ℕ → ℤ} {B : ℤ}
    (ha : ∀ i < m, |a i| ≤ B) (hb : ∀ i < m, |b i| ≤ B) (t : ℕ) :
    |diagonal m a b t| ≤ (m : ℤ)*B^2 := by
  unfold diagonal
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  rw [show (m:ℤ)*B^2 = ∑ _i ∈ Finset.range m, B^2 by simp]
  apply Finset.sum_le_sum
  intro i hi
  by_cases h : i ≤ t ∧ t-i < m
  · have jt : t-i ∈ Finset.range m := Finset.mem_range.mpr h.2
    rw [Finset.sum_eq_single_of_mem (t-i) jt (by
      intro j _ ne
      rw [ite_eq_right (by omega : i+j ≠ t)])]
    rw [ite_eq_left (by omega : i+(t-i)=t),abs_mul,sq]
    exact mul_le_mul (ha i (Finset.mem_range.mp hi)) (hb _ h.2)
      (abs_nonneg _) ((abs_nonneg _).trans (ha i (Finset.mem_range.mp hi)))
  · rw [Finset.sum_eq_zero (by
      intro j hj
      have := Finset.mem_range.mp hj
      exact ite_eq_right (by omega : i+j ≠ t)),abs_zero]
    exact sq_nonneg _

-- Both a real component (difference of products) and an imaginary
-- component (sum, possibly doubled) are computed before inverse scaling.
def channel (p : Plan) (u v : ℤ) (a b c d : ℕ → ℤ) (f : ℕ) : RingAt p.K :=
  (↑u : RingAt p.K)*product p a b f + (↑v : RingAt p.K)*product p c d f

def mix (m : ℕ) (u v : ℤ) (a b c d : ℕ → ℤ) (t : ℕ) :=
  u*diagonal m a b t + v*diagonal m c d t

theorem channel_eq (p : Plan) (u v : ℤ) (a b c d : ℕ → ℤ) {t : ℕ} (ht : t < p.n) :
    read p t (channel p u v a b c d) = (↑(mix p.size u v a b c d t) : RingAt p.K) := by
  unfold mix
  simp only [Int.cast_add, Int.cast_mul, ← read_product p _ _ ht]
  simp only [read,channel,add_mul,Finset.sum_add_distrib,mul_assoc,← Finset.mul_sum]
  ring

theorem mix_bound {m : ℕ} {B : ℤ} {a b c d : ℕ → ℤ} (u v : ℤ)
    (ha : ∀ i < m, |a i| ≤ B) (hb : ∀ i < m, |b i| ≤ B)
    (hc : ∀ i < m, |c i| ≤ B) (hd : ∀ i < m, |d i| ≤ B) (t : ℕ) :
    |mix m u v a b c d t| ≤ (|u|+|v|)*m*B^2 := by
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul,abs_mul,add_mul,add_mul,mul_assoc,mul_assoc |v|]
  exact add_le_add (mul_le_mul_of_nonneg_left (bound ha hb t) (abs_nonneg _))
    (mul_le_mul_of_nonneg_left (bound hc hd t) (abs_nonneg _))

def recover (p : Plan) (u v B : ℤ) (a b c d : ℕ → ℤ) (t : ℕ) : ℤ :=
  BoundedLift.centered ((|u|+|v|)*p.size*B^2) (read p t (channel p u v a b c d))

theorem recover_eq {p : Plan} {u v B : ℤ} {a b c d : ℕ → ℤ}
    (ha : ∀ i < p.size, |a i| ≤ B) (hb : ∀ i < p.size, |b i| ≤ B)
    (hc : ∀ i < p.size, |c i| ≤ B) (hd : ∀ i < p.size, |d i| ≤ B)
    (cap : 2*((|u|+|v|)*p.size*B^2) < modulus p.K) {t : ℕ} (ht : t < p.n) :
    recover p u v B a b c d t = mix p.size u v a b c d t := by
  let _ : NeZero (modulus p.K) := ⟨Nat.succ_ne_zero _⟩
  rw [recover,channel_eq _ _ _ _ _ _ _ ht]
  exact BoundedLift.signed (mix_bound _ _ ha hb hc hd t) cap

theorem exact_channel {p : Plan} {u v B : ℤ} {a b c d : ℕ → ℤ}
    (ha : ∀ i < p.size, |a i| ≤ B) (hb : ∀ i < p.size, |b i| ≤ B)
    (hc : ∀ i < p.size, |c i| ≤ B) (hd : ∀ i < p.size, |d i| ≤ B)
    (cap : 2*((|u|+|v|)*p.size*B^2) < modulus p.K) (base : ℤ) :
    packed p.n base (recover p u v B a b c d) =
      u*(packed p.size base a*packed p.size base b) +
      v*(packed p.size base c*packed p.size base d) := by
  rw [← multiply p a b,← multiply p c d]
  unfold packed
  rw [Finset.mul_sum, Finset.mul_sum,← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro t ht
  rw [recover_eq ha hb hc hd cap (Finset.mem_range.mp ht),mix]
  ring

end FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatProduct
