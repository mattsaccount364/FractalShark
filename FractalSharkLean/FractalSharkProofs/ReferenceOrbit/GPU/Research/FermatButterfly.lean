module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatProduct
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule
import Mathlib.Tactic.Ring

/-! Radix-two decomposition for the shift ring. Pairing even and odd
leaves does not require a field. Both outputs use a single rotated odd
term. The execution price assumes the two half transforms are shared. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatButterfly
open FermatShift FermatProduct

variable {R : Type} [CommRing R]

def spec (w : R) (n : ℕ) (a : ℕ → R) (j : ℕ) :=
  ∑ i ∈ Finset.range n, a i*w^(j*i)

def even (a : ℕ → R) := fun i => a (2*i)
def odd (a : ℕ → R) := fun i => a (2*i+1)

theorem split_spec (w : R) (n : ℕ) (a : ℕ → R) (j : ℕ) :
    spec w (2*n) a j = spec (w^2) n (even a) j + w^j * spec (w^2) n (odd a) j := by
  induction n with
  | zero => simp [spec]
  | succ n ih =>
    unfold spec at *
    rw [Nat.mul_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, ih]
    simp only [even,odd,← pow_mul]
    rw [show j*(2*n+1) = 2*(j*n)+j by ring,show j*(2*n) = 2*(j*n) by ring,pow_add]
    ring

theorem repeat_spec {w : R} {n : ℕ} (one : w^n = 1) (a : ℕ → R) (j : ℕ) :
    spec w n a (j+n) = spec w n a j := by
  simp only [spec,Nat.add_mul,pow_add,pow_mul w n,one,one_pow,mul_one]

def pair (turn left right : R) :=
  let t := turn*right
  (left+t,left-t)

def fft (w : R) : ℕ → (ℕ → R) → ℕ → R
  | 0, a, _ => a 0
  | k+1, a, j =>
    let i := if j < 2^k then j else j-2^k
    let y := pair (w^i) (fft (w^2) k (even a) i) (fft (w^2) k (odd a) i)
    if j < 2^k then y.1 else y.2

theorem exact_fft (k : ℕ) (w : R) (half : ∀ n : ℕ, 2^k = n+n → w^n = -1)
    (a : ℕ → R) {j : ℕ} (hj : j < 2^k) : fft w k a j = spec w (2^k) a j := by
  induction k generalizing w a j with
  | zero => simp [fft,spec]
  | succ k ih =>
    have len : (2:ℕ)^(k+1) = 2^k + 2^k := by rw [pow_succ,Nat.mul_two]
    have t := half _ len
    have one : (w^2)^(2^k) = 1 := by rw [← pow_mul,Nat.two_mul,pow_add,t,neg_mul_neg,one_mul]
    have sub : ∀ m : ℕ, 2^k = m+m → (w^2)^m = -1 := by
      intro m hm
      rw [← pow_mul,Nat.two_mul,← hm,t]
    let i := if j < 2^k then j else j-2^k
    have hi : i < 2^k := by unfold i; split <;> omega
    have e := ih (w^2) sub (even a) hi
    have o := ih (w^2) sub (odd a) hi
    rw [fft,pow_succ' 2 k,split_spec]
    unfold i at e o
    rw [e,o]
    by_cases h : j < 2^k
    · simp [h,pair]
    · let l := j-2^k
      have jhi : j = l+2^k := by unfold l; omega
      rw [ite_eq_right h,ite_eq_right h]
      change (pair (w^l) _ _).2 = _
      conv_rhs =>
        rw [jhi,repeat_spec one,repeat_spec one,pow_add,t]
      simp [pair,sub_eq_add_neg,l]

-- The graph has one butterfly per pair of outputs and two subgraphs.
-- Evaluating the scalar specification separately at each output would
-- discard this sharing and would not realize the quoted complexity.
def pairs : ℕ → ℕ
  | 0 => 0
  | k+1 => 2*pairs k + 2^k

theorem count (k : ℕ) : pairs k = Schedule.pairs k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [pairs,Schedule.pairs,ih,add_comm]

theorem half_turn (p : Plan) : ∀ n : ℕ, 2^(p.k+1) = n+n → p.w^n = -1 := by
  intro n hn
  rw [pow_succ,Nat.mul_two] at hn
  rw [show n = 2^p.k by omega, Plan.w,root,← pow_mul,p.width,turn]

def forward (p : Plan) (a : ℕ → ℤ) :=
  fft p.w (p.k+1) (fun i => if i < p.size then (a i : RingAt p.K) else 0)

theorem forward_eq (p : Plan) (a : ℕ → ℤ) {j : ℕ} (hj : j < p.n) :
    forward p a j = sample p a j := by
  have le : p.size ≤ p.n := by
    by_cases z : p.size = 0
    · omega
    · have h : p.size-1+0 < p.n := p.padded _ (by omega) 0 (by omega)
      omega
  rw [forward,exact_fft _ _ (half_turn p) _ hj,spec,sample]
  change (∑ i ∈ Finset.range p.n, _) = _
  refine (Finset.sum_subset (Finset.range_mono le) ?_).symm.trans ?_
  · intro i _ h
    simp [Finset.mem_range] at h
    simp [h]
  · apply Finset.sum_congr rfl
    intro i hi
    simp [Finset.mem_range.mp hi]

-- Reverse the frequency rather than inverting a possibly nonunit
-- generator by a field routine. DC is its own reverse.
def backward (p : Plan) (v : ℕ → RingAt p.K) (t : ℕ) :=
  p.factor * fft p.w (p.k+1) v (if t = 0 then 0 else p.n-t)

theorem backward_eq (p : Plan) (v : ℕ → RingAt p.K) {t : ℕ} (ht : t < p.n) :
    backward p v t = read p t v := by
  have j : (if t = 0 then 0 else p.n-t) < p.n := by split <;> omega
  have full : p.w^p.n = 1 := by
    have e : p.n = 2^p.k+2^p.k := by rw [Plan.n,pow_succ,Nat.mul_two]
    rw [e,pow_add,half_turn p _ e,neg_mul_neg,one_mul]
  rw [backward,exact_fft _ _ (half_turn p) _ j,FermatProduct.read]
  change p.factor * spec p.w p.n v _ = _
  have rev : spec p.w p.n v (if t = 0 then 0 else p.n-t) = spec p.w p.n v (p.n-t) := by
    split
    · subst t; simpa using (repeat_spec full v 0).symm
    · rfl
  rw [rev,spec]
  simp only [Nat.mul_comm (p.n-t)]

def multiply (p : Plan) (u v : ℤ) (a b c d : ℕ → ℤ) :=
  backward p (fun j => (u : RingAt p.K)*(forward p a j * forward p b j) +
    v*(forward p c j * forward p d j))

theorem channel_fast (p : Plan) (u v : ℤ) (a b c d : ℕ → ℤ) {t : ℕ} (ht : t < p.n) :
    multiply p u v a b c d t = (mix p.size u v a b c d t : RingAt p.K) := by
  rw [multiply,backward_eq _ _ ht,← channel_eq _ _ _ _ _ _ _ ht]
  unfold FermatProduct.read
  congr 1
  apply Finset.sum_congr rfl
  intro i hi
  simp only [forward_eq _ _ (Finset.mem_range.mp hi),channel,product]

-- Compute all channels before decoding a single coefficient. The
-- Gauss combination in the ring can wrap in the middle. Only the
-- *combined* residues require the original signed lift bound.
def five (x y a b : R) : R × R × R × R :=
  let xa := x*a
  let yb := y*b
  ((x+y)*(x-y),2*(x*y),2*(xa-yb),2*((x+y)*(a+b)-xa-yb))

theorem five_eq (x y a b : R) :
    five x y a b = (x*x-y*y,2*(x*y),2*(x*a-y*b),2*(x*b+y*a)) := by
  simp only [five,Prod.mk.injEq]
  repeat' constructor
  all_goals ring

def fast (p : Plan) (u v B : ℤ) (a b c d : ℕ → ℤ) (t : ℕ) :=
  BoundedLift.centered ((|u|+|v|)*p.size*B^2) (multiply p u v a b c d t)

theorem full {p : Plan} {u v B : ℤ} {a b c d : ℕ → ℤ}
    (ha : ∀ i < p.size, |a i| ≤ B) (hb : ∀ i < p.size, |b i| ≤ B)
    (hc : ∀ i < p.size, |c i| ≤ B) (hd : ∀ i < p.size, |d i| ≤ B)
    (cap : 2*((|u|+|v|)*p.size*B^2) < modulus p.K) (base : ℤ) :
    packed p.n base (fast p u v B a b c d) =
      u*(packed p.size base a*packed p.size base b) +
      v*(packed p.size base c*packed p.size base d) := by
  rw [← exact_channel ha hb hc hd cap]
  unfold packed
  apply Finset.sum_congr rfl
  intro i hi
  have fit := Finset.mem_range.mp hi
  rw [fast,channel_fast _ _ _ _ _ _ _ fit,recover,channel_eq _ _ _ _ _ _ _ fit]

-- Split at K, subtract high from low, add the modulus only when
-- negative. The largest canonical residue is 2^K. Its square hits the
-- inclusive upper endpoint and is a required regression case.
def normalized (K : ℕ) (x : ℤ) :=
  let y := x%2^K-x/2^K
  if y < 0 then y+modulus K else y

theorem canonical {K : ℕ} {x : ℤ} (lo : 0 ≤ x) (hi : x ≤ 2^K*2^K) :
    0 ≤ normalized K x ∧ normalized K x < modulus K ∧
      ((normalized K x : ℤ) : RingAt K) = x := by
  have pos : 0 < (2:ℤ)^K := by positivity
  have lt := Int.emod_lt_of_pos x pos
  have z := Int.emod_nonneg x pos.ne'
  have hp : 0 ≤ x/2^K := Int.ediv_nonneg lo pos.le
  have hh := Int.ediv_le_ediv pos hi
  rw [Int.mul_ediv_cancel _ pos.ne'] at hh
  have eq : (modulus K : ℤ) = 2^K+1 := by simp [modulus]
  simp only [normalized]
  split
  · exact ⟨by omega,by omega,by rw [Int.cast_add,Int.cast_natCast,ZMod.natCast_self,add_zero,fold]⟩
  · exact ⟨by omega,by omega,fold K x⟩

-- All nontrivial twiddles in a paired stage have exponent below K.
-- The exponent stays bounded through recursion as n halves and the
-- stride doubles. The top word makes normalized shifts total.
theorem rotate {K s n j : ℕ} {x : ℤ} (plan : s*n = K) (active : j < n)
    (lo : 0 ≤ x) (hi : x ≤ 2^K) :
    let y := normalized K (x*2^(s*j))
    0 ≤ y ∧ y < modulus K ∧ (y : RingAt K) = x*(root K s)^j := by
  have fit : s*j ≤ K := (Nat.mul_le_mul_left s active.le).trans_eq plan
  have h := canonical (K := K) (x := x*2^(s*j)) (by positivity)
    (mul_le_mul hi (pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) fit) (by positivity) (by positivity))
  simp only [Int.cast_mul,Int.cast_pow,Int.cast_ofNat] at h
  rw [show (root K s)^j = (2:RingAt K)^(s*j) by rw [root,pow_mul]]
  exact h

theorem child {s n K : ℕ} (plan : s*(n+n) = K) :
    (2*s)*n = K ∧ (root K s)^2 = root K (2*s) := by
  constructor
  · rw [← plan]; ring
  · rw [root,root,← pow_mul,Nat.mul_comm s]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatButterfly
