module
public import FractalSharkProofs.ReferenceOrbit.GPU.ParallelCarry
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

/-! Short cyclic transforms, variable packing and alternative field centers.
The high tail is computed in the coefficient domain. Subtraction takes place
in the field BEFORE the centered lift, even when the folded coefficient wraps. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Products
open FusedCarry Spectral ParallelCarry
open Montgomery (prime)

theorem eval_append (w : K) (a b : List ℤ) :
    atRoot w (a ++ b) = atRoot w a + w ^ a.length * atRoot w b := by
  induction a with
  | nil => simp [atRoot]
  | cons x xs ih =>
    rw [List.cons_append,atRoot,ih,atRoot,List.length_cons,pow_succ]; ring

theorem fold_bin {s : ℕ} (hs : s ≤ 25) (k : ℕ) (lo hi : List ℤ)
    (len : lo.length = 2^s) :
    atRoot (root s ^ k) (lo ++ hi) = atRoot (root s ^ k) (addLimbs lo hi) := by
  rw [eval_append,len,← pow_mul,Nat.mul_comm,pow_mul,twiddle_period hs,at_add,one_pow,one_mul]

/-- Only the last t digits from either operand can occur on the last t
diagonals. Skip the unused prefix rather than multiplying its zero terms. -/
def diagonal : List ℤ → List ℤ → ℕ → ℤ
  | [], _, _ => 0
  | x :: xs, b, k =>
    (if k < b.length then x * word b k else 0) +
      match k with
      | 0 => 0
      | j+1 => diagonal xs b j

theorem diagonal_eq (a b : List ℤ) (k : ℕ) :
    diagonal a b k = word (convolution a b) k := by
  induction a generalizing k with
  | nil => simp [diagonal,convolution,word]
  | cons x xs ih =>
    have h : word (b.map (x * ·)) k = if k < b.length then x * word b k else 0 := by
      unfold word
      by_cases hk : k < b.length
      · simp [hk]
      · simp [hk]
    rw [convolution,word_add,h]
    cases k with
    | zero => rw [diagonal]; rfl
    | succ j => rw [diagonal,ih]; rfl

theorem skip (a b : List ℤ) (k d : ℕ) (h : d ≤ k) (fit : k < b.length → d = 0)
    (bound : d ≤ k+1-b.length) :
    diagonal a b k = diagonal (a.drop d) b (k-d) := by
  induction d generalizing a k with
  | zero => simp
  | succ d ih =>
    cases a with
    | nil => simp [diagonal]
    | cons x xs =>
      cases k with
      | zero => omega
      | succ j =>
        rw [diagonal,ite_eq_right (by omega),zero_add,List.drop_succ_cons,Nat.succ_sub_succ]
        exact ih _ _ (by omega) (by omega) (by omega)

def upper (a b : List ℤ) (k : ℕ) :=
  let d := min k (k+1-b.length)
  diagonal (a.drop d) b (k-d)

theorem upper_eq (a b : List ℤ) (k : ℕ) :
    upper a b k = word (convolution a b) k := by
  unfold upper
  dsimp only
  rw [← skip a b k _ (by omega) (by omega) (by omega),diagonal_eq]

/-- At the one-bin cliff each input ends at or before N/2. The entire
folded suffix therefore consists of the product of two top digits, with
zero extension when only one input reaches the boundary. -/
theorem singleton_tail (a b : List ℤ) (m i : ℕ) (ha : a.length ≤ m+1)
    (hb : b.length ≤ m+1) :
    word (convolution a b) (2*m+i) =
      if i = 0 then word a m * word b m else 0 := by
  rw [← diagonal_eq,skip a b _ m (by omega) (by omega) (by omega)]
  have len : (a.drop m).length ≤ 1 := by rw [List.length_drop]; omega
  have first : word a m = word (a.drop m) 0 := by simp [word,List.getElem?_drop]
  rw [first, show 2*m+i-m = m+i by omega]
  cases h : a.drop m with
  | nil => simp [diagonal,word]
  | cons x xs =>
    rw [h,List.length_cons] at len
    have emp : xs = [] := List.length_eq_zero_iff.mp (by omega)
    subst xs
    have rest (k : ℕ) : diagonal [x] b k = if k < b.length then x * word b k else 0 := by
      cases k <;> simp [diagonal]
    rw [rest]
    by_cases hi : i = 0
    · subst i
      by_cases hm : m < b.length <;> simp [word,hm]
    · rw [ite_eq_right hi, ite_eq_right (by omega)]

def triangle : ℕ → ℕ
  | 0 => 0
  | t+1 => triangle t + (t+1)

theorem triangle_cost (t : ℕ) : 2 * triangle t = t*(t+1) := by
  induction t with
  | zero => rfl
  | succ t ih => rw [triangle,mul_add,ih]; ring

theorem suffix_work {m n k : ℕ} (hn : 0 < n) (hk : n ≤ k+1) :
    m - min k (k+1-n) = (m+n-1) - k := by omega

theorem repair {s i : ℕ} (hs : 1 ≤ s) (cap : s ≤ 25) (idx : i < 2^s)
    (a b : List ℤ) (len : 2^s ≤ (convolution a b).length)
    (fit : (convolution a b).length ≤ 2^s + 2^s) :
    inverse s (fun k => center (forward s a k) (forward s b k)) i -
      (upper a b (2^s+i) : K) = (word (convolution a b) i : K) := by
  let p := convolution a b
  let low := p.take (2^s)
  let tail := p.drop (2^s)
  have hl : low.length = 2^s := by simp [low,p,len]
  have ht : tail.length ≤ 2^s := by
    change p.length ≤ _ at fit
    simp only [tail,List.length_drop]; omega
  have h (k : ℕ) : center (forward s a k) (forward s b k) =
      factor s * atRoot (root s ^ k) (addLimbs low tail) := by
    rw [center_product,← fold_bin cap k _ _ hl]
    simp [low,tail,p]
  rw [funext h,inverse_scaled hs cap _ (by rw [length_add]; omega) idx,upper_eq]
  change (word (addLimbs low tail) i : K) - (word p (2^s+i) : K) = (word p i : K)
  have l : word low i = word p i := by simp [word,low,idx]
  have t : word tail i = word p (2^s+i) := by simp [word,tail,List.getElem?_drop]
  rw [word_add,l,t,Int.cast_add,add_sub_cancel_right]

theorem lift {x : ℤ} (r : K) (eq : r = x)
    (ok : x.natAbs ≤ (prime - 1)/2) : centered prime r.val = x := by
  have e : (x : K).val = (x % (prime : ℤ)).toNat := by
    rw [← ZMod.val_intCast,Int.toNat_natCast]
  rw [eq,e]
  exact centered_recovers _ _ (by decide) (by decide) (by omega) (by omega)

/-- Radix-polymorphic positional packing. Arbitrary bit shifts can be
applied to the magnitude before splitting, provided the support test passes. -/
def packDigits (base : ℕ) : ℕ → ℕ → List ℤ
  | 0, _ => []
  | n+1, x => (x % base : ℕ) :: packDigits base n (x/base)

def decode (base : ℤ) : List ℤ → ℤ
  | [] => 0
  | d :: ds => d + base * decode base ds

theorem pack_spec {b : ℕ} (hb : 0 < b) (n x : ℕ) (h : x < b^n) :
    decode b (packDigits b n x) = x ∧ Bounded (packDigits b n x) (b-1) ∧
    (packDigits b n x).length = n := by
  induction n generalizing x with
  | zero => simp [packDigits,decode,Bounded] at *; omega
  | succ n ih =>
    rw [pow_succ] at h
    obtain ⟨v,sm,l⟩ := ih (x/b) ((Nat.div_lt_iff_lt_mul hb).mpr h)
    rw [packDigits]
    refine ⟨?_,?_,by simp [l]⟩
    · rw [decode,v,← Nat.cast_mul,← Nat.cast_add,Nat.mod_add_div]
    · intro y hy
      rcases List.mem_cons.mp hy with rfl | hy
      · have := Nat.mod_lt x hb; omega
      · exact sm _ hy

theorem product_value_radix (b : ℤ) (a c : List ℤ) :
    decode b (convolution a c) = decode b a * decode b c := by
  have add (xs ys : List ℤ) : decode b (addLimbs xs ys) = decode b xs + decode b ys := by
    induction xs generalizing ys with
    | nil => simp [addLimbs,decode]
    | cons x xs ih =>
      cases ys with
      | nil => simp [addLimbs,decode]
      | cons y ys => rw [addLimbs,decode,ih,decode,decode]; ring
  have scale (x : ℤ) : decode b (c.map (x * ·)) = x * decode b c := by
    clear add
    induction c with
    | nil => simp [decode]
    | cons y ys ih => rw [List.map_cons,decode,ih,decode]; ring
  induction a with
  | nil => simp [convolution,decode]
  | cons x xs ih => rw [convolution,add,scale,decode,ih,decode]; ring

def admissible (width length : ℕ) :=
  decide (12 * length * (2^width-1)^2 < (prime-1)/2)

/-- The width sieve suffices for the actual inverse and centered lift,
including signed linear combinations bounded by twelve product envelopes. -/
theorem recover_wide {s w : ℕ} (lo : 1 ≤ s) (hi : s ≤ 25)
    (safe : admissible w (2^s) = true) (xs : List ℤ) (f : ℕ → K)
    (spectrum : ∀ k, f k = factor s * atRoot (root s ^ k) xs)
    (fits : xs.length ≤ 2^s) (small : Bounded xs (12*2^s*(2^w-1)^2)) :
    recover s xs.length f = xs := by
  rw [funext spectrum,recover]
  apply List.ext_getElem
  · simp
  intro i _ h
  rw [List.getElem_ofFn,Layout.inversePlan_eq _ _ _ hi]
  apply lift
  · rw [inverse_scaled lo hi xs fits (h.trans_le fits),List.getElem?_eq_getElem h,Option.getD_some]
  · exact (small xs[i] (List.getElem_mem _)).trans (le_of_lt (of_decide_eq_true safe))

theorem wide_product {s w : ℕ} (lo : 1 ≤ s) (hi : s ≤ 25)
    (safe : admissible w (2^s) = true) (a b : List ℤ)
    (ha : Bounded a (2^w-1)) (hb : Bounded b (2^w-1))
    (fit : a.length + (b.length-1) ≤ 2^s) :
    decode (2^w) (recover s (convolution a b).length
      (fun k => center (forward s a k) (forward s b k))) =
      decode (2^w) a * decode (2^w) b := by
  rw [recover_wide lo hi safe (convolution a b) _ (fun k => center_product s k a b)
      ((support a b).trans fit) ?_,product_value_radix]
  apply (ha.product hb).weaken
  rw [sq (2^w-1)]
  exact Nat.mul_le_mul_right _ (by omega)

theorem width_limit : admissible 22 32768 = true ∧ admissible 23 32768 = false := by
  decide +kernel

/-- i = 2^48 is a square root of -1 in the Goldilocks field. The linear
maps use constant multipliers. Only four variable products are required. -/
theorem split_center (x y u v j : K) (hj : j^2 = -1) :
    let a := x+j*y
    let b := x-j*y
    let c := a*(u+j*v)
    let d := b*(u-j*v)
    a^2 + b^2 = 2*(x^2-y^2) ∧ a^2 - b^2 = 2*j*(2*x*y) ∧
    c+d = 2*(x*u-y*v) ∧ c-d = j*(2*(x*v+y*u)) := by
  dsimp only
  refine ⟨?_,by ring,?_,by ring⟩
  · linear_combination 2*y^2*hj
  · linear_combination 2*y*v*hj

theorem imaginary_unit : ((2:K)^48)^2 = -1 := by
  apply ZMod.val_injective
  decide +kernel

/-- Fold the high half twice and apply the final canonical reduction.
The statement uses unbounded integers so machine-width carry is explicit. -/
theorem reduce_product (a b : ℕ) :
    Packing.fold (Packing.fold (a*b)) % prime = a*b % prime := by
  rw [Packing.fold_mod,Packing.fold_mod]

-- 10*p₂ - 9*p₁ = 1. A signed 128-bit temporary suffices for this formula.
def crt (a b : ℤ) := (18119393290*a - 18119393289*b) % 3647915701995307009

theorem crt_exact (x : ℤ) :
    crt (x % 2013265921) (x % 1811939329) = x % 3647915701995307009 := by
  have h : 18119393290*(x % 2013265921) - 18119393289*(x % 1811939329) =
      x + (9*(x/1811939329)-10*(x/2013265921))*3647915701995307009 := by omega
  unfold crt
  rw [h,Int.add_mul_emod_self_right]

theorem crt_lift (x : ℤ) (h : x.natAbs ≤ 12*2^25*65535^2) :
    centered 3647915701995307009 (crt (x % 2013265921) (x % 1811939329)).toNat = x := by
  rw [crt_exact]
  exact centered_recovers _ _ (by decide) (by decide) (by omega) (by omega)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Products
