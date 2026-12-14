module

public import FractalSharkProofs.ReferenceOrbit.GPU.Layout
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Signed B16 stream combinations in the two-way and four-way centers.
The field computations are decoded only after all pointwise arithmetic. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Spectral
open FusedCarry
open Montgomery (prime)

def Bounded (a : List ℤ) (b : ℕ) := ∀ x ∈ a, x.natAbs ≤ b

theorem Bounded.weaken {a : List ℤ} {b c : ℕ} (ha : Bounded a b) (h : b ≤ c) :
    Bounded a c := fun x hx => (ha x hx).trans h

theorem Bounded.scale {a : List ℤ} {b : ℕ} (ha : Bounded a b) (x : ℤ) :
    Bounded (a.map (x * ·)) (x.natAbs*b) := by
  intro y hy
  obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hy
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul_left _ (ha z hz)

theorem Bounded.add {a b : List ℤ} {u v : ℕ} (ha : Bounded a u) (hb : Bounded b v) :
    Bounded (addLimbs a b) (u+v) := by
  induction a generalizing b with
  | nil => simpa [addLimbs] using hb.weaken (Nat.le_add_left v u)
  | cons x xs ih =>
    cases b with
    | nil => simpa [addLimbs] using ha.weaken (Nat.le_add_right u v)
    | cons y ys =>
      intro z hz
      rw [addLimbs, List.mem_cons] at hz
      rcases hz with rfl | hz
      · exact (Int.natAbs_add_le _ _).trans (Nat.add_le_add (ha x (by simp)) (hb y (by simp)))
      · exact ih (fun a h => ha a (by simp [h])) (fun b h => hb b (by simp [h])) z hz

theorem Bounded.product {a b : List ℤ} {u v : ℕ} (ha : Bounded a u) (hb : Bounded b v) :
    Bounded (convolution a b) (a.length * (u*v)) := by
  induction a with
  | nil => simp [convolution, Bounded]
  | cons x xs ih =>
    have h := ih (fun a h => ha a (by simp [h]))
    have h0 : Bounded (0 :: convolution xs b) (xs.length * (u*v)) := by
      intro z hz
      rcases List.mem_cons.mp hz with rfl | hz
      · simp
      · exact h _ hz
    rw [convolution, List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact ((hb.scale x).weaken (Nat.mul_le_mul_right _ (ha x (by simp)))).add h0

theorem length_add (a b : List ℤ) : (addLimbs a b).length = max a.length b.length := by
  induction a generalizing b with
  | nil => simp [addLimbs]
  | cons x xs ih =>
    cases b with
    | nil => simp [addLimbs]
    | cons y ys =>
      rw [addLimbs, List.length_cons, ih, List.length_cons, List.length_cons]
      omega

theorem support (a b : List ℤ) :
    (convolution a b).length ≤ a.length + (b.length - 1) := by
  induction a with
  | nil => simp [convolution]
  | cons x xs ih =>
    rw [convolution, length_add, List.length_map, List.length_cons, List.length_cons]
    omega

/-- Recover exactly the specified output support. Unused frequencies and
trailing zeros do not become extra significant digits. -/
def recover (s count : ℕ) (f : ℕ → K) : List ℤ :=
  List.ofFn fun i : Fin count => centered prime (Layout.inversePlan s f i.val).val

theorem recover_eq {s : ℕ} (lo : 1 ≤ s) (hi : s ≤ 25) (xs : List ℤ) (f : ℕ → K)
    (spectrum : ∀ k, f k = factor s * atRoot (root s ^ k) xs)
    (fits : xs.length ≤ 2^s) (small : Bounded xs (12 * 2^s * (65535^2))) :
    recover s xs.length f = xs := by
  rw [funext spectrum, recover]
  apply List.ext_getElem
  · simp
  intro i _ h
  rw [List.getElem_ofFn, Layout.inversePlan_eq _ _ _ hi, inverse_scaled lo hi xs fits (h.trans_le fits),
    List.getElem?_eq_getElem h, Option.getD_some]
  have bound := Field.coefficient_headroom (Nat.pow_le_pow_right (by decide : 0 < 2) hi)
    (small xs[i] (List.getElem_mem _))
  have e : (↑xs[i] : K).val = (xs[i] % (prime : ℤ)).toNat := by
    rw [← ZMod.val_intCast, Int.toNat_natCast]
  rw [e]
  exact centered_recovers _ _ (by decide) (by decide) (by omega) (by omega)

/-- Width includes zero padding for alignment. The digit bound and
frequency scale are proof indices, with no per-word metadata. -/
structure Stream (s width bound : ℕ) (scale : K) where
  words : List ℤ
  bins : ℕ → K
  len : words.length ≤ width
  small : Bounded words bound
  eq : ∀ k, bins k = scale * atRoot (root s ^ k) words

variable {s m n u v : ℕ} {r : K}

abbrev Input (s m : ℕ) := Stream s m 65535 ((Field.inputScale s : K) * Montgomery.radix)
abbrev Output (s u : ℕ) := Stream s (2^s) u (factor s)

def pack (s : ℕ) (digits : List ℤ) (len : digits.length ≤ m)
    (h : Bounded digits 65535) : Input s m :=
  ⟨digits, forward s digits, len, h, fun _ => rfl⟩

def Stream.add (a : Stream s m u r) (b : Stream s m v r) : Stream s m (u+v) r where
  words := addLimbs a.words b.words
  bins k := a.bins k + b.bins k
  len := by rw [length_add]; exact max_le a.len b.len
  small := a.small.add b.small
  eq k := by rw [a.eq, b.eq, at_add, mul_add]

def Stream.neg (a : Stream s m u r) : Stream s m u r where
  words := a.words.map ((-1 : ℤ) * ·)
  bins k := -a.bins k
  len := by rw [List.length_map]; exact a.len
  small := by simpa only [Int.natAbs_neg, Int.natAbs_one, one_mul] using a.small.scale (-1)
  eq k := by rw [a.eq, at_scale]; simp

def Stream.twice (a : Stream s m u r) := a.add a

def Stream.mul (a : Stream s m u ((Field.inputScale s : K) * Montgomery.radix))
    (b : Stream s n v ((Field.inputScale s : K) * Montgomery.radix))
    (fits : m + (n-1) ≤ 2^s) : Output s (2^s*(u*v)) where
  words := convolution a.words b.words
  bins k := center (a.bins k) (b.bins k)
  len := (support _ _).trans ((Nat.add_le_add a.len (Nat.sub_le_sub_right b.len 1)).trans fits)
  small := (a.small.product b.small).weaken (Nat.mul_le_mul_right _ (a.len.trans (by omega)))
  eq k := by rw [a.eq, b.eq]; exact center_product _ _ _ _

/-- Only the frequency bins and output length enter the inverse transform. -/
def finish (s count : ℕ) (bins : ℕ → K) (shift : ℕ) (linear : List ℤ) : ℤ :=
  let limbs := fuse shift (recover s count bins) linear
  let out := carryAll 0 limbs
  value out.1 + base ^ limbs.length * out.2

theorem finish_exact (a : Output s u) (lo : 1 ≤ s) (hi : s ≤ 25)
    (hu : u ≤ 12 * 2^s * 65535^2) (shift : ℕ) (linear : List ℤ) :
    finish s a.words.length a.bins shift linear =
      polynomial a.words * 2^shift + value linear := by
  unfold finish
  rw [recover_eq lo hi _ _ a.eq a.len (a.small.weaken hu)]
  exact fused_carry_exact _ _ _

theorem ntt_multiply_add (a : Input s m) (b : Input s n)
    (lo : 1 ≤ s) (hi : s ≤ 25) (fit : m + (n-1) ≤ 2^s) (shift : ℕ) (linear : List ℤ) :
    let out := a.mul b fit
    finish s out.words.length out.bins shift linear =
      polynomial a.words * polynomial b.words * 2^shift + value linear := by
  dsimp only
  rw [finish_exact _ lo hi (by omega)]
  exact congrArg (fun z => z * 2^shift + value linear) (convolution_value _ _)

end FractalSharkProofs.ReferenceOrbit.GPU.Spectral
