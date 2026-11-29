module

public import Mathlib.Algebra.Ring.Int.Defs
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact positional arithmetic for the fused B16 gather, followed by
the signed base-2^32 carry. List order is least significant limb first. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.FusedCarry

def base : ℤ := 4294967296

def value : List ℤ → ℤ
  | [] => 0
  | x :: xs => x + base * value xs

def addLimbs : List ℤ → List ℤ → List ℤ
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: addLimbs xs ys

theorem value_add (xs ys : List ℤ) :
    value (addLimbs xs ys) = value xs + value ys := by
  induction xs generalizing ys with
  | nil => simp [addLimbs, value]
  | cons x xs ih =>
    cases ys with
    | nil => simp [addLimbs, value]
    | cons y ys =>
      simp only [addLimbs, value, ih]
      ring

theorem value_shift (xs : List ℤ) (n : ℕ) :
    value (List.replicate n 0 ++ xs) = base ^ n * value xs := by
  induction n with
  | zero => simp
  | succ n ih =>
    simp only [List.replicate_succ, List.cons_append, value, zero_add, ih, pow_succ]
    ring

def centered (p residue : ℕ) : ℤ :=
  if residue > (p - 1) / 2 then (residue : ℤ) - p else residue

/-- The signed lift is unique on the odd modulus's centered interval. -/
theorem centered_recovers (h : ℤ) (p : ℕ) (hp : 0 < p) (hodd : p % 2 = 1)
    (hlo : -((p - 1 : ℕ) / 2 : ℕ) ≤ h) (hhi : h ≤ ((p - 1 : ℕ) / 2 : ℕ)) :
    centered p (h % p).toNat = h := by
  have hp' : (0 : ℤ) < p := by omega
  by_cases hh : h < 0
  · have hm : h % (p : ℤ) = h + p := by
      rw [← Int.add_emod_right h p, Int.emod_eq_of_lt (by omega) (by omega)]
    rw [centered, hm, ite_eq_left (by omega)]
    omega
  · have hm := Int.emod_eq_of_lt (a := h) (b := (p : ℤ)) (by omega) (by omega)
    rw [centered, hm, ite_eq_right (by omega)]
    omega

/-- `SignedB16ShiftPieces` applies the same sign to the three unsigned
words of the shifted coefficient. Its last word fits when a 64-bit
magnitude is shifted by at most 31 bits. -/
def pieces (x : ℤ) (s : ℕ) : List ℤ :=
  let m : ℤ := (x.natAbs : ℤ) * 2 ^ s
  let sign : ℤ := if x < 0 then -1 else 1
  [sign * (m % base), sign * ((m / base) % base), sign * (m / base / base)]

theorem pieces_value (x : ℤ) (s : ℕ) :
    value (pieces x s) = x * 2 ^ s := by
  let m := (x.natAbs : ℤ) * 2 ^ s
  let sign : ℤ := if x < 0 then -1 else 1
  have h₁ := Int.emod_add_mul_ediv m base
  have h₂ := Int.emod_add_mul_ediv (m / base) base
  have he : m % base + base * ((m / base) % base + base * (m / base / base)) = m := by
    rw [h₂, h₁]
  have hs : sign * (x.natAbs : ℤ) = x := by
    dsimp only [sign]
    split <;> omega
  simp only [pieces, value, mul_zero, add_zero]
  change
    sign * (m % base) + base * (sign * ((m / base) % base) +
      base * (sign * (m / base / base))) = _
  calc
    _ = sign * (m % base + base * ((m / base) % base + base * (m / base / base))) := by ring
    _ = _ := by rw [he]; dsimp only [m]; rw [← mul_assoc, hs]

private theorem base_pos : 0 < base := by decide

theorem pieces_fit (x : ℤ) {s : ℕ} (hs : s < 32) (hx : x.natAbs < 2 ^ 64) :
    ∀ a ∈ pieces x s, -base < a ∧ a < base := by
  let m := (x.natAbs : ℤ) * 2 ^ s
  have hm : 0 ≤ m := by dsimp [m]; positivity
  have hp : (2 : ℤ) ^ s ≤ 2 ^ 31 := by
    apply pow_le_pow_right₀ (by decide)
    omega
  have hn : (x.natAbs : ℤ) < 2 ^ 64 := by exact_mod_cast hx
  have hprod : m < base * base * base := by
    have h₁ := mul_le_mul_of_nonneg_left hp (by positivity : 0 ≤ (x.natAbs : ℤ))
    have h₂ := mul_lt_mul_of_pos_right hn (by decide : (0 : ℤ) < 2 ^ 31)
    norm_num [base] at h₂ ⊢
    dsimp [m] at *
    omega
  have hlast : 0 ≤ m / base / base ∧ m / base / base < base := by
    unfold base at *
    omega
  have hfirst := Int.emod_nonneg m (show base ≠ 0 by decide)
  have hfirst' := Int.emod_lt_of_pos m base_pos
  have hmiddle := Int.emod_nonneg (m / base) (show base ≠ 0 by decide)
  have hmiddle' := Int.emod_lt_of_pos (m / base) base_pos
  intro a ha
  change a ∈ [(if x < 0 then -1 else 1) * (m % base),
    (if x < 0 then -1 else 1) * ((m / base) % base),
    (if x < 0 then -1 else 1) * (m / base / base)] at ha
  simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
  rcases ha with rfl | rfl | rfl <;> split <;> omega

def place (offset : ℕ) (coefficient : ℤ) : List ℤ :=
  List.replicate (offset / 32) 0 ++ pieces coefficient (offset % 32)

theorem place_value (offset : ℕ) (coefficient : ℤ) :
    value (place offset coefficient) = coefficient * 2 ^ offset := by
  rw [place, value_shift, pieces_value]
  have hb : base = 2 ^ 32 := by decide
  rw [hb, ← pow_mul]
  have ho : offset / 32 * 32 + offset % 32 = offset := by omega
  calc
    _ = coefficient * 2 ^ (offset / 32 * 32 + offset % 32) := by rw [pow_add]; ring
    _ = _ := by rw [ho]

/-- A scalar specification of the fused gather. A CUDA tile obtains these
same coefficients from lane shuffles and its left halo. -/
def productLimbs (offset : ℕ) : List ℤ → List ℤ
  | [] => []
  | x :: xs => addLimbs (place offset x) (productLimbs (offset + 16) xs)

def polynomial : List ℤ → ℤ
  | [] => 0
  | x :: xs => x + 65536 * polynomial xs

theorem product_value (offset : ℕ) (coefficients : List ℤ) :
    value (productLimbs offset coefficients) = polynomial coefficients * 2 ^ offset := by
  induction coefficients generalizing offset with
  | nil => simp [productLimbs, polynomial, value]
  | cons x xs ih =>
    simp only [productLimbs, value_add, place_value, ih, polynomial, pow_add]
    norm_num
    ring

theorem polynomial_add (xs ys : List ℤ) :
    polynomial (addLimbs xs ys) = polynomial xs + polynomial ys := by
  induction xs generalizing ys with
  | nil => simp [addLimbs, polynomial]
  | cons x xs ih =>
    cases ys with
    | nil => simp [addLimbs, polynomial]
    | cons y ys =>
      simp only [addLimbs, polynomial, ih]
      ring

def convolution (xs ys : List ℤ) : List ℤ :=
  match xs with
  | [] => []
  | x :: rest => addLimbs (ys.map (x * ·)) (0 :: convolution rest ys)

theorem polynomial_scale (x : ℤ) (ys : List ℤ) :
    polynomial (ys.map (x * ·)) = x * polynomial ys := by
  induction ys with
  | nil => simp [polynomial]
  | cons y ys ih =>
    simp only [List.map_cons, polynomial, ih]
    ring

theorem convolution_value (xs ys : List ℤ) :
    polynomial (convolution xs ys) = polynomial xs * polynomial ys := by
  induction xs with
  | nil => simp [convolution, polynomial]
  | cons x xs ih =>
    simp only [convolution, polynomial_add, polynomial_scale, polynomial, ih]
    ring

def fuse (offset : ℕ) (coefficients linear : List ℤ) : List ℤ :=
  addLimbs (productLimbs offset coefficients) linear

theorem fused_value (offset : ℕ) (coefficients linear : List ℤ) :
    value (fuse offset coefficients linear) =
      polynomial coefficients * 2 ^ offset + value linear := by
  rw [fuse, value_add, product_value]

def carryOut (limb carry : ℤ) : ℤ := (limb + carry) / base
def digit (limb carry : ℤ) : ℤ := (limb + carry) % base

theorem carry_identity (limb carry : ℤ) :
    digit limb carry + base * carryOut limb carry = limb + carry :=
  Int.emod_add_mul_ediv _ _

/-- At most six shifted coefficient pieces and one aligned linear word
contribute to a limb. Each is strictly between the two radix endpoints. -/
theorem carry_closed {limb carry : ℤ}
    (hl : -7 * (base - 1) ≤ limb ∧ limb ≤ 7 * (base - 1))
    (hc : -8 ≤ carry ∧ carry ≤ 7) :
    -8 ≤ carryOut limb carry ∧ carryOut limb carry ≤ 7 := by
  unfold carryOut base at *
  omega

/-- Base output and distance of the threshold from the lowest carry.
Threshold zero denotes a constant. The packed identity byte is 0xff. -/
def carryByte (limb : ℤ) : ℤ :=
  let out := carryOut limb (-8)
  if out = carryOut limb 7 then out + 8
  else out + 8 + 16 * ((out + 1) * base - limb + 8)

def applyByte (byte carry : ℤ) : ℤ :=
  if byte = 255 then carry
  else byte % 16 - 8 + if byte / 16 ≠ 0 ∧ byte / 16 ≤ carry + 8 then 1 else 0

theorem carryByte_correct {limb carry : ℤ}
    (hl : -7 * (base - 1) ≤ limb ∧ limb ≤ 7 * (base - 1))
    (hc : -8 ≤ carry ∧ carry ≤ 7) :
    applyByte (carryByte limb) carry = carryOut limb carry := by
  have hb := carry_closed hl (show -8 ≤ (-8 : ℤ) ∧ (-8 : ℤ) ≤ 7 by omega)
  have ht := carry_closed hl (show -8 ≤ (7 : ℤ) ∧ (7 : ℤ) ≤ 7 by omega)
  dsimp only [carryByte]
  by_cases h : carryOut limb (-8) = carryOut limb 7
  · rw [ite_eq_left h]
    unfold applyByte carryOut base at *
    split <;> (try split) <;> omega
  · rw [ite_eq_right h]
    let out := carryOut limb (-8)
    let threshold := (out + 1) * base - limb + 8
    let byte := out + 8 + 16 * threshold
    change applyByte byte carry = carryOut limb carry
    have hthreshold : 1 ≤ threshold ∧ threshold ≤ 15 := by
      dsimp only [threshold, out]
      unfold carryOut base at *
      omega
    have hout : -8 ≤ out ∧ out ≤ 6 := by
      dsimp only [out]
      unfold carryOut base at *
      omega
    have hidentity : byte ≠ 255 := by change out + 8 + 16 * threshold ≠ 255; omega
    have hhigh : byte / 16 = threshold := by
      change (out + 8 + 16 * threshold) / 16 = threshold
      omega
    have hlow : byte % 16 = out + 8 := by
      change (out + 8 + 16 * threshold) % 16 = out + 8
      omega
    rw [applyByte, ite_eq_right hidentity, hhigh, hlow]
    by_cases htake : threshold ≠ 0 ∧ threshold ≤ carry + 8
    · rw [ite_eq_left htake]
      dsimp only [threshold, out] at *
      unfold carryOut base at *
      omega
    · rw [ite_eq_right htake]
      dsimp only [threshold, out] at *
      unfold carryOut base at *
      omega

/-- The three semantic forms recognized by `ComposeCarryPrefixBytes`.
The threshold uses the signed carry index. -/
inductive Transfer where
  | identity
  | constant (out : ℤ)
  | threshold (out atCarry : ℤ)
  deriving DecidableEq

def Transfer.apply : Transfer → ℤ → ℤ
  | .identity, carry => carry
  | .constant out, _ => out
  | .threshold out atCarry, carry => out + if atCarry ≤ carry then 1 else 0

def Transfer.compose (earlier later : Transfer) : Transfer :=
  match earlier, later with
  | .identity, _ => later
  | _, .identity => earlier
  | _, .constant out => .constant out
  | .constant out, _ => .constant (later.apply out)
  | .threshold out atCarry, .threshold _ _ =>
    let first := later.apply out
    if first = later.apply (out + 1) then .constant first else .threshold first atCarry

theorem Transfer.compose_apply (earlier later : Transfer) (carry : ℤ) :
    (earlier.compose later).apply carry = later.apply (earlier.apply carry) := by
  cases earlier <;> cases later <;> simp only [Transfer.compose, Transfer.apply] <;> try rfl
  rename_i earlyOut earlyThreshold lateOut lateThreshold
  by_cases hcarry : earlyThreshold ≤ carry
  · simp only [hcarry, ite_true]
    by_cases h₁ : lateThreshold ≤ earlyOut
    · have h₂ : lateThreshold ≤ earlyOut + 1 := by omega
      simp [h₁, h₂]
    · by_cases h₂ : lateThreshold ≤ earlyOut + 1
      · simp [h₁, h₂, hcarry]
      · simp [h₁, h₂]
  · simp only [hcarry, ite_false, add_zero]
    by_cases h₁ : lateThreshold ≤ earlyOut
    · have h₂ : lateThreshold ≤ earlyOut + 1 := by omega
      simp [h₁, h₂]
    · by_cases h₂ : lateThreshold ≤ earlyOut + 1
      · simp [h₁, h₂, hcarry]
      · simp [h₁, h₂]

def Transfer.code : Transfer → ℤ
  | .identity => 255
  | .constant out => out + 8
  | .threshold out atCarry => out + 8 + 16 * (atCarry + 8)

def Transfer.valid : Transfer → Prop
  | .identity => True
  | .constant out => -8 ≤ out ∧ out ≤ 7
  | .threshold out atCarry => -8 ≤ out ∧ out ≤ 6 ∧ -7 ≤ atCarry ∧ atCarry ≤ 7

theorem Transfer.code_correct (map : Transfer) (hvalid : map.valid) (carry : ℤ) :
    applyByte map.code carry = map.apply carry := by
  cases map with
  | identity => simp [Transfer.code, Transfer.apply, applyByte]
  | constant out =>
    obtain ⟨h₁, h₂⟩ := hvalid
    have h₃ : (out + 8) / 16 = 0 := by omega
    have h₄ : (out + 8) % 16 = out + 8 := by omega
    have h₅ : out + 8 ≠ 255 := by omega
    simp [Transfer.code, Transfer.apply, applyByte, h₃, h₄, h₅]
  | threshold out atCarry =>
    obtain ⟨h₁, h₂, h₃, h₄⟩ := hvalid
    have h₅ : (out + 8 + 16 * (atCarry + 8)) / 16 = atCarry + 8 := by omega
    have h₆ : (out + 8 + 16 * (atCarry + 8)) % 16 = out + 8 := by omega
    have h₇ : out + 8 + 16 * (atCarry + 8) ≠ 255 := by omega
    simp only [Transfer.code, Transfer.apply, applyByte, ite_eq_right h₇, h₅, h₆]
    by_cases h : atCarry ≤ carry
    · rw [ite_eq_left h, ite_eq_left ⟨by omega, by omega⟩]; omega
    · rw [ite_eq_right h, ite_eq_right (by omega)]; omega

theorem packed_streams {re im dr di : ℤ}
    (hre : 0 ≤ re ∧ re < 256) (him : 0 ≤ im ∧ im < 256)
    (hdr : 0 ≤ dr ∧ dr < 256) (hdi : 0 ≤ di ∧ di < 256) :
    let packed := re + 256 * im + 65536 * dr + 16777216 * di
    0 ≤ packed ∧ packed < 4294967296 ∧ packed % 256 = re ∧ packed / 256 % 256 = im ∧
      packed / 65536 % 256 = dr ∧ packed / 16777216 = di := by
  dsimp only
  omega

theorem coefficient_limb (offset index : ℕ) :
    (offset + 16 * index) / 32 =
      offset / 32 + index / 2 + (offset % 32 + 16 * (index % 2)) / 32 := by
  omega

/-- A lane uses its own warp for preceding limbs that it can reach. The
left halo addresses the same signed index for the first few lanes. -/
theorem shuffle_or_halo_index (begin lane lag : ℕ) :
    (if lag ≤ lane then (begin : ℤ) + (lane - lag : ℕ)
     else (begin : ℤ) - (lag - lane : ℕ)) = (begin : ℤ) + lane - lag := by
  split <;> omega

theorem truncate_twice (magnitude bucketDrop activeDrop : ℕ) :
    magnitude / 2 ^ bucketDrop / 2 ^ activeDrop =
      magnitude / 2 ^ (bucketDrop + activeDrop) := by
  rw [Nat.div_div_eq_div_mul, pow_add]

theorem truncation_relative (magnitude discarded retained : ℕ)
    (leading : 2 ^ (discarded + retained) ≤ magnitude) :
    (magnitude - magnitude / 2 ^ discarded * 2 ^ discarded) * 2 ^ retained < magnitude := by
  have hp : 0 < (2 : ℕ) ^ discarded := pow_pos (by decide) _
  have hm := Nat.mod_add_div' magnitude (2 ^ discarded)
  have he : magnitude - magnitude / 2 ^ discarded * 2 ^ discarded =
      magnitude % 2 ^ discarded := by omega
  rw [he]
  apply lt_of_lt_of_le _ leading
  rw [pow_add]
  exact Nat.mul_lt_mul_of_pos_right (Nat.mod_lt _ hp) (pow_pos (by decide) _)

def limbTransfer (limb : ℤ) : Transfer :=
  let out := carryOut limb (-8)
  if out = carryOut limb 7 then .constant out
  else .threshold out ((out + 1) * base - limb)

theorem limb_transfer_apply {limb carry : ℤ}
    (hl : -7 * (base - 1) ≤ limb ∧ limb ≤ 7 * (base - 1))
    (hc : -8 ≤ carry ∧ carry ≤ 7) :
    (limbTransfer limb).apply carry = carryOut limb carry := by
  have hb := carry_closed hl (show -8 ≤ (-8 : ℤ) ∧ (-8 : ℤ) ≤ 7 by omega)
  have ht := carry_closed hl (show -8 ≤ (7 : ℤ) ∧ (7 : ℤ) ≤ 7 by omega)
  have hvalid : (limbTransfer limb).valid := by
    dsimp only [limbTransfer]
    split
    · exact hb
    · simp only [Transfer.valid]
      unfold carryOut base at *
      omega
  have hcode : (limbTransfer limb).code = carryByte limb := by
    dsimp only [limbTransfer, carryByte]
    split <;> simp only [Transfer.code]
  rw [← Transfer.code_correct _ hvalid, hcode]
  exact carryByte_correct hl hc

def summarize : List Transfer → Transfer
  | [] => .identity
  | map :: maps => map.compose (summarize maps)

theorem summarize_append (first second : List Transfer) (carry : ℤ) :
    (summarize (first ++ second)).apply carry =
      (summarize second).apply ((summarize first).apply carry) := by
  induction first generalizing carry with
  | nil => simp [summarize, Transfer.apply]
  | cons map maps ih =>
    simp only [List.cons_append, summarize, Transfer.compose_apply, ih]

def carryAll (carry : ℤ) : List ℤ → List ℤ × ℤ
  | [] => ([], carry)
  | x :: xs =>
    let rest := carryAll (carryOut x carry) xs
    (digit x carry :: rest.1, rest.2)

theorem summary_matches_serial (limbs : List ℤ) (carry : ℤ)
    (hl : ∀ limb ∈ limbs, -7 * (base - 1) ≤ limb ∧ limb ≤ 7 * (base - 1))
    (hc : -8 ≤ carry ∧ carry ≤ 7) :
    (summarize (limbs.map limbTransfer)).apply carry = (carryAll carry limbs).2 := by
  induction limbs generalizing carry with
  | nil => simp [summarize, Transfer.apply, carryAll]
  | cons x xs ih =>
    have hx := hl x (by simp)
    simp only [List.map_cons, summarize, Transfer.compose_apply, limb_transfer_apply hx hc, carryAll]
    exact ih _ (fun limb hm => hl limb (by simp [hm])) (carry_closed hx hc)

/-- A signed end carry belongs at the position immediately beyond the
emitted words. A negative end carry expresses sign extension. -/
theorem carryAll_value (limbs : List ℤ) (carry : ℤ) :
    let out := carryAll carry limbs
    value out.1 + base ^ limbs.length * out.2 = value limbs + carry := by
  induction limbs generalizing carry with
  | nil => simp [carryAll, value]
  | cons limb limbs ih =>
    simp only [carryAll, value, List.length_cons, pow_succ]
    have h := ih (carryOut limb carry)
    have h' := carry_identity limb carry
    calc
      _ = digit limb carry + base *
          (value (carryAll (carryOut limb carry) limbs).1 +
            base ^ limbs.length * (carryAll (carryOut limb carry) limbs).2) := by ring
      _ = _ := by rw [h, mul_add]; omega

theorem fused_carry_exact (offset : ℕ) (coefficients linear : List ℤ) :
    let limbs := fuse offset coefficients linear
    let out := carryAll 0 limbs
    value out.1 + base ^ limbs.length * out.2 =
      polynomial coefficients * 2 ^ offset + value linear := by
  dsimp only
  rw [carryAll_value, fused_value, add_zero]

theorem multiply_add_exact (offset : ℕ) (x y linear : List ℤ) :
    let limbs := fuse offset (convolution x y) linear
    let out := carryAll 0 limbs
    value out.1 + base ^ limbs.length * out.2 =
      polynomial x * polynomial y * 2 ^ offset + value linear := by
  dsimp only
  rw [fused_carry_exact, convolution_value]

theorem final_carry_sign {low last : ℤ} {count : ℕ}
    (hlo : 0 ≤ low ∧ low < base ^ count) :
    low + base ^ count * last < 0 ↔ last < 0 := by
  have hbase : 0 < base ^ count := pow_pos base_pos _
  constructor
  · intro h
    by_contra hn
    have hproduct := mul_nonneg hbase.le (le_of_not_gt hn)
    omega
  · intro h
    have hproduct := mul_le_mul_of_nonneg_left (show last ≤ -1 by omega) hbase.le
    rw [mul_neg, mul_one] at hproduct
    omega

end FractalSharkProofs.ReferenceOrbit.GPU.FusedCarry
