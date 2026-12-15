module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.MontgomeryVariants
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Portfolio
import Mathlib.Tactic.Ring

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Geometry

open Schedule
/-! Storage, convolution digit, residue and accumulator widths are independent.
The alternate rings below are screens. Checking a root and a lifting range
does not validate a CUDA butterfly, conversion code or the inverse layout. -/

structure RingSpec where
  modulus : ℕ
  root25 : ℕ
  deriving Repr

def small : RingSpec := ⟨2013265921,1149491290⟩
def secondSmall : RingSpec := ⟨1811939329,209208363⟩
def medium : RingSpec := ⟨140738528542721,21966822592442⟩
def gold : RingSpec := ⟨Montgomery.prime,5456943929260765144⟩
def wide : RingSpec := ⟨39614081257148775820397903873,19950907060304622580663188708⟩
def huge : RingSpec :=
  ⟨170141183460469232709364739622490341377,138108172562947388635025543774610481863⟩

def squareMod (p x : ℕ) : ℕ → ℕ
  | 0 => x%p
  | n+1 => let r := squareMod p x n; (r*r)%p

theorem power (p x n : ℕ) : squareMod p x n = (x^(2^n))%p := by
  induction n with
  | zero => simp [squareMod]
  | succ n ih => rw [squareMod,ih,← Nat.mul_mod,pow_succ,mul_two,pow_add]

-- Half-order -1 gives the radix-two cancellation pairs even over
-- an odd composite ring. No primality assumption for this test.
def test (r : RingSpec) := decide (2 < r.modulus ∧ r.modulus%2 = 1 ∧
  squareMod r.modulus r.root25 24 = r.modulus-1)

theorem roots : [small,secondSmall,medium,gold,wide,huge].all test = true := by
  decide +kernel

theorem half_order (r : RingSpec) (ok : test r = true) {s : ℕ}
    (lo : 1 ≤ s) (hi : s ≤ 25) :
    ((r.root25^(2^(25-s)))^(2^(s-1))) % r.modulus = r.modulus-1 := by
  rw [← pow_mul,← pow_add,show 25-s+(s-1)=24 by omega,← power]
  exact (of_decide_eq_true ok).2.2

inductive Field | narrow | medium48 | gold64 | crt | wide96 | wide128
  deriving Repr, BEq, Inhabited

def fields := [Field.narrow,.medium48,.gold64,.crt,.wide96,.wide128]
def Field.capacity : Field → ℕ
  | .narrow => small.modulus
  | .medium48 => medium.modulus
  | .gold64 => gold.modulus
  | .crt => small.modulus * secondSmall.modulus
  | .wide96 => wide.modulus
  | .wide128 => huge.modulus

def Field.bits : Field → ℕ
  | .narrow | .crt => 31
  | .medium48 => 48
  | .gold64 => 64
  | .wide96 => 96
  | .wide128 => 128

def Field.channels (f : Field) := if f == .crt then 2 else 1
def envelope (width length : ℕ) := 12*length*(2^width-1)^2

structure Shape where
  storageWords : ℕ
  stages : ℕ
  channels : ℕ
  residueWords : ℕ
  productWords : ℕ
  fits : Bool
  deriving Repr, Inhabited

-- Exponent padding is applied separately from digit rounding, so the
-- plan remains sufficient if the two operands start on different lanes.
def shape (f : Field) (store digit zBits dBits gap : ℕ) : Shape :=
  let z := rounds zBits digit + rounds gap digit
  let d := if dBits == 0 then 0 else rounds dBits digit + rounds gap digit
  let s := Plan.stages 1 (need z d)
  ⟨rounds zBits store,s,f.channels,rounds f.bits 32,rounds (2*f.bits) 32,
   decide (0 < store ∧ 0 < digit ∧ 0 < zBits ∧ s ≤ 25 ∧
     2*envelope digit (2^s) < f.capacity)⟩

theorem storage (n w k : ℕ) (hw : 0 < w) :
    rounds n w ≤ k ↔ n ≤ k*w := rounds_le hw

theorem recover {f : Field} {store digit z d gap : ℕ} {x : ℤ}
    (ok : (shape f store digit z d gap).fits = true)
    (smallCoeff : x.natAbs ≤ envelope digit (2^(shape f store digit z d gap).stages)) :
    FusedCarry.centered f.capacity (x%f.capacity).toNat = x := by
  have odd : f.capacity%2 = 1 := by cases f <;> decide +kernel
  apply Alternatives.lift _ _ odd
  apply lt_of_le_of_lt (Nat.mul_le_mul_left 2 smallCoeff)
  exact (of_decide_eq_true ok).2.2.2.2

theorem intermediate {f : Field} {a b : ℕ} (ha : a < 2^f.bits) (hb : b < 2^f.bits) :
    a*b < 2^(2*f.bits) := by
  rw [two_mul,pow_add]
  exact Nat.mul_lt_mul_of_lt_of_lt ha hb

theorem cliff :
    ([16,20,24,28,32,40].map (fun w => (shape .gold64 32 w 320000 0 0).stages)) =
      [16,15,15,15,15,14] ∧
    (shape .gold64 32 40 320000 0 0).fits = false ∧
    (shape .wide128 32 40 320000 0 0).fits = true ∧
    (shape .wide96 32 40 320000 0 0).fits = false := by decide +kernel

theorem two_prime (x : ℤ) :
    Products.crt (x%small.modulus) (x%secondSmall.modulus) = x%Field.crt.capacity :=
  Products.crt_exact x

-- A stage reduction is insufficient if the field consumes its saving
-- in channels, additional exchanges, CRT and normalization.
def bill (nr : Bool) (s : Shape) (cuts : ℕ) : Portfolio.Bill :=
  let n := 2^s.stages
  let streams := if nr then 4 else 2
  ⟨s.channels*work nr s.stages,s.channels*products nr*n,
   s.residueWords*s.channels*exchange nr s.stages cuts,
   if s.stages ≤ 10 then 0 else matrixBarriers (cuts+1),
   (s.channels-1)*streams*n,0,s.residueWords*s.channels*streams*n⟩

theorem stage_budget (nr : Bool) (s oldPrice newPrice extra : ℕ) :
    work nr s*newPrice + extra < work nr (s+1)*oldPrice ↔
    work nr s*newPrice + extra < (2*work nr s + transforms nr*2^s)*oldPrice := by
  rw [halve_stage]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Geometry
