module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ScaledDisk
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.StoredCorrection
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Signed integer center update shared by both host certificate scans.
All temporary sums and products are unbounded. Only the four final
coordinates are floored. The imaginary-zero specialization checks the
old state, so it also applies to the initial step of a complex orbit. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.HostFive
open IntegerScan (G Pair)

def numerators (z d : Pair) : Pair × Pair :=
  let x := z.x
  let y := z.y
  let u := d.x
  let v := d.y
  if y = 0 ∧ v = 0 then (⟨x*x,0⟩,⟨x*u,0⟩)
  else
    let s := x+y
    let p := x*u
    let q := y*v
    (⟨s*(x-y),x*y⟩,⟨p-q,s*(u+v)-p-q⟩)

theorem signed (z d : Pair) :
    numerators z d =
      (⟨z.x*z.x-z.y*z.y,z.x*z.y⟩,⟨z.x*d.x-z.y*d.y,z.x*d.y+z.y*d.x⟩) := by
  simp only [numerators]
  split
  · next h => simp [h.1,h.2]
  · congr 2 <;> ring

-- This equality includes negative odd inputs. Truncation towards zero
-- would not implement the integer right shift used in the disk proof.
theorem half (x : ℤ) (k : ℕ) :
    x >>> k = (2*x) >>> (k+1) := by
  rw [Int.shiftRight_eq_div_pow,Int.shiftRight_eq_div_pow,pow_succ,Nat.cast_mul,Nat.cast_ofNat,
    mul_comm 2 x, Int.mul_ediv_mul_of_pos_left]
  decide

def update (bits : ℕ) (c : Pair) (s : IntegerScan.State) : Pair × Pair :=
  let (square,slope) := numerators s.z s.d
  (⟨(square.x >>> bits) + c.x,(square.y >>> (bits-1)) + c.y⟩,
   ⟨(slope.x >>> (bits-1)) + (2:ℤ)^bits,slope.y >>> (bits-1)⟩)

def replace (g : G) (c : Pair) (advance : IntegerScan.State → IntegerScan.State) (s : IntegerScan.State) : IntegerScan.State :=
  let (x,d) := update g.fractionBits c s
  { advance s with z := x, d := d }

theorem formula (g : G) (pos : 0 < g.fractionBits) (c : Pair) (s : IntegerScan.State) :
    update g.fractionBits c s =
    (⟨((s.z.x*s.z.x-s.z.y*s.z.y) >>> g.fractionBits) + c.x,
       ((2*s.z.x*s.z.y) >>> g.fractionBits) + c.y⟩,
     ⟨((2*(s.z.x*s.d.x-s.z.y*s.d.y)) >>> g.fractionBits) + (2:ℤ)^g.fractionBits,
       (2*(s.z.x*s.d.y+s.z.y*s.d.x)) >>> g.fractionBits⟩) := by
  have sh (x : ℤ) : x >>> (g.fractionBits-1) = (2*x) >>> g.fractionBits := by
    simpa [Nat.sub_add_cancel pos] using half x (g.fractionBits-1)
  simp only [update,signed,sh,mul_assoc]

-- A function equality rewrites the transition at every iteration. It
-- also preserves the proper-divisor checks and the polling schedule.
theorem conventional (g : G) (pos : 0 < g.fractionBits) (n : ℕ) (c : Pair) (r : ℤ) :
    replace g c (IntegerScan.step g n c r) = IntegerScan.step g n c r := by
  funext s
  simp [replace,formula g pos,IntegerScan.step,IntegerScan.down,IntegerScan.unit,
    Int.shiftRight_eq_div_pow]

theorem correcting (g : G) (pos : 0 < g.fractionBits) (n k : ℕ) (c : Pair) (r C : ℤ) :
    replace g c (ScaledDisk.step g n k c r C) = ScaledDisk.step g n k c r C := by
  funext s
  simp [replace,formula g pos,ScaledDisk.step,IntegerScan.unit]

def walk (step : IntegerScan.State → IntegerScan.State) (reject : ℕ → IntegerScan.State → Bool) (stop : ℕ → Bool) :
    ℕ → ℕ → IntegerScan.State → Option IntegerScan.State
  | 0, _, s => some s
  | n+1, i, s =>
    if i%64 = 0 ∧ stop i then none
    else if reject i s then none
    else walk step reject stop n (i+1) (step s)

theorem sameScan (g : G) (pos : 0 < g.fractionBits) (norm keep : ℕ) (a : Pair)
    (r C : ℤ) (p : ℕ) (stop : ℕ → Bool) (n i : ℕ) (s : IntegerScan.State) :
    walk (replace g a (ScaledDisk.step g norm keep a r C))
      (fun j b => DualRadius.reject g p j (ScaledDisk.grow C b)) stop n i s =
      ScaledDisk.scan g norm keep a r C p stop n i s := by
  rw [correcting g pos]
  induction n generalizing i s with
  | zero => rfl
  | succ n ih => simp only [walk,ScaledDisk.scan,ih]

-- The shortened norms are immediately squared. For a negative input,
-- floor(-x) has the same square as ceil(x).
theorem away (x : ℤ) (s : ℕ) :
    (if x < 0 then x >>> s else -((-x) >>> s))^2 = (-((-|x|) >>> s))^2 := by
  split
  · next h => simp [abs_of_neg h]
  · next h => simp [abs_of_nonneg (le_of_not_gt h)]

-- The small term occupies only the zero low positions of the linear
-- term. Even if the linear term is exactly divisible, the upward
-- quotient is forced to the next integer.
theorem positiveLow (g : G) (x y : ℤ) (s : ℕ) (hs : s ≤ g.fractionBits)
    (lo : 0 < y) (hi : y < 2^s) :
    ScaledDisk.ceil g (x*2^s+y) = (x >>> (g.fractionBits-s))+1 := by
  let B : ℤ := 2^(g.fractionBits-s)
  have bp : 0 < B := by unfold B; positivity
  have sp : 0 < (2:ℤ)^s := by positivity
  have fact : (2:ℤ)^g.fractionBits = B*2^s := by
    unfold B
    rw [← pow_add,Nat.sub_add_cancel hs]
  rw [Int.shiftRight_eq_div_pow,Nat.cast_pow,Nat.cast_ofNat]
  change ScaledDisk.ceil g _ = x/B+1
  have div := Int.ediv_mul_le x bp.ne'
  have next : x < (x/B+1)*B := (Int.ediv_lt_iff_lt_mul bp).mp (by omega)
  apply le_antisymm
  · rw [ScaledDisk.ceil_iff,fact,← mul_assoc]
    have bound : x+1 ≤ (x/B+1)*B := by omega
    have m := mul_le_mul_of_nonneg_right bound sp.le
    rw [add_mul,one_mul] at m
    omega
  · by_contra! wrong
    have h : ScaledDisk.ceil g (x*2^s+y) ≤ x/B := by omega
    rw [ScaledDisk.ceil_iff,fact,← mul_assoc] at h
    have m := mul_le_mul_of_nonneg_right div sp.le
    omega

theorem squareFits {r : ℤ} {w s : ℕ} (lo : 0 < r) (hi : r < 2^w)
    (guard : w ≤ s/2) : 0 < r*r ∧ r*r < 2^s := by
  have a : w+w ≤ s := by omega
  refine ⟨by positivity,(mul_lt_mul_of_pos_right hi lo).trans ?_⟩
  refine (mul_lt_mul_of_pos_left hi (by positivity : 0 < (2:ℤ)^w)).trans_le ?_
  rw [← pow_add]
  exact pow_le_pow_right₀ (by decide) a

theorem slopeFits {r t : ℤ} {u v s : ℕ} (hr : 0 < r) (ht : 0 < t)
    (ur : r < 2^u) (vt : t < 2^v) (guard : u < s ∧ v < s-u) :
    0 < 2*t*r ∧ 2*t*r < 2^s := by
  have a : v+u+1 ≤ s := by omega
  rw [mul_assoc]
  refine ⟨by positivity,lt_of_lt_of_le ?_ (pow_le_pow_right₀ (by decide : (1:ℤ) ≤ 2) a)⟩
  rw [pow_succ',pow_add]
  exact mul_lt_mul_of_pos_left ((mul_lt_mul_of_pos_right vt hr).trans
    (mul_lt_mul_of_pos_left ur (by positivity))) (by decide)

theorem commonShift {m a b : ℕ} (ha : m ≤ a) (hb : m ≤ b) (v r u t : ℤ) :
    (v*r*2^(a-m+1)+u*t*2^(b-m))*2^m = 2*(v*2^a)*r+u*2^b*t := by
  rw [pow_succ',add_mul,mul_assoc (v*r),mul_assoc (u*t),mul_assoc (2:ℤ),
    ← pow_add,← pow_add,Nat.sub_add_cancel ha,Nat.sub_add_cancel hb]
  ring

-- Count square and multiplication prices separately. A widened sum
-- product is priced separately from a plain full-width multiplier.
theorem wins (mul sq sumMul extra : ℕ) :
    3*mul+2*sumMul+extra < 5*mul+2*sq ↔ 2*sumMul+extra < 2*mul+2*sq := by omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.HostFive
