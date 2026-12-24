module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnFinish
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! DirectConvolution.cuh uses a different transfer representation from the
NTT byte and the two-column wide threshold. Take the signed high word of
the preceding pair before scanning. Only the residual {-1,0,1} remains.
The following proofs include negative loans and the two exceptional edges. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnScan
open FusedCarry WideCarry

def radix : ℤ := 18446744073709551616
abbrev Trit (b : ℤ) := -1 ≤ b ∧ b ≤ 1

/-- Slot selection agrees with shifting two bits per biased input.
The three slots encode the outputs biased by one. -/
def read (q b : ℤ) :=
  (if b = -1 then q else if b = 0 then q/4 else q/16)%4-1

def encode (a b c : ℤ) := a+1+4*(b+1)+16*(c+1)
def compose (next prev : ℤ) :=
  encode (read next (read prev (-1))) (read next (read prev 0)) (read next (read prev 1))

def validCode (q : ℤ) := ∀ b : ℤ, Trit b → Trit (read q b)

theorem slots {a b c : ℤ} (ha : Trit a) (hb : Trit b) (hc : Trit c) :
    0 ≤ encode a b c ∧ encode a b c < 64 ∧ read (encode a b c) (-1) = a ∧
    read (encode a b c) 0 = b ∧ read (encode a b c) 1 = c := by
  unfold Trit at *
  norm_num [read,encode]
  omega

theorem identity (b : ℤ) (h : Trit b) : read 36 b = b := by
  unfold Trit at h
  unfold read
  split_ifs <;> omega

theorem merged {x y : ℤ} (hx : validCode x) (hy : validCode y) :
    validCode (compose y x) ∧ 0 ≤ compose y x ∧ compose y x < 64 ∧
    ∀ b, Trit b → read (compose y x) b = read y (read x b) := by
  have good (b : ℤ) (hb : Trit b) := hy _ (hx b hb)
  obtain ⟨lo,hi,a,b,c⟩ := slots (good (-1) (by decide)) (good 0 (by decide)) (good 1 (by decide))
  have eq (t : ℤ) (ht : Trit t) : read (compose y x) t = read y (read x t) := by
    unfold Trit at ht
    rcases (show t = -1 ∨ t = 0 ∨ t = 1 by omega) with rfl|rfl|rfl
    · exact a
    · exact b
    · exact c
  exact ⟨fun t ht => (eq t ht).symm ▸ good t ht,lo,hi,eq⟩

/-- `low + previous` before 64-bit wrapping. `carry` is the signed
quotient. Two boundary tests repair just the first or last slot. -/
def transferCode (u : ℤ) :=
  21*(u/radix+1) - (if u%radix = 0 then 1 else 0) +
    (if u%radix = radix-1 then 16 else 0)

def room (u : ℤ) := -radix < u ∧ u < 2*radix-1

theorem adjustment {v h : ℤ} (lo : 0 ≤ v) (hi : v < radix) (prev : |h| < 2^55) :
    room (v+h) ∧ (v+h)/radix =
      (if (v+h)%radix < v then 1 else 0) - (if h < 0 then 1 else 0) := by
  rw [abs_lt] at prev
  unfold room radix at *
  split_ifs <;> omega

set_option maxHeartbeats 1200000 in
theorem encoded {u : ℤ} (h : room u) :
    0 ≤ transferCode u ∧ transferCode u < 64 ∧ validCode (transferCode u) ∧
    ∀ b, Trit b → read (transferCode u) b = (u+b)/radix := by
  have bound (b : ℤ) (hb : Trit b) : Trit ((u+b)/radix) := by
    unfold room radix at h
    unfold Trit radix at *
    omega
  have eq : transferCode u = encode ((u+ -1)/radix) ((u+0)/radix) ((u+1)/radix) := by
    unfold room radix at h
    unfold transferCode encode radix
    split_ifs <;> omega
  rw [eq]
  obtain ⟨lo,hi,a,b,c⟩ := slots (bound (-1) (by decide)) (bound 0 (by decide)) (bound 1 (by decide))
  refine ⟨lo,hi,?_,?_⟩
  · intro t ht
    unfold Trit at ht
    rcases (show t = -1 ∨ t = 0 ∨ t = 1 by omega) with rfl|rfl|rfl
    · rw [a]; exact bound (-1) (by decide)
    · rw [b]; exact bound 0 (by decide)
    · rw [c]; exact bound 1 (by decide)
  · intro t ht
    unfold Trit at ht
    rcases (show t = -1 ∨ t = 0 ∨ t = 1 by omega) with rfl|rfl|rfl
    · exact a
    · exact b
    · exact c

/-- The three CUDA shuffles conceptually split two signed 96-bit
columns at bit 64 after adding the overlapping 32-bit fields. -/
theorem overlap (a b c d e f : ℤ)
    (ha : 0 ≤ a ∧ a < base) :
    let x := a+base*b+radix*c
    let y := d+base*e+radix*f
    low x y 0 = a+base*((b+d)%base) ∧ high x y 0 = base*f+e+c+(b+d)/base := by
  intro x y
  have h := WideCarry.split x y 0
  unfold x y at h ⊢
  unfold base radix at *
  omega

/-- Establish the carry into the next pair and its emitted digit at
the same time. The input bound follows from the two original columns,
independently of any previous residual bit. -/
theorem advance {x y h b : ℤ} (prev : |h| < 2^55) (hb : Trit b) :
    let u := low x y 0 + h
    validCode (transferCode u) ∧
    read (transferCode u) b + high x y 0 = high x y (h+b) ∧
    (u+b)%radix = low x y (h+b) := by
  intro u
  have a := WideCarry.split x y 0
  have k := WideCarry.split x y (h+b)
  have room' : room u := (adjustment a.1 a.2.1 prev).1
  obtain ⟨_,_,good,r⟩ := encoded room'
  refine ⟨good,?_⟩
  rw [r b hb]
  unfold u
  unfold radix base at *
  omega

def prefixCode : List ℤ → ℤ
  | [] => 36
  | x::xs => compose (prefixCode xs) x

def execute : List ℤ → ℤ → ℤ
  | [],b => b
  | x::xs,b => execute xs (read x b)

theorem prefix_correct (xs : List ℤ) (ok : ∀ q ∈ xs, validCode q) :
    validCode (prefixCode xs) ∧ ∀ b, Trit b → read (prefixCode xs) b = execute xs b := by
  induction xs with
  | nil =>
    exact ⟨fun b h => by rw [prefixCode,identity b h]; exact h,identity⟩
  | cons x xs ih =>
    obtain ⟨a,b⟩ := List.forall_mem_cons.mp ok
    obtain ⟨c,e⟩ := ih b
    obtain ⟨d,_,_,f⟩ := merged a c
    exact ⟨d,fun t ht => (f t ht).trans (e _ (a _ ht))⟩

theorem grouping (xs ys : List ℤ) (hx : ∀ q ∈ xs, validCode q)
    (hy : ∀ q ∈ ys, validCode q) (b : ℤ) (h : Trit b) :
    read (compose (prefixCode ys) (prefixCode xs)) b = read (prefixCode (xs++ys)) b := by
  obtain ⟨a,ax⟩ := prefix_correct xs hx
  obtain ⟨c,cy⟩ := prefix_correct ys hy
  have joined := (prefix_correct (xs++ys) (fun q m => (List.mem_append.mp m).elim (hx q) (hy q))).2 b h
  rw [(merged a c).2.2.2 b h,cy _ (a _ h),ax _ h,joined]
  clear hx hy a ax c cy joined h
  induction xs generalizing b with
  | nil => rfl
  | cons x xs ih => exact ih _

/-- CUDA compares the low two slots with the upper two slots.
If equal, the final transfer ignores every earlier carry. This applies
to each inclusive prefix when every participating lane passes the vote. -/
theorem constant_prefix (xs : List ℤ) (hx : ∀ q ∈ xs, validCode q)
    (q : ℤ) (hq : validCode q) (same : q % 16 = q / 4) (b : ℤ) (hb : Trit b) :
    read (prefixCode (xs ++ [q])) b = read q b := by
  have hy : ∀ t ∈ [q], validCode t := by simpa using hq
  have ok := (prefix_correct xs hx).1
  rw [← grouping xs [q] hx hy b hb, (merged ok (prefix_correct [q] hy).1).2.2.2 b hb,
    (prefix_correct [q] hy).2 _ (ok _ hb), execute, execute]
  generalize read (prefixCode xs) b = a
  have codes : q = 0 ∨ q = 21 ∨ q = 42 ∨ q = 63 := by
    have top : q / 16 = 0 ∨ q / 16 = 1 ∨ q / 16 = 2 ∨ q / 16 = 3 := by omega
    rcases top with t|t|t|t <;> omega
  unfold read
  rcases codes with rfl|rfl|rfl|rfl <;> split_ifs <;> decide

/-- Reconstruct the signed value of the complete stream with the
final high word and residual carry. A signed terminal extension is essential. -/
def fused : List (ℤ × ℤ) → ℤ → ℤ → ℤ
  | [],h,b => h+b
  | (x,y)::xs,h,b =>
    let u := low x y 0+h
    (u+b)%radix + radix*fused xs (high x y 0) (read (transferCode u) b)

theorem exact_stream {m : ℕ} (width : m ≤ 2^20) (xs : List (ℤ × ℤ))
    (ok : ∀ p ∈ xs, safe m p.1 ∧ safe m p.2)
    (h b : ℤ) (prev : |h| < 2^55) (hb : Trit b) :
    fused xs h b = value (columns xs)+h+b := by
  induction xs generalizing h b with
  | nil => simp [fused,columns,value]
  | cons p xs ih =>
    obtain ⟨x,y⟩ := p
    obtain ⟨⟨rx,ry⟩,rest⟩ := List.forall_mem_cons.mp ok
    have init : valid m 0 := by simpa [valid] using (capacity width).1
    have small := (closed width ry (closed width rx init).2).2
    have bound : |high x y 0| < 2^55 := lt_of_le_of_lt small (capacity width).2.2.2.2
    obtain ⟨good,hi,lo⟩ := advance (x := x) (y := y) prev hb
    have ok' := good _ hb
    rw [fused,ih rest _ _ bound ok',lo]
    have eq := (WideCarry.split x y (h+b)).2.2
    rw [add_comm (read _ _)] at hi
    rw [add_assoc (value _),hi,show columns ((x,y)::xs) = x::y::columns xs from rfl,value,value]
    unfold radix base at *
    omega

theorem published {m : ℕ} (width : m ≤ 2^20) {xs : List ℤ}
    (ok : TileStream.bounded xs (limit m)) :
    fused (ColumnFinish.pair xs) 0 0 = ColumnFinish.total m xs := by
  rw [exact_stream width _ (ColumnFinish.all_safe ok) _ _ (by decide) (by decide),
    ColumnFinish.exact_total width ok, ColumnFinish.pairs, add_zero, add_zero]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnScan
