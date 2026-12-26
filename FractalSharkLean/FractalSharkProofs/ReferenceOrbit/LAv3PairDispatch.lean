module
public import FractalSharkProofs.ReferenceOrbit.LAv3PairCost
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Connect the paired scalar guard to raw head fields. Separate the
set of instantiated entry points from the subset actually optimized.
The matrix describes the source dispatch. It is not a test of compilation. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.PairDispatch
open PairArithmetic PairScreen
open FractalSharkProofs.DirectPrecision (pow2)

inductive Mantissa where
  | single | double | pair
  deriving BEq, Repr, DecidableEq

structure Route where
  longCount : Bool
  hdr : Bool
  compressed : Bool
  kind : Mantissa
  deriving Repr, DecidableEq

def cases24 : List Route := do
  let long ← [false,true]
  let hdr ← [false,true]
  let compressed ← [false,true]
  let k ← [Mantissa.single,.double,.pair]
  return ⟨long,hdr,compressed,k⟩

def special (r : Route) : Bool :=
  r.kind == .pair && r.hdr && !r.longCount && !r.compressed

def cycle (r : Route) : Bool := r.kind != .pair || special r
def screen (r : Route) : Bool := r.hdr && cycle r

theorem routes :
    cases24.length = 24 ∧ cases24.Nodup ∧
    (cases24.filter cycle).length = 17 ∧ (cases24.filter screen).length = 9 ∧
    cases24.filter special = [⟨false,true,false,.pair⟩] := by decide +kernel

theorem covered (r : Route) : r ∈ cases24 := by
  rcases r with ⟨a,b,c,d⟩
  cases a <;> cases b <;> cases c <;> cases d <;> decide

/-- A hypothetical plain paired checkpoint has no shared exponent.
Injecting a constant exponent compares exactly the four raw words. -/
structure Plain where
  xh : BitVec 32
  xl : BitVec 32
  yh : BitVec 32
  yl : BitVec 32

def key (x : Plain) : Key := ⟨0,x.xh,x.xl,x.yh,x.yl⟩

theorem plainSound (x y : Plain) (h : matchesKey (key x) (key y) = true) : x = y := by
  have eq := sound _ _ h
  cases x
  cases y
  simpa [key] using eq

theorem plainReplay {α : Type} (step : Plain → Option Plain) (initial : Plain)
    (cap len : ℕ) (resume : ℕ → Plain → α) :
    let before := Online.plain step (cap/len) initial
    let after := Online.online step (fun x y => matchesKey (key x) (key y)) (cap/len) 0 0 initial initial
    resume (after.1*len) after.2 = resume (before.1*len) before.2 :=
  Online.downstream step _ plainSound cap len initial resume

/-- Saved=limit disables further matches. Otherwise Saved is bounded by
the number of returns before the current successful update. -/
def slot (saved done limit : ℕ) := saved = limit ∨ saved ≤ done

def update (saved now limit : ℕ) (equal : Bool) :=
  if now < 256 ∨ saved = limit then (saved,0)
  else if 0 < saved ∧ equal = true then
    (limit,PairCost.skipped (limit-now) (now-saved))
  else if now &&& (now-1) = 0 then (now,0)
  else (saved,0)

theorem transition {old done limit : ℕ} (ok : slot old done limit) (live : done < limit)
    (eq : Bool) :
    let result := update old (done+1) limit eq
    let saved := result.1
    let skip := result.2
    slot saved (done+1+skip) limit ∧ done+1+skip ≤ limit ∧
    (0 < skip → old < done+1 ∧ old ≠ 0 ∧ (done+1-old) ∣ skip ∧ saved = limit) := by
  unfold slot at ok ⊢
  simp only [update]
  split
  · simp only; omega
  · rename_i active
    split
    · rename_i matching
      have hp : 0 < done+1-old := by omega
      have parts := PairCost.periods (limit-(done+1)) _ hp
      simp only
      have dvd : done+1-old ∣ PairCost.skipped (limit-(done+1)) (done+1-old) := by
        rw [parts.1]
        exact dvd_mul_left _ _
      exact ⟨Or.inl trivial,by omega,fun _ => ⟨by omega,by omega,dvd,trivial⟩⟩
    · split <;> simp only <;> omega

theorem noWrap {done len cap saved bits : ℕ} (eq : Bool)
    (bound : cap < 2^bits) (live : done < cap/len)
    (ok : slot saved done (cap/len)) (positive : 0 < len) :
    let n := done+1+(update saved (done+1) (cap/len) eq).2
    n < 2^bits ∧ n*len ≤ cap ∧ (n*len)%2^bits = n*len := by
  intro n
  have le : n ≤ cap/len := (transition ok live eq).2.1
  have final := (Nat.le_div_iff_mul_le positive).mp le
  exact ⟨lt_of_le_of_lt (le.trans (Nat.div_le_self _ _)) bound,
    final,Nat.mod_eq_of_lt (lt_of_le_of_lt final bound)⟩

def bin (head : ℕ) : ℤ := (((head%sign)/fraction:ℕ):ℤ)-127

/-- The legal bin test implies a finite normal head. No assumption that
rounding has already normalized the *pair* enters the test. -/
theorem headRange {head : ℕ} {x : ℚ} (good : PairArithmetic.decode head = some x)
    (lo : -1 ≤ bin head) (hi : bin head ≤ 0) :
    (2:ℚ)^bin head ≤ |x| ∧ |x| < 2 * (2:ℚ)^bin head := by
  have small := Nat.mod_lt (head%sign) (show 0 < fraction by decide)
  have up : ((head%sign%fraction:ℕ):ℚ) < fraction := by exact_mod_cast small
  have low : (0:ℚ) ≤ ((head%sign%fraction:ℕ):ℚ) := by positivity
  have hn : (head%sign)/fraction ≠ 0 := by unfold bin at lo; omega
  have mag : magnitude (head%sign) =
      (1 + ((head%sign%fraction:ℕ):ℚ)/fraction) * (2:ℚ)^bin head := by
    simp only [magnitude,ite_eq_right hn,pow2,bin]
  have band : 1 ≤ 1 + ((head%sign%fraction:ℕ):ℚ)/fraction ∧
      1 + ((head%sign%fraction:ℕ):ℚ)/fraction < 2 := by
    have pos : (0:ℚ) < fraction := by decide
    have u := (div_lt_one pos).mpr up
    constructor <;> linarith [div_nonneg low pos.le]
  have p : 0 < (2:ℚ)^bin head := by positivity
  have abs : |x| = magnitude (head%sign) := by
    have nonneg : 0 ≤ magnitude (head%sign) := by
      rw [mag]; exact mul_nonneg (by linarith [band.1]) p.le
    have hb : head < 2*sign := by
      by_contra h
      simp [PairArithmetic.decode,h] at good
    have hf : (head%sign)/fraction < 255 := by unfold bin at hi; omega
    by_cases hs : head < sign
    · simp [PairArithmetic.decode,hb,hf,hs] at good
      rw [← good,abs_of_nonneg nonneg]
    · simp [PairArithmetic.decode,hb,hf,hs] at good
      rw [← good,abs_neg,abs_of_nonneg nonneg]
  rw [abs,mag]
  exact ⟨by simpa using mul_le_mul_of_nonneg_right band.1 p.le,
    mul_lt_mul_of_pos_right band.2 p⟩

structure Words where
  exp : ℤ
  head : ℕ
  tail : ℕ
  hi : ℚ
  lo : ℚ

def tested (w : Words) : Prop :=
  PairArithmetic.decode w.head = some w.hi ∧ PairArithmetic.decode w.tail = some w.lo ∧
  -(2^26) ≤ w.exp ∧ w.exp ≤ 3 ∧ -1 ≤ bin w.head ∧ bin w.head ≤ 0 ∧ |w.lo| ≤ 1/2^20

noncomputable def express (w : Words) : Component := ⟨w.exp,bin w.head,w.hi,w.lo⟩

theorem valid (w : Words) (h : tested w) : (express w).valid := by
  obtain ⟨head,_,l,u,a,b,t⟩ := h
  obtain ⟨lower,upper⟩ := headRange head a b
  refine ⟨l,u,a,b,?_,?_,?_⟩
  · simpa [express] using (Rat.cast_le (K := ℝ)).mpr lower
  · simpa [express] using (Rat.cast_lt (K := ℝ)).mpr upper
  · simpa [express] using (Rat.cast_le (K := ℝ)).mpr t

theorem admitted (x y a b : Words) (vx : tested x) (vy : tested y)
    (va : tested a) (vb : tested b) (da : bin a.head = 0) (db : bin b.head = 0)
    (hi : max (x.exp+bin x.head) (y.exp+bin y.head) ≤ -1)
    (far : max a.exp b.exp + 3 ≤ max (x.exp+bin x.head) (y.exp+bin y.head)) :
    Pass (combine (express x) (express y)) (combine (express a) (express b))
      (max (x.exp+bin x.head) (y.exp+bin y.head)) :=
  ⟨hi,express x,express y,express a,express b,valid x vx,valid y vy,valid a va,valid b vb,
    da,db,rfl,far,rfl,rfl⟩

/-- Bounds for the classifier and for doubled bins with two further
one-bit shifts. These do not cover arithmetic outside the tested range. -/
theorem exponents (x y : Words) (vx : tested x) (vy : tested y) :
    let a := x.exp+bin x.head
    let b := y.exp+bin y.head
    (-(2^28) < 2*a-2 ∧ 2*a+2 < 2^31 ∧ -(2^31) < a-b ∧ a-b < 2^31 ∧
      -(2^31) < x.exp+3 ∧ x.exp+3 < 2^31) := by
  unfold tested at vx vy
  dsimp only
  omega

end FractalSharkProofs.ReferenceOrbit.LAv3.PairDispatch
