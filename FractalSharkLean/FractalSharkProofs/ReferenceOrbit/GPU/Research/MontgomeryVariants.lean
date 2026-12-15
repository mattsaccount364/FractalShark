module

public import FractalSharkProofs.ReferenceOrbit.GPU.Montgomery
import Mathlib.Tactic.Ring

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.MontgomeryVariants

open Montgomery

/-! B is a half-word, R = B². Only the first product needs both halves.
All counts below refer to the abstract straight-line operations before
instruction selection. In particular a CUDA multiply need not cost one cycle. -/
def B : ℕ := 4294967296

-- Unsigned negation of x + (x << 32), reduced to a single word.
def negShift (x : ℕ) := lo (radix + radix*B - (x+x*B))
def top (m : ℕ) := m - m/B - (if m/B < m%B then 1 else 0)
def carry (x : ℕ) := if x = 0 then 0 else 1

theorem multiplier {x : ℕ} (hx : x < radix) :
    negShift x = lo (x*negativeInverse) := by
  have e : (radix + radix*B - (x+x*B)) + x*radix =
      x*negativeInverse + (1+B)*radix := by
    unfold radix B negativeInverse at *
    omega
  have h := congrArg lo e
  simpa only [lo,Nat.add_mul_mod_self_right,negShift] using h

theorem high {m : ℕ} (hm : m < radix) : top m = hi (m*prime) := by
  unfold top hi prime B radix at *
  split <;> omega

theorem lower (a b : ℕ) :
    let w := Montgomery.products a b
    lo (w.productLow + w.correctionLow) = 0 ∧
    hi (w.productLow + w.correctionLow) = carry w.productLow := by
  have h := low_cancels a b
  change (a*b + (Montgomery.products a b).multiplier * prime) % radix = 0 at h
  rw [Nat.add_mod] at h
  let x := lo (a*b)
  let y := lo ((Montgomery.products a b).multiplier * prime)
  change (x+y) % radix = 0 at h
  change lo (x+y) = 0 ∧ hi (x+y) = carry x
  have hx : x < radix := Nat.mod_lt _ (by decide)
  have hy : y < radix := Nat.mod_lt _ (by decide)
  refine ⟨h,?_⟩
  unfold hi carry radix at *
  split <;> omega

def fast (a b : ℕ) :=
  let x := lo (a*b)
  let u := hi (a*b) + top (negShift x) + carry x
  correct ⟨0,lo u,hi u⟩

/-- Includes the 129th bit and conditional final subtraction, even when
the input product is outside the usual canonical range. -/
theorem equivalent (a b : ℕ) : fast a b = run a b := by
  have hm : lo (lo (a*b)*negativeInverse) < radix := Nat.mod_lt _ (by decide)
  have hx : lo (a*b) < radix := Nat.mod_lt _ (by decide)
  obtain ⟨l,c⟩ := lower a b
  dsimp only [Montgomery.products] at l c
  unfold fast run addWords
  dsimp only [Montgomery.products]
  rw [multiplier hx,high hm,l,c]

theorem domain (x : ℕ) (hx : x < prime) : fast (fast x rSquared) 1 = x := by
  simpa only [equivalent] using exit_enter x hx

/-- Alternative REDC in two dependent 32-bit rounds. The low digit of
the prime is one. No implicit truncation of the accumulator is allowed. -/
def digit (t : ℕ) := (B-t%B)%B
def step (t : ℕ) := (t+digit t*prime)/B
theorem step_spec (t : ℕ) : step t * B = t + digit t*prime := by
  unfold step digit B prime
  omega

theorem two_rounds (a b : ℕ) : step (step (a*b)) = hi (unreduced a b) := by
  let t := a*b
  let m := digit t + B*digit (step t)
  have hm : m < radix := by unfold m digit B radix; omega
  have e : step (step t) * radix = t + m*prime := by
    change step (step t) * (B*B) = _
    rw [← Nat.mul_assoc,step_spec,Nat.add_mul,step_spec]
    unfold m
    ring
  have canc : (t+m*prime)%radix = 0 := by rw [← e,Nat.mul_mod_left]
  have um : (Montgomery.products a b).multiplier < radix := Nat.mod_lt _ (by decide)
  have uc := low_cancels a b
  change (t+(Montgomery.products a b).multiplier*prime)%radix = 0 at uc
  have uniq : m = (Montgomery.products a b).multiplier := by
    have h : m*prime ≡ (Montgomery.products a b).multiplier*prime [MOD radix] :=
      Nat.ModEq.add_left_cancel' t (show (t+m*prime)%radix =
        (t+(Montgomery.products a b).multiplier*prime)%radix from canc.trans uc.symm)
    have inv : (prime*(B+1)) ≡ 1 [MOD radix] := by decide +kernel
    have eq : m*1 ≡ (Montgomery.products a b).multiplier*1 [MOD radix] :=
      (inv.mul_left m).symm.trans (by
      rw [← Nat.mul_assoc]
      exact (h.mul_right (B+1)).trans (by rw [Nat.mul_assoc]; exact inv.mul_left _))
    simp only [Nat.mul_one] at eq
    exact eq.eq_of_lt_of_lt hm um
  unfold hi unreduced
  rw [← uniq,show a*b = t from rfl,← e,Nat.mul_div_cancel _ (by decide : 0 < radix)]

-- Price shifted additions, flag extraction and dependency stalls together.
theorem price (loCost hiCost common extra : ℕ) :
    loCost+hiCost+common+extra < 3*loCost+2*hiCost+common ↔
    extra < 2*loCost+hiCost := by omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.MontgomeryVariants
