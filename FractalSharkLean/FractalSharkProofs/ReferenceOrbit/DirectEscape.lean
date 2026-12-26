module
public import FractalSharkProofs.ReferenceOrbit.IterationBuffer
public import FractalSharkProofs.DirectPrecision.Dynamics
import Mathlib.Tactic.NormNum

/-! PixelEscape.h and DirectCount. A unit step tests before credit.
The coarse kernels observe only at the end of each completed group. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.DirectEscape
open ScalarRebase LAv3

def unitCount (inside : ℕ → Bool) : ℕ → ℕ → ℕ × Bool
  | 0,i => (i,false)
  | fuel+1,i => if inside (i+1) then unitCount inside fuel (i+1) else (i,true)

-- A finite norm measurement and its error bound suffice on each attempted
-- update. The implicit formula test uses this same order of operations.
def Margins (c : ℂ) (measure : ℕ → ℝ) : ℕ → ℕ → Prop
  | 0,_ => True
  | fuel+1,i => ∃ e, |measure (i+1) - Complex.normSq (orbit c (i+1))| ≤ e ∧
      (4 ≤ measure (i+1) - e ∨
       (measure (i+1) + e < 4 ∧ Margins c measure fuel (i+1)))

theorem unit_correct (c : ℂ) (measure : ℕ → ℝ) (n i : ℕ)
    (h : Margins c measure n i) :
    unitCount (fun j => decide (measure j < 4)) n i =
    ((direct c n i).1,(direct c n i).2.isSome) := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [Margins] at h
    obtain ⟨_,err,stop | ⟨go,rest⟩⟩ := h
    · have he := Escape.escape_of_lower err stop
      simp only [unitCount,direct,ite_eq_left he.2,decide_eq_true_eq,ite_eq_right (not_lt_of_ge he.1)]
      rfl
    · have hg := Escape.continue_of_upper err go
      simp only [unitCount,direct,ite_eq_right (not_le_of_gt hg.2),decide_eq_true_eq,ite_eq_left hg.1]
      exact ih _ rest

theorem analytic_test (z : ℂ) :
    DirectPrecision.Good (some z) ↔ Complex.normSq z < 4 := by
  rw [Complex.normSq_eq_norm_sq, show (4:ℝ) = 2^2 by norm_num,
    sq_lt_sq₀ (norm_nonneg z) (by norm_num : (0:ℝ) ≤ 2)]
  constructor
  · rintro ⟨w,h,hw⟩
    exact (Option.some.inj h).symm ▸ hw
  · exact fun h => ⟨z,rfl,h⟩

-- Explicit continuation tests count the failing step. An exhausted
-- budget contributes no extra step even if the next predicate is false.
def explicitCount (inside : ℕ → Bool) : ℕ → ℕ → ℕ
  | 0,i => i
  | n+1,i => if inside (i+1) then explicitCount inside n (i+1) else i+1

theorem explicit_credit (inside : ℕ → Bool) (n i : ℕ) :
    explicitCount inside n i =
      (unitCount inside n i).1 + (unitCount inside n i).2.toNat := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [explicitCount,unitCount]
    split
    · exact ih _
    · rfl

-- Fuel bounds the number of launches of a group. Starting with N units
-- suffices since every group advances by at least one.
def groups (k cap : ℕ) (inside : ℕ → Bool) : ℕ → ℕ → ℕ
  | 0,i => i
  | fuel+1,i =>
    if i < cap then
      if inside (i+k) then groups k cap inside fuel (i+k) else i+k
    else i

def batched (k cap : ℕ) (inside : ℕ → Bool) := groups k cap inside cap 0

theorem group_bounds (k cap : ℕ) (inside : ℕ → Bool) (hk : 0 < k) (fuel i : ℕ)
    (aligned : k ∣ i) (enough : cap ≤ i + fuel) (start : i < cap+k) :
    let n := groups k cap inside fuel i
    k ∣ n ∧ i ≤ n ∧ n < cap+k ∧ (n < cap → inside n = false) ∧
      ∀ j, i < j → j < n → k ∣ j → inside j = true := by
  induction fuel generalizing i with
  | zero =>
    simp only [groups]
    exact ⟨aligned,le_rfl,start,by omega,by intros; omega⟩
  | succ fuel ih =>
    dsimp only [groups]
    split
    next hi =>
      have gap : ∀ j, i < j → k ∣ j → i+k ≤ j := by
        intro j hj hd
        obtain ⟨a,rfl⟩ := aligned
        obtain ⟨b,rfl⟩ := hd
        rw [← Nat.mul_succ]
        exact Nat.mul_le_mul_left k (Nat.succ_le_of_lt (Nat.lt_of_mul_lt_mul_left hj))
      have div := Nat.dvd_add aligned (dvd_refl k)
      split
      next pass =>
        obtain ⟨d,lo,up,exit,earlier⟩ := ih (i+k) div (by omega) (by omega)
        refine ⟨d,by omega,up,exit,?_⟩
        intro j hj hn hd
        rcases (gap j hj hd).eq_or_lt with eq|lt
        · exact eq ▸ pass
        · exact earlier j lt hn hd
      next fail =>
        refine ⟨div,by omega,by omega,fun _ => Bool.eq_false_iff.mpr fail,?_⟩
        intro j hj hn hd
        exact (hn.not_ge (gap j hj hd)).elim
    next =>
      exact ⟨aligned,le_rfl,start,by omega,by intros; omega⟩

theorem stored (k cap bits : ℕ) (inside : ℕ → Bool) (hk : 1 < k)
    (room : cap+k ≤ 2^bits) :
    let n := batched k cap inside
    n % 2^bits = n ∧ k ∣ n ∧ n ≤ cap+(k-1) ∧ (n < cap → inside n = false) ∧
      ∀ j, 0 < j → j < n → k ∣ j → inside j = true := by
  obtain ⟨d,_,up,exit,early⟩ := group_bounds k cap inside (by omega) cap 0
    (dvd_zero _) (by omega) (by omega)
  exact ⟨Nat.mod_eq_of_lt (up.trans_le room),d,by unfold batched; omega,exit,early⟩

theorem rounded_limit (k cap : ℕ) (hk : 1 < k) :
    batched k cap (fun _ => true) = ((cap+k-1)/k)*k := by
  obtain ⟨d,_,up,exit,_⟩ := group_bounds k cap (fun _ => true) (by omega) cap 0
    (dvd_zero _) (by omega) (by omega)
  have lo : cap ≤ groups k cap (fun _ => true) cap 0 :=
    le_of_not_gt (fun h => by cases exit h)
  unfold batched
  obtain ⟨m,hm⟩ := d
  rw [hm] at up lo ⊢
  have h : (cap+k-1)/k = m := by
    apply Nat.div_eq_of_lt_le
    · rw [Nat.mul_comm]; omega
    · rw [Nat.mul_comm,Nat.mul_succ]; omega
  rw [h,Nat.mul_comm]

theorem examples :
    unitCount (fun i => decide (i < 4)) 4 0 = (3,true) ∧
    explicitCount (fun i => decide (i < 4)) 4 0 = 4 ∧
    batched 4 10 (fun _ => true) = 12 ∧ batched 16 1 (fun _ => true) = 16 ∧
    batched 4 10 (fun i => decide (i < 2)) = 4 ∧ batched 8 0 (fun _ => true) = 0 := by
  decide

end FractalSharkProofs.ReferenceOrbit.DirectEscape
