module
public import FractalSharkProofs.ReferenceOrbit.IterationBuffer
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Check both the true and approximated tail without expanding an exact
degree-131072 polynomial. All inclusions are checked over rationals. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.FullIteration.EscapeBand
open ScalarRebase LAv3
def q : ℚ := -1/2^30
def c : ℚ := -2+q
abbrev Band := ℚ × ℚ

/-- Input bounds at index two and each successive index through eighteen.
The lower endpoint starts at the LA value, the upper at the direct value. -/
def bands : List Band :=
  [(2305843012434919424/1152921504606846976,2305843012434919425/1152921504606846976),
   (2305843021024854025/1152921504606846976,2305843021024854030/1152921504606846976),
   (2305843055384592541/1152921504606846976,2305843055384592562/1152921504606846976),
   (2305843192823548333/1152921504606846976,2305843192823548418/1152921504606846976),
   (2305843742579398893/1152921504606846976,2305843742579399234/1152921504606846976),
   (2305845941603238381/1152921504606846976,2305845941603239746/1152921504606846976),
   (2305854737705588208/1152921504606846976,2305854737705593669/1152921504606846976),
   (2305889922226841283/1152921504606846976,2305889922226863128/1152921504606846976),
   (2306030662101457881/1152921504606846976,2306030662101545264/1152921504606846976),
   (2306593650233942593/1152921504606846976,2306593650234292154/1152921504606846976),
   (2308846060946275370/1152921504606846976,2308846060947674071/1152921504606846976),
   (2317863037215733951/1152921504606846976,2317863037221336043/1152921504606846976),
   (2354048437502843133/1152921504606846976,2354048437525368314/1152921504606846976),
   (2500680264685456946/1152921504606846976,2500680264777441297/1152921504606846976),
   (3118118431319791294/1152921504606846976,3118118431718818376/1152921504606846976),
   (6127222478461237721/1152921504606846976,6127222480619604435/1152921504606846976),
   (30257393212254017763/1152921504606846976,30257393235195376731/1152921504606846976)]

def validates : List Band → Bool
  | [] => false
  | [a] => decide (16 < a.1)
  | a::b::rest => decide (0 ≤ a.1 ∧ a.2 ≤ 16 ∧ b.1 ≤ a.1^2+c ∧ a.2^2+c ≤ b.2) &&
      validates (b::rest)

set_option maxRecDepth 6000 in
theorem certificate : validates bands = true := by decide +kernel

noncomputable section
def fromValue (target : ℂ) : ℕ → ℕ → ℂ → ℕ × Bool
  | 0,i,_ => (i,false)
  | n+1,i,x => if 256 < Complex.normSq (x^2+target) then (i,true)
    else fromValue target n (i+1) (x^2+target)

theorem direct_eq (target : ℂ) (n i : ℕ) :
    ((direct target n i).1,(direct target n i).2.isSome) =
    fromValue target n i (orbit target i) := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [direct,fromValue,← orbit]
    split
    · rfl
    · exact ih _

theorem scalar_eq {p : Prefix} {anchor dc : ℂ} (zero : ∀ i, p.residual anchor i = 0)
    (n : ℕ) (s : ScalarRebase.State p) :
    observe (ScalarRebase.run exact dc n s) = fromValue (anchor+dc) n s.iteration s.value := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    have eq : evaluated exact dc s = s.value^2+(anchor+dc) := by
      apply sub_eq_zero.mp
      exact (step_residual _ _ _ _ _).trans (zero s.cursor)
    rw [ScalarRebase.run,fromValue,eq]
    change observe (if 256 < Complex.normSq _ then _ else _) = _
    split
    · rfl
    · rw [ih,commit_iteration,exact_commit,eq]

theorem axis (x : ℝ) : Complex.normSq (x : ℂ) = x^2 := by
  simp [Complex.normSq_apply,pow_two]

/-- The state passed to this checker is an attempted value. The attempt
is committed exactly when the tested magnitude is at most sixteen. -/
theorem encloses {a : Band} {rest : List Band} (ok : validates (a::rest))
    (i extra : ℕ) {x : ℝ} (lo : (a.1 : ℝ) ≤ x) (hi : x ≤ (a.2 : ℝ)) :
    (if 256 < Complex.normSq (x : ℂ) then (i,true)
      else fromValue c (rest.length+extra) (i+1) x) = (i+rest.length,true) := by
  induction rest generalizing a i x with
  | nil =>
    have large : (16:ℝ) < a.1 := by
      simp only [validates,decide_eq_true_iff] at ok
      exact_mod_cast ok
    rw [axis,ite_eq_left (by nlinarith)]
    rfl
  | cons b rest ih =>
    simp only [validates,Bool.and_eq_true,decide_eq_true_iff] at ok
    obtain ⟨⟨pos,top,low,high⟩,more⟩ := ok
    have ha : 0 ≤ (a.1 : ℝ) := by exact_mod_cast pos
    have hb : (a.2 : ℝ) ≤ 16 := by exact_mod_cast top
    have hl : (b.1 : ℝ) ≤ (a.1 : ℝ)^2 + c := by exact_mod_cast low
    have hu : (a.2 : ℝ)^2 + c ≤ (b.2 : ℝ) := by exact_mod_cast high
    have step := ih more (i+1) (x := x^2+c)
      (hl.trans (add_le_add_left (pow_le_pow_left₀ ha lo 2) _))
      ((add_le_add_left (pow_le_pow_left₀ (ha.trans lo) hi 2) _).trans hu)
    rw [axis,ite_eq_right (by nlinarith : ¬256 < x^2),List.length_cons,
      Nat.succ_add,fromValue,show i+(rest.length+1) = i+1+rest.length by omega]
    simpa only [Complex.ofReal_add,Complex.ofReal_pow,Complex.ofReal_ratCast] using step

theorem band_escape (extra : ℕ) {x : ℝ}
    (lo : 2-3*(q:ℝ) ≤ x) (hi : x ≤ 2-3*(q:ℝ)+(q:ℝ)^2) :
    fromValue c (16+extra) 2 x = (17,true) := by
  have h := encloses certificate 1 extra (x := x)
    (by norm_num [q,bands] at lo ⊢; linarith)
    (by norm_num [q,bands] at hi ⊢; linarith)
  have small : ¬256 < x^2 := by
    norm_num [q] at lo hi
    nlinarith
  rw [axis,ite_eq_right small] at h
  exact h

theorem direct_count (extra : ℕ) : outcome c (18+extra) = (17,true) := by
  rw [outcome,direct_eq,show 18+extra = 16+extra+1+1 by omega,fromValue,orbit]
  have one : (0:ℂ)^2+(c:ℂ) = (c:ℂ) := by ring
  have a : ¬256 < Complex.normSq (c:ℂ) := by norm_num [c,q,Complex.normSq_apply]
  have b : ¬256 < Complex.normSq ((c:ℂ)^2+c) := by norm_num [c,q,Complex.normSq_apply]
  rw [one,ite_eq_right a,fromValue,ite_eq_right b]
  have eq : (c:ℂ)^2+c = ((2-3*(q:ℝ)+(q:ℝ)^2 : ℝ) : ℂ) := by
    norm_num [c,q]
  rw [eq]
  exact band_escape extra (by nlinarith [sq_nonneg (q:ℝ)]) le_rfl

end
end FractalSharkProofs.ReferenceOrbit.FullIteration.EscapeBand
