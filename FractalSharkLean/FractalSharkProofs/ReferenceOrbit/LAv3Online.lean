module

public import FractalSharkProofs.ReferenceOrbit.LAv3Construction
public import FractalSharkProofs.ReferenceOrbit.LAv3ScalarScreen
import Mathlib.Tactic.Linarith

/-! Online exact cycle detection for AT. A failed guard is a partial step;
the state type may contain every raw bit of both transformed coordinates. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Online
open Construction
variable {α : Type} (step : α → Option α)

def plain : ℕ → α → ℕ × α
  | 0,x => (0,x)
  | n+1,x => match step x with
    | none => (0,x)
    | some y => let r := plain n y; (r.1+1,r.2)

theorem complete {n : ℕ} {x y : α} (run : accepted step n x = some y) :
    plain step n x = (n,y) := by
  induction n generalizing x with
  | zero => simp [accepted] at run; simp [plain,run]
  | succ n ih =>
    cases h : step x with
    | none => simp [accepted,h] at run
    | some v =>
      simp only [accepted,h,Option.bind_some] at run
      simp [plain,h,ih run]

def checkpoint (i : ℕ) := decide (256 ≤ i && i &&& (i-1) == 0)

/-- Compare after each accepted update, before replacing the checkpoint.
An age of zero denotes the just-saved state, with no search before 256. -/
def online (same : α → α → Bool) : ℕ → ℕ → ℕ → α → α → ℕ × α
  | 0,_,_,_,x => (0,x)
  | n+1,done,age,saved,x => match step x with
    | none => (0,x)
    | some y =>
      if 256 ≤ done ∧ same saved y = true then
        let r := plain step (n%(age+1)) y
        (n-n%(age+1)+r.1+1,r.2)
      else
        let r := if checkpoint (done+1) then online same n (done+1) 0 y y
          else online same n (done+1) (age+1) saved y
        (r.1+1,r.2)

/-- No need to know in advance how many guards will succeed. Only positive
comparisons must be sound. A missed repeat merely forfeits an optimization. -/
theorem online_eq (same : α → α → Bool) (sound : ∀ a b, same a b = true → a=b)
    (n done age : ℕ) (saved x : α) (valid : accepted step age saved = some x) :
    online step same n done age saved x = plain step n x := by
  induction n generalizing done age saved x with
  | zero => rfl
  | succ n ih =>
    cases h : step x with
    | none => simp [online,plain,h]
    | some y =>
      have path : accepted step (age+1) saved = some y := by
        rw [accepted_append,valid]
        simp [accepted,h]
      simp only [online,plain,h]
      by_cases hit : 256 ≤ done ∧ same saved y = true
      · have cycle : accepted step (age+1) y = some y := by
          rw [sound _ _ hit.2] at path
          exact path
        obtain ⟨eq,_,last,all⟩ := skip_cycle step y (Nat.succ_pos age) cycle n
        have rem := complete step (eq.symm.trans all)
        rw [ite_eq_left hit,complete step all,rem]
        simp [Nat.sub_add_cancel (Nat.mod_le n (age+1))]
      · rw [ite_eq_right hit]
        split
        · rw [ih (done+1) 0 y y rfl]
        · rw [ih (done+1) (age+1) saved y path]

theorem downstream {β : Type} (same : α → α → Bool) (sound : ∀ a b, same a b = true → a=b)
    (limit len : ℕ) (start : α) (render : ℕ → α → β) :
    let old := plain step (limit/len) start
    let new := online step same (limit/len) 0 0 start start
    render (new.1*len) new.2 = render (old.1*len) old.2 := by
  intro old new
  unfold new old
  rw [online_eq step same sound _ _ _ _ _ rfl]

theorem counter {done cap len m : ℕ} (h : done ≤ cap/len) :
    let skip := cap/len-done-(cap/len-done)%m
    done+skip ≤ cap/len ∧ (done+skip)*len ≤ cap := by
  intro skip
  have bound : done+skip ≤ cap/len := by unfold skip; omega
  exact ⟨bound,(Nat.mul_le_mul_right _ bound).trans (Nat.div_mul_le_self _ _)⟩

noncomputable section
def guard (f : ℂ → ℂ) (measure : ℂ → ℝ) (radius : ℝ) (x : ℂ) :=
  if radius < measure x then none else some (f x)

theorem plain_at (f : ℂ → ℂ) (measure : ℂ → ℝ) (radius : ℝ) (n : ℕ) (x : ℂ) :
    plain (guard f measure radius) n x = LAv2AT.run f measure radius n x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    by_cases h : radius < measure x <;> simp [plain,guard,h,LAv2AT.run,← ih]

def startPixel (f : ℂ → ℂ) (measure : ℂ → ℝ) (decode : ℂ → ℂ)
    (enabled : Bool) (length limit : ℕ) (offset fallback : ℂ) (threshold radius : ℝ)
    (same : ℂ → ℂ → Bool) : LAv2AT.Result :=
  if LAv2AT.eligible enabled length offset threshold then
    let r := online (guard f measure radius) same (limit/length) 0 0 0 0
    ⟨r.1*length,decode r.2⟩
  else ⟨0,fallback⟩

theorem initialize_eq (f : ℂ → ℂ) (measure : ℂ → ℝ) (decode : ℂ → ℂ)
    (enabled : Bool) (length limit : ℕ) (offset fallback : ℂ) (threshold radius : ℝ)
    (same : ℂ → ℂ → Bool) (sound : ∀ a b, same a b = true → a=b) :
    startPixel f measure decode enabled length limit offset fallback threshold radius same =
      LAv2AT.initializePixel f measure decode enabled length limit offset fallback threshold radius := by
  unfold startPixel LAv2AT.initializePixel
  split
  · rw [online_eq _ same sound _ _ _ _ _ rfl,plain_at]
  · rfl

end
end FractalSharkProofs.ReferenceOrbit.LAv3.Online
