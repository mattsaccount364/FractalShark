module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridTable
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Research model of the history available during a Feature Finder
solve. A table reads only pairs already retained. Its endpoint can be
archived and used by later tables or a later parameter. A failed stage
creates no checkpoint. The proof has no oracle for a skipped endpoint. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridTrace
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridInterpolation NewtonHybridTube
open NewtonHybridTable

/-- A checkpoint carries its parameter and index. A record from a
different parameter is eligible only as an anchor after revalidation. -/
structure Mark where
  c : ℂ
  n : ℕ
  data : Jet
  error : ℝ

def Good (r : ℝ) (book : List Mark) : Prop :=
  ∀ m ∈ book, size r (m.data - exactJet m.c m.n) ≤ m.error

variable {r r' e v : ℝ} {book more : List Mark} {a : ℂ} {s k : ℕ} {x z : Jet}

theorem Good.save (valid : Good r book) (h : size r (x-exactJet a s) ≤ e) :
    Good r (⟨a,s,x,e⟩::book) := by
  intro m hm
  rcases List.mem_cons.mp hm with h' | h'
  · subst m
    exact h
  · exact valid m h'

theorem Good.forget (valid : Good r book) (sublist : more ⊆ book) : Good r more :=
  fun m hm => valid m (sublist hm)

/-- A smaller trial correction can reuse all the previous budgets.
To increase the scale, convert component bounds or recertify. -/
theorem Good.reduce (valid : Good r book) (hr : 0 ≤ r') (small : r' ≤ r) :
    Good r' book := by
  intro m hm
  refine le_trans ?_ (valid m hm)
  unfold size
  gcongr

/-- One archived passage. The records need not have arisen from
ordinary recurrence. Only their measured jets and certificates enter. -/
structure Visit where
  a : ℂ
  start : ℕ
  input : Jet
  entryError : ℝ
  output : Jet
  exitError : ℝ

def Visit.available (w : Visit) (k : ℕ) (book : List Mark) : Prop :=
  (⟨w.a,w.start,w.input,w.entryError⟩ : Mark) ∈ book ∧
    (⟨w.a,w.start+(k+1),w.output,w.exitError⟩ : Mark) ∈ book

def Visit.entrance (w : Visit) (r : ℝ) (y : Jet) : ℝ := inlet r w.input y w.entryError

/-- A witness for a jump of length k+1. The live input and the old
passages may use different precisions. No equality to an unavailable
exact function value appears among the fields. -/
structure Jump (r : ℝ) (book : List Mark) (a : ℂ) (x : Jet) (e : ℝ)
    (k : ℕ) (z : Jet) (v : ℝ) where
  center : ℂ
  D : ℝ
  R : ℝ
  h : ℕ → Jet
  M : ℕ → ℝ
  tube : Tube r R center D h M k
  near : ‖a-center‖ ≤ D
  t : Jet
  target : size r t + inlet r x t e ≤ R
  xs : List Jet
  present : xs ≠ []
  nodes : ∀ y ∈ xs, size r y < R
  src : Jet → Visit
  available : ∀ y ∈ xs, (src y).available k book
  covered : ∀ y ∈ xs, ‖(src y).a-center‖ ≤ D
  enterOk : ∀ y ∈ xs, size r y + (src y).entrance r y ≤ R
  uncertainty : Jet → ℝ
  priced : ∀ y ∈ xs, (src y).exitError +
    transport r h M ‖(src y).a-a‖ ((src y).entrance r y) k ≤ uncertainty y
  rounding : ℝ
  table : Table r t xs (fun y => (src y).output) uncertainty z rounding
  fits : cost r R h M k xs t rounding (inlet r x t e) ≤ v

theorem Jump.certify (w : Jump r book a x e k z v) (valid : Good r book)
    (live : size r (x-exactJet a s) ≤ e) :
    size r (z-exactJet a (s+(k+1))) ≤ v := by
  refine (w.table.endpoint w.tube w.near w.nodes w.present ?_ w.target
    (enter w.tube.scale live w.t)).trans w.fits
  intro y hy
  obtain ⟨first,last⟩ := w.available y hy
  exact (w.tube.observation (w.covered y hy) w.near (w.enterOk y hy)
    (enter w.tube.scale (valid _ first) y) (valid _ last)).trans (w.priced y hy)

/-- The one-step route covers CPU, GPU Direct, and GPU NTT provided
the local residual, including any parameter rounding, is enclosed. -/
def ordinary (r : ℝ) (a : ℂ) (x z : Jet) (e : ℝ) : ℝ :=
  size r (z-x.step a) + (2*size r x+e)*e

theorem one_step (hr : 0 ≤ r) (live : size r (x-exactJet a s) ≤ e) (z : Jet) :
    size r (z-exactJet a (s+1)) ≤ ordinary r a x z e := by
  refine (via hr _ (x.step a) _).trans (add_le_add_right ?_ _)
  rw [exactJet_succ,step_eq,step_eq,add_sub_add_right_eq_sub]
  exact NewtonHybridNorm.square_error hr live

/-- A history is logical. Only selected endpoints need remain stored.
The counters record committed recurrence work and skipped iterations.
Temporary work in a discarded attempt is accounted for separately. -/
inductive Walk (r : ℝ) (a : ℂ) (start : ℕ) :
    List Mark → ℕ → Jet → ℝ → ℕ → ℕ → Prop where
  | beginAt {book : List Mark} {x : Jet} {e : ℝ} (saved : Good r book)
      (first : (start = 0 ∧ x = 0 ∧ e = 0) ∨
        (0 < start ∧ (⟨a,start,x,e⟩ : Mark) ∈ book)) :
      Walk r a start book start x e 0 0
  | save {book : List Mark} {s d l : ℕ} {x : Jet} {e : ℝ} :
      Walk r a start book s x e d l →
      Walk r a start (⟨a,s,x,e⟩::book) s x e d l
  | drop {book more : List Mark} {s d l : ℕ} {x : Jet} {e : ℝ} :
      Walk r a start book s x e d l → more ⊆ book → Walk r a start more s x e d l
  | transfer {book : List Mark} {s d l : ℕ} {x z : Jet} {e v : ℝ} :
      Walk r a start book s x e d l → size r (z-x)+e ≤ v →
      Walk r a start book s z v d l
  | step {book : List Mark} {s d l : ℕ} {x z : Jet} {e v : ℝ} :
      Walk r a start book s x e d l → ordinary r a x z e ≤ v →
      Walk r a start book (s+1) z v (d+1) l
  | jump {book : List Mark} {s k d l : ℕ} {x z : Jet} {e v : ℝ} :
      Walk r a start book s x e d l → Jump r book a x e k z v →
      Walk r a start book (s+(k+1)) z v d (l+(k+1))

variable {start d l : ℕ}

theorem Walk.sound (w : Walk r a start book s x e d l) (hr : 0 ≤ r) :
    Good r book ∧ size r (x-exactJet a s) ≤ e := by
  induction w with
  | beginAt saved first =>
    refine ⟨saved,?_⟩
    rcases first with ⟨rfl,rfl,rfl⟩ | ⟨_,present⟩
    · change size r (0-0) ≤ 0
      simp
    · exact saved _ present
  | save _ ih => exact ⟨ih.1.save ih.2,ih.2⟩
  | drop _ subset ih => exact ⟨ih.1.forget subset,ih.2⟩
  | transfer _ ok ih =>
    exact ⟨ih.1,(via hr _ _ _).trans ((add_le_add_right ih.2 _).trans ok)⟩
  | step _ ok ih => exact ⟨ih.1,(one_step hr ih.2 _).trans ok⟩
  | jump _ j ih => exact ⟨ih.1,j.certify ih.1 ih.2⟩

theorem Walk.count (w : Walk r a start book s x e d l) : s = start+d+l := by
  induction w <;> omega

/-- Retry from a positive checkpoint. The rejected attempt may have
produced arbitrarily many speculative values. None enter the premise. -/
theorem Walk.retry (w : Walk r a start book s x e d l) (hr : 0 ≤ r) (pos : 0 < s) :
    Walk r a s (⟨a,s,x,e⟩::book) s x e 0 0 :=
  .beginAt ((w.save.sound hr).1) (.inr ⟨pos,List.mem_cons_self⟩)

/-- A new parameter restarts the recurrence at zero while preserving
checked old observations. Conditional on their disk checks, these are
eligible inputs to the new table even if they came from a jump. -/
theorem Walk.next_parameter (w : Walk r a start book s x e d l)
    (hr : 0 ≤ r') (small : r' ≤ r) (b : ℂ) :
    Walk r' b 0 (⟨a,s,x,e⟩::book) 0 0 0 0 0 :=
  .beginAt (((w.save.sound (hr.trans small)).1).reduce hr small) (.inl ⟨rfl,rfl,rfl⟩)

/-- The exact state in the certificate carries the derivatives of
the actual orbit polynomial used by the Feature Finder objective. -/
theorem Walk.derivatives (w : Walk r a start book s x e d l) (hr : 0 < r) :
    ∃ p q : ℂ, HasDerivAt (fun c => orbit c s) p a ∧
      HasDerivAt (fun c => exactDerivative c s) q a ∧
      ‖x.z-orbit a s‖ ≤ e ∧ ‖x.d-p‖ ≤ e/r ∧ ‖x.q-q‖ ≤ 2*e/r^2 :=
  ⟨_,_,(exact_derivatives a s).1,(exact_derivatives a s).2,
    components hr (w.sound hr.le).2⟩

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridTrace
