module
public import FractalSharkProofs.ReferenceOrbit.FullIteration

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.FullIteration
open ScalarRebase LAv3 GPU
noncomputable section

/-- Only executions derived from the generated traversal or scalar entry
can produce a certificate. In particular there is no direct-count field. -/
inductive Certified {p : Prefix} {anchor : ℂ} (ref : Residual p anchor)
    (live : 0 < p.last) (target : ℂ) (limit : ℕ) : ℕ × Bool → Prop
  | scalar (a : Arithmetic) (dc : ℂ)
      (tail : checked (scalarBudget ref a dc) (start live (fresh target limit))) :
      Certified ref live target limit (observe (ScalarRebase.run a dc limit (⟨0,⟨0,live⟩,0⟩ : ScalarRebase.State p)))
  | linear (a : Arithmetic) (dc : ℂ) (r : Pipeline.Recipe p) (op : Pipeline.Ops)
      (seed : Seed target limit)
      (la : Escape.TraceMargins target ref.bound seed.error (handoff ref dc r live op seed).2.val)
      (tail : checked (scalarBudget ref a dc) (descends ref dc r live op seed la)) :
      Certified ref live target limit (let s := (handoff ref dc r live op seed).1.state
        observe (ScalarRebase.run a dc (limit-s.iteration) s))
  | screened (a : Arithmetic) (dc : ℂ) (r : Pipeline.Recipe p) (op : Pipeline.Ops)
      (seed : Seed target limit) (w : ScalarScreen.Inputs p a dc)
      (la : Escape.TraceMargins target ref.bound seed.error (handoff ref dc r live op seed).2.val)
      (tail : checked (scalarBudget ref a dc) (descends ref dc r live op seed la)) :
      Certified ref live target limit (let s := (handoff ref dc r live op seed).1.state
        observe (FastTail.loop (ScalarScreen.policy w) (limit-s.iteration) s))

variable {p : Prefix} {anchor target : ℂ} {ref : Residual p anchor} {live : 0 < p.last}
  {limit : ℕ} {u v : ℕ × Bool}

theorem Certified.correct (h : Certified ref live target limit u) : u = outcome target limit := by
  cases h with
  | scalar a dc g => exact perturbation_pixel_correct ref live a dc target limit g
  | linear a dc r op seed la g => exact lav2_pixel_correct ref live r op seed la g
  | screened a dc r op seed w la g => exact (lav3_pixel_correct ref live r op seed la w g).1

/-- Even separately generated references can be compared. -/
theorem certified_renderers_agree {q : Prefix} {c : ℂ} {other : Residual q c} {ok : 0 < q.last}
    (left : Certified ref live target limit u) (right : Certified other ok target limit v) : u=v :=
  left.correct.trans right.correct.symm

theorem direct_fits (c : ℂ) (fuel i : ℕ) :
    (direct c fuel i).1 ≤ i+fuel ∧ ((direct c fuel i).2.isSome = true ↔ (direct c fuel i).1 < i+fuel) := by
  induction fuel generalizing i with
  | zero => simp [direct]
  | succ n ih =>
    rw [direct]
    split
    · simp
    · rw [show i+(n+1) = i+1+n by omega]; exact ih _

/-- Counts alone distinguish a bailout on the last attempt from exhausting
the limit. Modulo represents conversion to the output word. -/
theorem word_correct (h : Certified ref live target limit u) {bits : ℕ} (fit : limit < 2^bits) :
    u.1 % 2^bits = (direct target limit 0).1 ∧ (u.2 = true ↔ u.1 < limit) := by
  rw [h.correct,outcome]
  have hh := direct_fits target limit 0
  rw [Nat.zero_add] at hh
  exact ⟨Nat.mod_eq_of_lt (hh.1.trans_lt fit),hh.2⟩

theorem viewport_buffer_correct (view : Viewport) (stride bits : ℕ)
    (wide : view.columns ≤ stride) (fit : limit < 2^bits)
    (samples : Fin view.columns → Fin view.rows → ℕ × Bool)
    (runs : ∀ (x : Fin view.columns) (y : Fin view.rows), Certified ref live (CpuPixelOffset.screenSample view x y) limit (samples x y))
    (buffer : ℕ → ℕ)
    (writes : ∀ (x : Fin view.columns) (y : Fin view.rows), buffer (Raster.index stride y.val x.val) = (samples x y).1 % 2^bits) :
    (∀ (x : Fin view.columns) (y : Fin view.rows), buffer (Raster.index stride y.val x.val) =
      (direct (CpuPixelOffset.screenSample view (x : Fin view.columns) (y : Fin view.rows)) limit 0).1) ∧
    Function.Injective (fun xy : Fin view.columns × Fin view.rows =>
      Raster.index stride xy.2 xy.1) := by
  constructor
  · intro x y
    exact (writes x y).trans (word_correct (runs x y) fit).1
  · intro a b h
    have e := Raster.index_injective (a.1.isLt.trans_le wide) (b.1.isLt.trans_le wide) h
    exact Prod.ext (Fin.ext e.1) (Fin.ext e.2)

end
end FractalSharkProofs.ReferenceOrbit.FullIteration
