module

public import FractalSharkProofs.ReferenceOrbit.GPU.ParallelOrbit

/-! Reuse only the already-published part of the array. Each advance
may first rebase at zero. No assumption about later samples is needed. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.ReplayOrbit
open Dispatch ImaginaReplay
noncomputable section
variable {c : ℂ} (d : Device c) (n : ℕ)

def prefixAt (i : ℕ) (j : Fin i) :=
  (0 :: (render d n).entries)[j.val]?.getD 0

theorem sample {i : ℕ} (j : Fin i) (hi : i ≤ (render d n).exit.published+1) :
    prefixAt d n i j = orbit c j.val := by
  rw [prefixAt, published_at d n _ (by omega)]
  rfl

/-- Reconstruct the reference at i+1 from the cursor for i. -/
def replay (rewind : ℕ → Bool) : (k : ℕ) → Cursor (k+1)
  | 0 => ⟨0,c⟩
  | k+1 =>
    let old := replay rewind k
    let a := prefixAt d n (k+1)
    (if rewind k then old.reset a else old).advance a

theorem replay_eq (rewind : ℕ → Bool) (k : ℕ) (hi : k ≤ (render d n).exit.published) :
    (replay d n rewind k).value (prefixAt d n (k+1)) = orbit c (k+1) := by
  induction k with
  | zero =>
    rw [replay,Cursor.value, sample d n _ (by omega)]
    simp [orbit]
  | succ k ih =>
    let old := replay d n rewind k
    let a := prefixAt d n (k+1)
    let cur := if rewind k then old.reset a else old
    have hv : cur.value a = orbit c (k+1) := by
      unfold cur
      split
      · rw [Cursor.reset_preserves _ _ (fun _ => sample d n _ (by omega))]
        exact ih (by omega)
      · exact ih (by omega)
    have h := cur.advance_residual a (prefixAt d n (k+2)) c
    rw [hv, sample d n _ (by omega), Fin.val_succ, show a cur.reference =
      orbit c cur.reference.val from sample d n _ (by omega), show orbit c (cur.reference.val+1) = orbit c cur.reference.val ^ 2 + c by rw [orbit],
      sub_self] at h
    exact sub_eq_zero.mp h

/-- A parameter reflected across the real axis has conjugate samples.
Use the shorter published length if the stopping predicates differ. -/
theorem mirror (z : ℂ) (i : ℕ) : orbit (star z) i = star (orbit z i) := by
  induction i with
  | zero => simp [orbit]
  | succ i ih => rw [orbit, orbit, ih, star_add, star_pow]

theorem reflected_prefix (other : Device (star c)) (m i : ℕ)
    (h : i ≤ (render d n).exit.published) (g : i ≤ (render other m).exit.published) :
    (0 :: (render other m).entries)[i]? =
      ((0 :: (render d n).entries)[i]?).map star := by
  rw [published_at d n i h,published_at other m i g,mirror]
  rfl

end
end FractalSharkProofs.ReferenceOrbit.GPU.ReplayOrbit
