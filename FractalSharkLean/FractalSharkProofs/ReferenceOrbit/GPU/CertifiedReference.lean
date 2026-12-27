module
public import FractalSharkProofs.ReferenceOrbit.GPU.ParallelOrbit
public import FractalSharkProofs.ReferenceOrbit.GPU.Protocol
public import FractalSharkProofs.ReferenceOrbit.GPU.Raster
import Mathlib.Tactic.NormNum

/-! A common consumer contract for lossless, truncated and re-encoded streams.
The sample at the exit cursor is distinct from the last completed update. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU
open FeatureEndpoint Dispatch ParallelOrbit WholeOrbit ScalarRebase
noncomputable section

variable {c : ℂ} {p : Prefix}

structure Residual (p : Prefix) (anchor : ℂ) where
  bound : Fin p.last → ℝ
  valid : ∀ i, norm1 (p.residual anchor i) ≤ bound i

def Residual.exact (d : Device c) (n : ℕ) : Residual (delivered d n) c :=
  ⟨fun _ => 0, fun i => by rw [residual_zero, norm1_zero]⟩

/-- Changing storage can add error at both ends of a pair. This can be
iterated for conversion, waypoint replay and corrected samples. -/
def Residual.convert (h : Residual p c) (read : Fin (p.last+1) → ℂ)
    (zero : read 0 = 0) (cost : Fin (p.last+1) → ℝ)
    (le : ∀ i, norm1 (read i - p.sample i) ≤ cost i) :
    Residual ⟨p.last,read,zero⟩ c :=
  ⟨fun i => cost i.succ + h.bound i +
    (2*norm1 (read i.castSucc)+cost i.castSucc)*cost i.castSucc + 0,
    fun i => delivered_residual (le i.castSucc) (le i.succ) (h.valid i)
      (by rw [sub_self,norm1_zero])⟩

def Residual.replay (d : Device c) (n : ℕ) {t : SimpleReplay.Table ℂ 0} (copy : Copied d n t) :
    Residual (replayed d n t copy) c := by
  refine ⟨fun _ => 0, fun i => ?_⟩
  change norm1 (t.read _ (i.val+1) - (t.read _ i.val ^ 2 + c)) ≤ 0
  have hi : i.val < t.last := i.isLt
  rw [decompressed d n copy _ hi,decompressed d n copy _ hi.le,orbit,sub_self,norm1_zero]

/-- One packed fused update. All four streams use the chosen partition.
The separate second derivative is evaluated on the incoming jet. -/
theorem gpu_iteration_correct {l : ℕ} (pos : 0 < l) {x : Jet}
    (a : Encoding c x l) (s : Schedule) (cut : ℕ) :
    let f := a.request.frame pos a.fits
    step s f = x.step c ∧ workers cut a.request = (step s f).z ∧
      MT3.exactStep c x.z = (step s f).z ∧ SingleThreaded.exactStep c x.z = (step s f).z := by
  dsimp only
  obtain ⟨hw,hm,hs⟩ := backends cut a.request pos a.fits
  have hz := (Plan.packed_before _ pos a.fits).trans a.state
  have hc : (a.request.frame pos a.fits).c = c := a.parameter
  rw [step_eq]
  refine ⟨by rw [Iteration.four_way,hz,hc],hw.trans (hm.trans hs),?_,?_⟩
  · rw [hc,hz] at hm hs; exact hm.trans hs
  · rw [hc,hz] at hs; exact hs

theorem gpu_reference_correct (d : Device c) (s : ℕ → Schedule) (n : ℕ) :
    let out := loop d s n 1 ⟨c,1,0⟩
    0 :: out.entries = SingleThreaded.exactPrefix c out.exit.published ∧
    out.state = exactJet c (1+out.exit.completed) ∧
    out.exit = Trace.runFrom (decision d) n 1 := by
  dsimp only
  rw [schedule_independent]
  refine ⟨serial_agreement d n,?_⟩
  change (render d n).state = _ ∧ (render d n).exit = _
  change (render d n).state = exactJet c (1+(render d n).exit.completed) ∧ _
  rw [render_spec]
  exact ⟨rfl,rfl⟩

theorem scheduled_resume (d : Device c) (s t : ℕ → Schedule) (start a b : ℕ)
    (h : ∀ k, k < a → decision d (start+k) = .advance) :
    let first := loop d s a start (exactJet c start)
    let second := loop d t b (start+a) first.state
    loop d s (a+b) start (exactJet c start) =
      ⟨second.exit.after a,first.entries ++ second.entries,second.state⟩ := by
  simp only [schedule_independent]
  exact resume d start a b h

namespace Rounded
variable (d : Device c) (s : ℕ → Schedule) (grids : ℕ → OutputGrid)

/-- Only the orbit is constrained by the output grid. Rounding derivatives
can change the stopping decision. It need not preserve the exact exit. -/
def run (roundD : ℕ → Jet → ℂ × ℂ) : ℕ → ℕ → Jet → Dispatch.Result
  | 0,_,x => ⟨⟨0,0,.limit⟩,[],x⟩
  | fuel+1,i,x =>
    if d.near i x then ⟨Trace.terminal .nearReturn,[x.z],x⟩
    else if d.escaped i x then ⟨Trace.terminal .escape,[x.z],x⟩
    else match d.issue i x with
      | none => ⟨Trace.terminal .unsupported,[],x⟩
      | some j =>
        let y := execute (s i) j
        let deriv := roundD i y
        (run roundD fuel (i+1) ⟨(grids i).store y.z,deriv.1,deriv.2⟩).push x.z

variable (roundD : ℕ → Jet → ℂ × ℂ)

theorem aligned (n i : ℕ) (x : Jet) (hi : 0 < i) (hx : x.z = renderedOrbit c grids i) :
    let out := run d s grids roundD n i x
    out.entries = List.ofFn (fun j : Fin out.exit.published => renderedOrbit c grids (i+j.val)) ∧
    out.state.z = renderedOrbit c grids (i+out.exit.completed) ∧
    out.exit.completed ≤ out.exit.published ∧ out.exit.published ≤ n := by
  induction n generalizing i x with
  | zero => simp [run,hx]
  | succ n ih =>
    rw [run]
    split
    · simp [Trace.terminal,List.ofFn_succ,hx]
    split
    · simp [Trace.terminal,List.ofFn_succ,hx]
    cases hj : d.issue i x with
    | none => simp [Trace.terminal,hx]
    | some j =>
      let y := execute (s i) j
      let u := roundD i y
      have he : (grids i).store y.z = renderedOrbit c grids (i+1) := by
        obtain ⟨hb,hc⟩ := d.copies _ _ _ hj
        dsimp only [y]
        rw [execute_eq,Job.correct,hb,hc,Jet.step,hx]
        cases i with
        | zero => omega
        | succ i => rw [renderedOrbit, fusedOrbit_eq]
      obtain ⟨entries,state,lo,hi'⟩ := ih (i+1) ⟨(grids i).store y.z,u.1,u.2⟩ (by omega) he
      dsimp only [Dispatch.Result.push]
      rw [entries,state,hx]
      simp only [Trace.Exit.after,List.ofFn_succ,Nat.add_assoc,Nat.add_comm 1]
      exact ⟨rfl,rfl,Nat.succ_le_succ lo,Nat.succ_le_succ hi'⟩

def output (n : ℕ) := run d s grids roundD n 1 ⟨c,1,0⟩

def stream (n : ℕ) : Prefix :=
  let out := output d s grids roundD n
  ⟨out.exit.published,fun i => (0 :: out.entries)[i.val]?.getD 0,rfl⟩

theorem read (n : ℕ) (i : Fin ((stream d s grids roundD n).last+1)) :
    (stream d s grids roundD n).sample i = renderedOrbit c grids i.val := by
  have h : 0 :: (output d s grids roundD n).entries =
      List.ofFn (fun j : Fin ((stream d s grids roundD n).last+1) => renderedOrbit c grids j.val) := by
    rw [output,(aligned d s grids roundD n 1 ⟨c,1,0⟩ (by decide) rfl).1]
    simp only [List.ofFn_succ, Nat.one_add,Fin.val_succ]
    rfl
  change (0 :: (output d s grids roundD n).entries)[i.val]?.getD 0 = _
  rw [h,List.getElem?_eq_getElem (by rw [List.length_ofFn]; exact i.isLt),List.getElem_ofFn]
  rfl

theorem gpu_reference_bounded (anchor : ℂ) (n : ℕ)
    (i : Fin ((stream d s grids roundD n).last+1)) :
    norm1 ((stream d s grids roundD n).sample i - orbit anchor i.val) ≤
      referenceBudget anchor c grids i.val := by
  rw [read]
  exact rendered_prefix _ _ _ _

/-- Local residuals avoid paying for absolute reference drift twice. -/
def certified (anchor : ℂ) (n : ℕ) : Residual (stream d s grids roundD n) anchor := by
  refine ⟨fun i => (if i.val = 0 then 0 else (grids i.val).re + (grids i.val).im) +
    norm1 (c-anchor),fun i => ?_⟩
  rw [Prefix.residual,read,read,Fin.val_succ,Fin.val_castSucc]
  generalize i.val = k
  cases k with
  | zero => simp [renderedOrbit]
  | succ k =>
    rw [renderedOrbit, ite_eq_right (Nat.succ_ne_zero _)]
    apply (norm1_sub_triangle _ (fusedOrbit c (renderedOrbit c grids (k+1))) _).trans
    apply add_le_add (OutputGrid.store_error _ _)
    rw [fusedOrbit_eq,add_sub_add_left_eq_sub]

end Rounded
end
end FractalSharkProofs.ReferenceOrbit.GPU
