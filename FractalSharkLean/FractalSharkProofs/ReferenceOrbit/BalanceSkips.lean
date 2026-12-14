module
public import FractalSharkProofs.ReferenceOrbit.BalanceTransfer
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Work that can be removed without changing the modeled execution. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Balance
open ScalarRebase LAv2Handoff

/-- A stopped direct replay can still refute a short result. The strict
inequality matches the capture's raw 10 percent tail diagnostic. -/
theorem tooEarly {n lower t : ℕ} (seen : lower ≤ t) (short : 100*n < 90*lower) :
    ¬ Window.close n t 10 := by
  unfold Window.close
  rw [max_eq_right (by omega : n ≤ t),min_eq_left (by omega : n ≤ t),
    max_eq_right (by omega : 1 ≤ t)]
  omega

-- A successful nonempty group removes at most k-1 boundaries. The
-- optimistic target is unattainable if even all such credits fall short.
theorem chunkCeiling {n k groups : ℕ} (hit : groups*k ≤ n) :
    groups*(k-1) ≤ n-groups := by
  rw [Nat.mul_sub,Nat.mul_one]
  exact Nat.sub_le_sub_right hit _

section Weighted
variable {α β : Type} (step : α → Option (ℕ × α))

/-- A state must include the stage, slot, full finite displacement and
any auxiliary reader state. The iteration count enters only through fuel. -/
inductive Path : ℕ → α → α → Prop
  | nil (x : α) : Path 0 x x
  | cons {d k : ℕ} {x y z : α} : 0 < d → step x = some (d,y) →
      Path k y z → Path (d+k) x z

variable {step} {run : ℕ → α → β}

-- A step cannot be replayed unless the row fits. The behavior on a short
-- final row (including normal fallback) is unconstrained and retained.
def Fits (step : α → Option (ℕ × α)) (run : ℕ → α → β) :=
  ∀ x y d n, 0 < d → step x = some (d,y) → run (d+n) x = run n y

theorem replay (exec : Fits step run) {k : ℕ} {x y : α} (p : Path step k x y) (n : ℕ) :
    run (k+n) x = run n y := by
  induction p with
  | nil => simp
  | cons hd go _ ih => rw [Nat.add_assoc,exec _ _ _ _ hd go,ih]

theorem cycle (exec : Fits step run) {k : ℕ} {x : α}
    (live : 0 < k) (p : Path step k x x) (fuel : ℕ) :
    run fuel x = run (fuel%k) x ∧ fuel/k*k ≤ fuel ∧ fuel%k < k := by
  have times (j n : ℕ) : run (j*k+n) x = run n x := by
    induction j with
    | zero => simp
    | succ j ih =>
      rw [Nat.succ_mul,Nat.add_comm (j*k),Nat.add_assoc,replay exec p,ih]
  have eq := times (fuel/k) (fuel%k)
  rw [Nat.div_add_mod' fuel k] at eq
  exact ⟨eq,Nat.div_mul_le_self _ _,Nat.mod_lt _ live⟩

/-- A concrete fuel-driven traversal. The stop callback handles all
descents, including a too-long last row, and the scalar continuation. -/
def machine (step : α → Option (ℕ × α)) (stop : ℕ → α → β)
    (fuel : ℕ) (x : α) : β :=
  match step x with
  | none => stop fuel x
  | some (d,y) =>
    if _h : 0 < d ∧ d ≤ fuel then machine step stop (fuel-d) y else stop fuel x
termination_by fuel
decreasing_by omega

theorem machineFit (step : α → Option (ℕ × α)) (stop : ℕ → α → β) :
    Fits step (machine step stop) := by
  intro x y d n live next
  rw [machine,next]
  simp [live]

-- The mask may be selected before traversal. Disabling the optimization
-- for a whole table therefore needs no extra per-row mathematical claim.
theorem selective (stop : ℕ → α → β) (enable : Bool) {k : ℕ} {x : α}
    (live : 0 < k) (p : Path step k x x) (fuel : ℕ) :
    machine step stop fuel x =
      machine step stop (if enable then fuel%k else fuel) x := by
  cases enable
  · rfl
  · exact (cycle (machineFit step stop) live p fuel).1

-- A two-row period costs eleven physical updates. Seventeen remain,
-- so the partial second lap must execute the three-update row again.
def demo (b : Bool) : Option (ℕ × Bool) := if b then some (8,false) else some (3,true)

theorem exampleCycle {run : ℕ → Bool → β} (exec : Fits demo run) :
    run 17 false = run 3 true := by
  have p : Path demo 11 false false :=
    .cons (d := 3) (k := 8) (y := true) (by decide) rfl
      (.cons (d := 8) (k := 0) (by decide) rfl (.nil false))
  exact (cycle exec (by decide) p 17).1.trans (exec false true 3 3 (by decide) rfl)

end Weighted
noncomputable section

/-- An enclosed exact return map can settle an entire tile at once.
Only the physical return states must fit, even for a partial last lap. -/
theorem disk {c center : ℂ} {r : ℝ} {L : ℕ} (pos : 0 < L)
    (initial : ‖center‖ ≤ r) (inside : ‖center‖+r ≤ 16)
    (closed : ∀ i, ‖orbit c i - center‖ ≤ r → ‖orbit c (i+L)-center‖ ≤ r)
    (cap : ℕ) : outcome c cap = (cap,false) := by
  have returns (k : ℕ) : ‖orbit c (k*L) - center‖ ≤ r := by
    induction k with
    | zero => simpa [orbit] using initial
    | succ k ih => rw [Nat.succ_mul]; exact closed _ ih
  have far := returns cap
  have ok : ‖orbit c (cap*L)‖ ≤ 16 := by
    linarith only [far,inside,norm_sub_norm_le (orbit c (cap*L)) center]
  have safe := Window.safePrefix ok
  have count := Escape.direct_after_safe_prefix c cap 0 0 (by
    intro j _ hj
    rw [Nat.zero_add]
    exact safe j (hj.trans (Nat.le_mul_of_pos_right _ pos)))
  rw [Nat.add_zero,Nat.zero_add] at count
  simp [outcome,count,direct]

/-- An origin reset forced by the sentinel still takes priority. -/
theorem noReset {z d out : ℂ} {rounding : ℝ}
    (near : chebyshev (out-(z+d)) ≤ rounding)
    (sep : 2 * chebyshev d + rounding ≤ chebyshev z) :
    ¬ chebyshev out < chebyshev d := by
  have h := FastTail.triangle (out + -d) (-(out-(z+d)))
  have k := FastTail.triangle out (-d)
  have neg (v : ℂ) : chebyshev (-v) = chebyshev v := by simp [chebyshev]
  rw [show out + -d + -(out-(z+d)) = z by ring,neg] at h
  rw [neg] at k
  linarith

-- A refinement of the exponent-only test. A mantissa check is required
-- in the extra interval. No claim that its implementation costs zero.
theorem wider {a : Arithmetic} {z d : ℂ} {u : ℝ}
    (hp : 0 < u) (hu : u ≤ 4) (lo : u ≤ chebyshev z) (hi : chebyshev z ≤ 2*u)
    (hd : chebyshev d ≤ 9*u/32) (ok : FastTail.Accuracy a z d u) :
    a.normSq (a.reconstruct z d) ≤ 256 ∧ a.normSq d ≤ a.normSq (a.reconstruct z d) := by
  let x := a.reconstruct z d
  have err : chebyshev (x-(z+d)) ≤ u/8 := ok.add
  have low : 19*u/32 ≤ chebyshev x := by
    by_contra! bad
    have h := FastTail.triangle (x + -d) (-(x-(z+d)))
    have k := FastTail.triangle x (-d)
    have neg (v : ℂ) : chebyshev (-v) = chebyshev v := by simp [chebyshev]
    rw [show x + -d + -(x-(z+d)) = z by ring,neg] at h
    rw [neg] at k
    linarith
  have high : chebyshev x ≤ 77*u/32 := by
    have h := FastTail.triangle (z+d) (x-(z+d))
    rw [add_sub_cancel] at h
    linarith only [h,err,FastTail.triangle z d,hi,hd]
  have nn (v : ℂ) : 0 ≤ chebyshev v := (abs_nonneg _).trans (le_max_left _ _)
  have h₁ := (pow_le_pow_left₀ (by positivity) low 2).trans (FastTail.square x).1
  have h₂ := (FastTail.square x).2.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (nn _) high 2) (by norm_num))
  have h₃ := (FastTail.square d).2.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (nn _) hd 2) (by norm_num))
  obtain ⟨xl,xu⟩ := abs_le.mp ok.mag
  have du := (abs_le.mp ok.delta).2
  constructor
  · nlinarith only [h₂,xu,pow_le_pow_left₀ hp.le hu 2]
  · nlinarith only [h₁,xl,h₃,du,sq_nonneg u]

variable {p : Prefix} {a : Arithmetic} {dc : ℂ}

def advance (a : Arithmetic) (dc : ℂ) (s : ScalarRebase.State p) : ℕ → ScalarRebase.State p
  | 0 => s
  | n+1 => commit a dc (advance a dc s n)

/-- A run of hits can share the loop boundary. All updated displacements
and sequential successor reads must still be performed. -/
theorem chunk (w : ScalarScreen.Inputs p a dc) (s : ScalarRebase.State p) (n rest : ℕ)
    (hit : ∀ j < n, (ScalarScreen.policy w).take (advance a dc s j) = true) :
    ScalarRebase.run a dc (n+rest) s = ScalarRebase.run a dc rest (advance a dc s n) ∧
    (advance a dc s n).cursor.val = s.cursor.val+n := by
  induction n generalizing rest with
  | zero => simp [advance]
  | succ n ih =>
    obtain ⟨eq,cur⟩ := ih (rest+1) (fun j hj => hit j (by omega))
    obtain ⟨go,_,next,_⟩ := ScalarScreen.same_successor w _ (hit n (by omega)) () ()
    rw [show n+1+rest = n+(rest+1) by omega,eq,ScalarRebase.run,ite_eq_right (not_lt.mpr go),advance,next,cur]
    simp [Nat.add_assoc]

end
end FractalSharkProofs.ReferenceOrbit.LAv3.Balance
