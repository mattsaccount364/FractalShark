module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalCorrection
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Publication after the ordinary guarded scan. The readout describes
the actual squared-norm comparisons, including rounding. Error bounds
and local uniqueness are separate, stronger conditional conclusions. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPublication
noncomputable section

open FeatureEndpoint NewtonHierarchicalTransport NewtonHierarchicalPath NewtonHybridIsolation

/-- The production loop emits both factors while k ≤ p/k, with one
entry for a square root. Membership is independent of sort order. -/
def Listed (p j : ℕ) : Prop :=
  ∃ k : ℕ, 0 < k ∧ k ≤ p/k ∧ p%k = 0 ∧ (j = k ∨ j = p/k)

theorem divisors {p j : ℕ} (pos : 0 < p) :
    Listed p j ↔ 0 < j ∧ j ∣ p := by
  constructor
  · rintro ⟨k,hk,hq,zero,rfl | rfl⟩
    · exact ⟨hk,Nat.dvd_of_mod_eq_zero zero⟩
    · exact ⟨hk.trans_le hq,k,(Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero zero)).symm⟩
  · rintro ⟨hj,k,eq⟩
    subst p
    have hk : 0 < k := Nat.pos_of_ne_zero (fun h => by simp [h] at pos)
    rcases le_total j k with h | h
    · refine ⟨j,hj,?_,Nat.mod_eq_zero_of_dvd (dvd_mul_right _ _),.inl rfl⟩
      rwa [Nat.mul_div_cancel_left _ hj]
    · refine ⟨k,hk,?_,Nat.mod_eq_zero_of_dvd (dvd_mul_left _ _),.inr ?_⟩
      · rwa [Nat.mul_div_cancel _ hk]
      · rw [Nat.mul_div_cancel _ hk]

/-- The input to the binary shift in SmallResidual is a rounded
squared norm. Neither member represents the exact critical orbit. -/
structure Reading where
  value : ℝ
  slope : ℝ

def Small (bits : ℕ) (m : Reading) : Prop :=
  0 < m.slope ∧ m.value * (2:ℝ)^(2*bits) ≤ m.slope

def ShortClear (bits : ℕ) (read : Jet → Reading) (x : Jet) : Prop :=
  x.z ≠ 0 ∧ ¬ Small bits (read x)

def Final (bits : ℕ) (read : Jet → Reading) (x : Jet) : Prop :=
  x.d ≠ 0 ∧ Small bits (read x)

/-- A readout at the stored coordinate may use any backend per step.
Any conversion or split which changes rounding belongs to step itself. -/
structure Guard where
  step : ℂ → ℕ → Jet → Jet
  read : Jet → Reading
  distanceSq : ℂ → ℂ → ℝ

def Guard.atIndex (g : Guard) (c : ℂ) (j : ℕ) : Jet :=
  runSteps (g.step c) 0 j Jet.zero

def Test (g : Guard) (bits p j : ℕ) (x : Jet) : Prop :=
  if j = p then Final bits g.read x else ShortClear bits g.read x

/-- Resume needs both a coherent ordinary prefix and its completed
boundary checks. A file at exactly j still owes the check at j. -/
structure Scan (g : Guard) (c : ℂ) (bits p : ℕ) where
  start : ℕ
  saved : Jet
  through : ℕ
  index : start ≤ p
  checked : through ≤ start
  positive : 0 < start → saved = g.atIndex c start
  past : ∀ j, Listed p j → j < start →
    j ≤ through ∧ ShortClear bits g.read (g.atIndex c j)
  now : ∀ j, Listed p j → start ≤ j →
    Test g bits p j (evaluate (g.step c) Jet.zero saved start j)

/-- Navigation checks the final rounded position. Old candidates,
approximate jets and menu labels play no role in this test. -/
structure Published (g : Guard) (seed c : ℂ) (radiusSq : ℝ) (bits p : ℕ) where
  period : 0 < p
  within : g.distanceSq seed c ≤ radiusSq
  scan : Scan g c bits p

variable {g : Guard} {seed c : ℂ} {radiusSq : ℝ} {bits p j : ℕ}

theorem Scan.same (s : Scan g c bits p) (start : s.start ≤ j) :
    evaluate (g.step c) Jet.zero s.saved s.start j = g.atIndex c j := by
  rcases Nat.eq_zero_or_pos s.start with h | h
  · rw [h,evaluate_fresh]; rfl
  · rw [checkpoint_resume _ _ _ h start (s.positive h),evaluate_fresh]; rfl

theorem Scan.coverage (s : Scan g c bits p) (pp : 0 < p) (hj : 0 < j) (div : j ∣ p) :
    Test g bits p j (g.atIndex c j) := by
  have seen := (divisors pp).mpr ⟨hj,div⟩
  rcases lt_or_ge j s.start with h | h
  · rw [Test,ite_eq_right (h.trans_le s.index).ne]
    exact (s.past j seen h).2
  · rw [← s.same h]
    exact s.now _ seen h

/-- Operations on represented values at one CPU iteration. The first
four products see the projected, doubled Z at the derivative width.
The three coordinate products use Z directly. The final additions and
the HDR curvature update retain their original evaluation order.
No algebraic laws on rounded operations are assumed. -/
structure CpuRow where
  twiceSlope : ℝ → ℝ
  mulD : ℝ → ℝ → ℝ
  mulZ : ℝ → ℝ → ℝ
  subZ : ℝ → ℝ → ℝ
  twiceZ : ℝ → ℝ
  addZ : ℝ → ℝ → ℝ
  subD : ℝ → ℝ → ℝ
  addD : ℝ → ℝ → ℝ
  curvature : Jet → ℂ

def CpuRow.serial (r : CpuRow) (c : ℂ) (x : Jet) : Jet :=
  let a := r.twiceSlope x.z.re
  let b := r.twiceSlope x.z.im
  ⟨⟨r.addZ (r.subZ (r.mulZ x.z.re x.z.re) (r.mulZ x.z.im x.z.im)) c.re,
     r.addZ (r.twiceZ (r.mulZ x.z.re x.z.im)) c.im⟩,
   ⟨r.addD (r.subD (r.mulD x.d.re a) (r.mulD x.d.im b)) 1,
     r.addD (r.mulD x.d.re b) (r.mulD x.d.im a)⟩, r.curvature x⟩

/-- Worker result slots in RunNewtonMT, all from one old jet. -/
def CpuRow.slot (r : CpuRow) (x : Jet) : ℕ → ℝ
  | 0 => r.mulD x.d.re (r.twiceSlope x.z.re)
  | 1 => r.mulD x.d.im (r.twiceSlope x.z.im)
  | 2 => r.mulD x.d.re (r.twiceSlope x.z.im)
  | 3 => r.mulD x.d.im (r.twiceSlope x.z.re)
  | 4 => r.mulZ x.z.re x.z.re
  | 5 => r.mulZ x.z.im x.z.im
  | _ => r.mulZ x.z.re x.z.im

/-- An empty order denotes the inline body. A worker batch must
deliver every slot before the consumer reads it. As in the fit proof,
the model presupposes exclusive writes and correct synchronization. -/
structure CpuOrder where
  writes : List ℕ
  old : ℕ → ℝ
  complete : writes ≠ [] → ∀ i, i < 7 → i ∈ writes

def CpuRow.scheduled (r : CpuRow) (o : CpuOrder) (c : ℂ) (x : Jet) : Jet :=
  if o.writes = [] then r.serial c x else
    let v := NewtonHierarchicalPolynomial.scatter (fun _ => o.old) (fun _ => r.slot x)
      (o.writes.map (fun i => (0,i))) 0
    ⟨⟨r.addZ (r.subZ (v 4) (v 5)) c.re, r.addZ (r.twiceZ (v 6)) c.im⟩,
     ⟨r.addD (r.subD (v 0) (v 1)) 1, r.addD (v 2) (v 3)⟩, r.curvature x⟩

theorem CpuRow.scheduled_eq (r : CpuRow) (o : CpuOrder) (c : ℂ) :
    r.scheduled o c = r.serial c := by
  funext x
  unfold scheduled
  split
  · rfl
  · rename_i h
    have slotEq (i : ℕ) (hi : i < 7) :
        NewtonHierarchicalPolynomial.scatter (fun _ => o.old) (fun _ => r.slot x)
          (o.writes.map (fun j => (0,j))) 0 i = r.slot x i :=
      NewtonHierarchicalPolynomial.scatter_hit _ _
        (List.mem_map.mpr ⟨i,o.complete h i hi,rfl⟩)
    dsimp only
    rw [slotEq 4 (by decide), slotEq 5 (by decide), slotEq 6 (by decide),
        slotEq 0 (by decide), slotEq 1 (by decide), slotEq 2 (by decide), slotEq 3 (by decide)]
    rfl

/-- Any sequence of serial and team spans also agrees on a partial
evaluation, including a positive start restored from a checkpoint. -/
theorem cpu_resume (rows : ℕ → CpuRow) (orders : ℕ → CpuOrder) (c : ℂ)
    (saved : Jet) (start finish : ℕ) :
    evaluate (fun i => (rows i).scheduled (orders i) c) Jet.zero saved start finish =
      evaluate (fun i => (rows i).serial c) Jet.zero saved start finish := by
  simp only [CpuRow.scheduled_eq]

/-- All checks of a completed CPU guard hold on the uninterrupted
serial reference at the same represented coordinate and widths. -/
theorem Scan.cpu_serial (s : Scan g c bits p) (pp : 0 < p)
    (rows : ℕ → CpuRow) (orders : ℕ → CpuOrder)
    (host : ∀ i, g.step c i = (rows i).scheduled (orders i) c)
    (hj : 0 < j) (div : j ∣ p) :
    Test g bits p j (runSteps (fun i => (rows i).serial c) 0 j Jet.zero) := by
  have steps : g.step c = fun i => (rows i).serial c :=
    funext fun i => (host i).trans ((rows i).scheduled_eq _ _)
  simpa only [Guard.atIndex, steps] using s.coverage pp hj div

/-- The numerical contract is unconditional within the represented
scan model, including positive resume and reloaded completed answers. -/
theorem Published.numerical (w : Published g seed c radiusSq bits p) :
    g.distanceSq seed c ≤ radiusSq ∧
    Final bits g.read (g.atIndex c p) ∧
    ∀ j, 0 < j → j < p → j ∣ p → ShortClear bits g.read (g.atIndex c j) := by
  refine ⟨w.within,?_,fun j hj lt h => ?_⟩
  · simpa [Test] using w.scan.coverage w.period w.period (dvd_refl p)
  · simpa [Test,lt.ne] using w.scan.coverage w.period hj h

/-- Evidence for one guarded pass if per-operation rounding bounds are
also supplied. The release predicate does not require this evidence. -/
structure Local (g : Guard) (c : ℂ) (p : ℕ) where
  errors : ℕ → Radii
  norms : ℕ → Radii
  noise : ℕ → Radii
  zero : errors 0 = Radii.zero
  upper : ∀ j, j < p → (norms j).Above (g.atIndex c j)
  arithmetic : ∀ j, j < p → (noise j).Holds (g.atIndex c (j+1)) ((g.atIndex c j).step c)
  budget : ∀ j, j < p → (propagate (norms j) (errors j) (noise j)).Dom (errors (j+1))

theorem Local.path (w : Local g c p) (hj : j ≤ p) :
    Path c 0 j j 0 (g.atIndex c j) (w.errors j) := by
  induction j with
  | zero => rw [w.zero]; exact fresh c
  | succ j ih => exact .step (ih (by omega)) (w.upper _ hj) (w.arithmetic _ hj) (w.budget _ hj)

/-- The actual rounded squared comparisons imply an exact correction
bound only with explicit margins. The power-of-two shift is exact in
this model. Both squared-norm roundoffs are separate inputs. -/
def valueCeiling (bits : ℕ) (x : Jet) (valueError slopeError : ℝ) : ℝ :=
  Real.sqrt ((‖x.d‖^2+slopeError)/(2:ℝ)^(2*bits)+valueError)

theorem small_value {x : Jet} {m : Reading} {u v : ℝ} (h : Small bits m)
    (hv : ‖x.z‖^2 ≤ m.value + u) (hd : m.slope ≤ ‖x.d‖^2 + v) :
    ‖x.z‖ ≤ valueCeiling bits x u v := by
  have b := (le_div_iff₀ (by positivity : 0 < (2:ℝ)^(2*bits))).mpr (h.2.trans hd)
  have e := hv.trans (add_le_add_left b u)
  exact (Real.sqrt_sq (norm_nonneg x.z)).symm.le.trans (Real.sqrt_le_sqrt e)

variable {u v : ℝ}

theorem Published.residual (w : Published g seed c radiusSq bits p)
    (bounds : Local g c p)
    (hv : ‖(g.atIndex c p).z‖^2 ≤ (g.read (g.atIndex c p)).value + u)
    (hd : (g.read (g.atIndex c p)).slope ≤ ‖(g.atIndex c p).d‖^2 + v)
    (safe : (bounds.errors p).d < ‖(g.atIndex c p).d‖) :
    exactDerivative c p ≠ 0 ∧
    ‖orbit c p / exactDerivative c p‖ ≤
      (valueCeiling bits (g.atIndex c p) u v + (bounds.errors p).z) /
      (‖(g.atIndex c p).d‖-(bounds.errors p).d) := by
  have endpt := (bounds.path le_rfl).sound
  have small := small_value w.numerical.2.1.2 hv hd
  have low : ‖(g.atIndex c p).d‖-(bounds.errors p).d ≤ ‖exactDerivative c p‖ :=
    sub_le_comm.mp ((norm_sub_norm_le _ _).trans endpt.2.1)
  have pos := sub_pos.mpr safe
  refine ⟨norm_pos_iff.mp (pos.trans_le low),?_⟩
  rw [norm_div]
  exact div_le_div₀ ((norm_nonneg _).trans (actual small endpt.1)) (actual small endpt.1) pos low

/-- Independent validation of the returned center, as in the integer
recovery-pair tests. Each proper-divisor neighborhood must be clear.
There is no inference of least period from a residual test alone. -/
theorem Published.isolated (w : Published g seed c radiusSq bits p)
    (bounds : Local g c p) {D V : ℝ} (hd : 0 ≤ D)
    (uniform : ∀ z, ‖z-c‖ ≤ D → ‖exactDerivative z p - (g.atIndex c p).d‖ ≤ V)
    (safe : V < ‖(g.atIndex c p).d‖)
    (move : ‖(g.atIndex c p).z‖ + (bounds.errors p).z ≤ (‖(g.atIndex c p).d‖-V)*D)
    (variation : ℕ → ℝ)
    (distance : ∀ z, ‖z-c‖ ≤ D → ∀ i, 0 < i → i < p → i ∣ p →
      ‖orbit c i-orbit z i‖ ≤ variation i)
    (away : ∀ i, 0 < i → i < p → i ∣ p →
      (bounds.errors i).z + variation i < ‖(g.atIndex c i).z‖) :
    ∃ root, ‖c-root‖ ≤ D ∧ GPU.Period.LeastPeriod root p ∧
      (∀ b, ‖b-c‖ ≤ D → orbit b p = 0 → b = root) := by
  refine isolate_disk w.period hd uniform safe
    ((actual le_rfl (bounds.path le_rfl).sound.1).trans move) ?_
  intro z hz i hi lt div zero
  have h := (norm_sub_le_norm_sub_add_norm_sub (g.atIndex c i).z (orbit c i) (orbit z i)).trans
    (add_le_add (bounds.path lt.le).sound.1 (distance z hz i hi lt div))
  rw [zero,sub_zero] at h
  exact (away i hi lt div).not_ge h

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPublication
