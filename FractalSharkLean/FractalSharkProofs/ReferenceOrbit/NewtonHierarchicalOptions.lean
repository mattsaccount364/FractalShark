module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalEngines
public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalSolver
public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPrecision
public import FractalSharkProofs.ReferenceOrbit.GPU.Orbit

/-! Bind the selected product to the actual finite jet used by the
hierarchical solver. The controller can change width, drop a fit, restart,
or resume. A pinned engine is still pinned on the final ordinary scan. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalOptions

noncomputable section
open HierarchicalEngines FeatureEndpoint NewtonHybridSolve NewtonHybridCorrection NewtonHierarchicalTransport
open NewtonHierarchicalPath NewtonHierarchicalPublication NewtonHierarchicalWork
open NewtonHierarchicalSolver NewtonHierarchicalCorrection

/-- The value and slope grids can depend on both operands, signs and
normalization. The modeled HDR curvature has a separate error allowance. -/
structure DeviceRow where
  parameter : ℂ
  valueGrid : GPU.OutputGrid
  slopeGrid : GPU.OutputGrid
  curvature : ℂ

def DeviceRow.run (r : DeviceRow) (x : Jet) : Jet :=
  ⟨r.valueGrid.store (GPU.fusedOrbit r.parameter x.z),
   r.slopeGrid.store (GPU.fusedDerivative x.z x.d),r.curvature⟩

def DeviceRow.charge (r : DeviceRow) (c : ℂ) (curve : ℝ) : Radii :=
  ⟨(r.valueGrid.re+r.valueGrid.im) + ‖r.parameter-c‖,
   r.slopeGrid.re+r.slopeGrid.im,curve⟩

variable {x y : Jet} {c seed result : ℂ} {e f u noise : Radii}
  {bits p start i k l n len : ℕ} {choice : Choice} {g : Guard} {radiusSq : ℝ}

/-- Both GPU products reduce to these fused expressions. In particular
the value pays for a changed parameter grid and the slope keeps its +1. -/
theorem DeviceRow.holds (r : DeviceRow) {curve : ℝ}
    (hq : ‖r.curvature-secondUpdate x.z x.d x.q‖ ≤ curve) :
    (r.charge c curve).Holds (r.run x) (x.step c) := by
  have value := (Complex.norm_le_abs_re_add_abs_im _).trans
    (r.valueGrid.store_error (GPU.fusedOrbit r.parameter x.z))
  have slope := (Complex.norm_le_abs_re_add_abs_im _).trans
    (r.slopeGrid.store_error (GPU.fusedDerivative x.z x.d))
  refine ⟨?_,?_,hq⟩
  · have step := norm_sub_le_norm_sub_add_norm_sub
      (r.valueGrid.store (GPU.fusedOrbit r.parameter x.z))
      (GPU.fusedOrbit r.parameter x.z) (x.z^2+c)
    refine step.trans (add_le_add value ?_)
    simp [GPU.fusedOrbit_eq]
  · simpa only [run,Jet.step,firstUpdate,GPU.fusedDerivative_eq,charge] using slope

/-- For CPU MT, only the serial row's local bound is required. For
Direct and NTT, only the grid charges and HDR bound are required. -/
inductive Local (c : ℂ) (x : Jet) : Engine → Jet → Radii → Prop where
  | st (r : CpuRow) (budget : Radii) (ok : budget.Holds (r.serial c x) (x.step c)) :
      Local c x .st (r.serial c x) budget
  | mt (r : CpuRow) (o : CpuOrder) (budget : Radii) (ok : budget.Holds (r.serial c x) (x.step c)) :
      Local c x .team (r.scheduled o c x) budget
  | direct (r : DeviceRow) (curve : ℝ) (budget : Radii)
      (ok : ‖r.curvature-secondUpdate x.z x.d x.q‖ ≤ curve) (paid : (r.charge c curve).Dom budget) :
      Local c x .gpuDirect (r.run x) budget
  | ntt (r : DeviceRow) (curve : ℝ) (budget : Radii)
      (ok : ‖r.curvature-secondUpdate x.z x.d x.q‖ ≤ curve) (paid : (r.charge c curve).Dom budget) :
      Local c x .ntt (r.run x) budget

theorem Local.holds {engine : Engine} (h : Local c x engine y noise) :
    noise.Holds y (x.step c) := by
  cases h with
  | st _ _ ok => exact ok
  | mt _ _ _ ok => rw [CpuRow.scheduled_eq]; exact ok
  | direct r _ _ ok paid | ntt r _ _ ok paid => exact (r.holds ok).widen paid

/-- A receipt belongs to a specific solver request and target. A
checkpoint opened through another filename cannot supply one. -/
structure Receipt (choice : Choice) (bits : ℕ) where
  stage : NewtonStage
  target : stage.target = bits
  engine : Engine
  selected : stage.run choice = some engine

theorem Receipt.pinned {engine : Engine} (r : Receipt (.pin engine) bits) :
    r.engine = engine :=
  Attempt.manual (a := .newton r.stage) r.selected

theorem Receipt.capacity {engine : Engine} (r : Receipt (.pin engine) bits)
    (direct : engine = .gpuDirect) : bits + 128 ≤ 4096*32 := by
  subst engine
  rw [← r.target]
  exact (direct_capacity r.selected).2.2

/-- A restored path needs a certified saved jet and matching checkpoint
slot. Conversion and jumps do not advance the hardware step count. -/
inductive Trail (choice : Choice) (bits : ℕ) (c : ℂ) (start : ℕ) :
    ℕ → List Engine → ℕ → Jet → Radii → Prop where
  | init {x : Jet} {e : Radii} (saved : Choice) (matching : slot saved = slot choice)
      (valid : e.Holds x (exactJet c start)) : Trail choice bits c start start [] 0 x e
  | convert {i k : ℕ} {es : List Engine} {x y : Jet} {e u f : Radii}
      (prior : Trail choice bits c start i es k x e) (encoded : u.Holds y x)
      (charged : (u.merge e).Dom f) : Trail choice bits c start i es k y f
  | step {i k : ℕ} {es : List Engine} {x y : Jet} {e u noise f : Radii}
      (prior : Trail choice bits c start i es k x e) (receipt : Receipt choice bits)
      (upper : u.Above x) (op : Local c x receipt.engine y noise)
      (charged : (propagate u e noise).Dom f) :
      Trail choice bits c start (i+1) (receipt.engine :: es) k y f
  | trained {i k n : ℕ} {es : List Engine} {x y : Jet} {e f : Radii}
      (prior : Trail choice bits c start i es k x e) (model : Trained c x e n y f) :
      Trail choice bits c start (i+(n+1)) es (k+(n+1)) y f
  | entrance {i k n : ℕ} {es : List Engine} {x y : Jet} {e f : Radii}
      (prior : Trail choice bits c start i es k x e) (model : EntranceFit c x e n y f) :
      Trail choice bits c start (i+(n+1)) es (k+(n+1)) y f
  | table {i k n : ℕ} {es : List Engine} {x y : Jet} {e f : Radii}
      (prior : Trail choice bits c start i es k x e) (model : Interpolated c x e n y f) :
      Trail choice bits c start (i+(n+1)) es (k+(n+1)) y f

variable {es : List Engine}

theorem Trail.path (t : Trail choice bits c start i es k x e) :
    Path c start i es.length k x e := by
  induction t with
  | init _ _ valid => exact .init valid
  | convert _ encoded charged ih => exact .convert ih encoded charged
  | step _ _ upper op charged ih => exact .step ih upper op.holds charged
  | trained _ model ih => exact .trainJump ih model
  | entrance _ model ih => exact .entranceJump ih model
  | table _ model ih => exact .tableJump ih model

theorem Trail.manual {engine : Engine} (t : Trail (.pin engine) bits c start i es k x e) :
    ∀ actual ∈ es, actual = engine := by
  induction t with
  | init => simp
  | step _ r _ _ _ ih =>
    intro actual h
    rcases List.mem_cons.mp h with rfl | old
    · exact r.pinned
    · exact ih _ old
  | convert _ _ _ ih | trained _ _ ih | entrance _ _ ih | table _ _ ih => exact ih

theorem Trail.restore {saved : Choice} (t : Trail saved bits c start i es k x e)
    (matching : slot saved = slot choice) (encoded : u.Holds y x) (paid : (u.merge e).Dom f) :
    saved = choice ∧ Trail choice bits c i i [] 0 y f :=
  ⟨slot_unique.mp matching,.init saved matching (t.path.restart encoded paid).sound⟩

/-- The unaccelerated acceptance test is on the *rounded proposed
coordinate*. It uses full guarded width also at positive resume indices.
Each receipt may describe a whole span to a divisor boundary. -/
structure Guarded (choice : Choice) (g : Guard) (c : ℂ) (bits p : ℕ) where
  scan : Scan g c bits p
  saved : Choice
  matching : slot saved = slot choice
  request : ℕ → Receipt choice bits
  period : ∀ i < p, (request i).stage.period = p
  full : ∀ i < p, (request i).stage.bits = guarded bits
  cpu : ℕ → CpuRow
  order : ℕ → CpuOrder
  gpu : Engine → ℕ → Jet → DeviceRow
  evaluated : ∀ i < p, g.step c i =
    match (request i).engine with
    | .st | .mt2 => (cpu i).serial c
    | .team => (cpu i).scheduled (order i) c
    | .gpuDirect => fun x => (gpu .gpuDirect i x).run x
    | .ntt => fun x => (gpu .ntt i x).run x

/-- Normalize the CPU worker order without assuming anything about
associativity of the rounded operators. A GPU row keeps its actual grid. -/
def Guarded.body (h : Guarded choice g c bits p) (engine : Engine) (i : ℕ) : Jet → Jet :=
  match engine with
  | .st | .mt2 | .team => (h.cpu i).serial c
  | .gpuDirect => fun x => (h.gpu .gpuDirect i x).run x
  | .ntt => fun x => (h.gpu .ntt i x).run x

theorem Guarded.row (h : Guarded choice g c bits p) (hi : i < p) :
    g.step c i = h.body (h.request i).engine i := by
  rw [h.evaluated i hi]
  cases (h.request i).engine <;> simp [body,CpuRow.scheduled_eq]

theorem Guarded.width (h : Guarded choice g c bits p) (hi : i < p) :
    bits+128 ≤ (h.request i).stage.bits ∧ (h.request i).stage.bits < bits+192 := by
  rw [h.full i hi]
  exact ⟨(guard_width bits).1,(guard_width bits).2.1⟩

/-- Index-limited extensionality matters for a positive restore. Neither
the archive nor a completed solve specifies the behavior beyond p. -/
theorem Guarded.sequence (h : Guarded choice g c bits p)
    (select : ℕ → Engine) (agree : ∀ i < p, (h.request i).engine = select i)
    (hi : i ≤ p) : g.atIndex c i = runSteps (fun j => h.body (select j) j) 0 i Jet.zero := by
  unfold Guard.atIndex
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [runSteps,runSteps,Nat.zero_add,ih (Nat.le_of_succ_le hi),h.row hi,agree i hi]

theorem Guarded.pinned {engine : Engine} (h : Guarded (.pin engine) g c bits p)
    (pp : 0 < p) (hi : 0 < i) (dvd : i ∣ p) :
    Test g bits p i (runSteps (h.body engine) 0 i Jet.zero) := by
  have checked := h.scan.coverage pp hi dvd
  rw [h.sequence (fun _ => engine) (fun j _ => (h.request j).pinned) (Nat.le_of_dvd pp dvd)] at checked
  exact checked

/-- Retry receipts describe the work discarded on failure, and have no
authority over the new jet. A plain correction must still satisfy the
navigation radius. The final scan includes any verified restored prefix. -/
inductive Solve (choice : Choice) (g : Guard) (seed : ℂ) (radiusSq : ℝ) (bits p : ℕ) :
    ℕ → Phase → ℂ → ℕ → List Report → List Engine → ℂ → Prop where
  | accept {n : ℕ} {a : ℂ} (period : 0 < p) (within : g.distanceSq seed a ≤ radiusSq)
      (check : Guarded choice g a bits p) :
      Solve choice g seed radiusSq bits p n .validation a 1 []
        ((List.range p).map fun j => (check.request j).engine) a
  | retry {n len : ℕ} {u v : Phase} {a result : ℂ} {rs : List Report} {es : List Engine}
      (edge : Edge n u n v) (discarded : List (Receipt choice bits))
      (rest : Solve choice g seed radiusSq bits p n v a len rs es result) :
      Solve choice g seed radiusSq bits p n u a (len+1) rs (discarded.map Receipt.engine ++ es) result
  | ordinary {n len : ℕ} {u v : Phase} {a next result : ℂ} {rs : List Report} {es : List Engine}
      (plain : u = .ordinary ∨ u = .validation)
      (edge : Edge (n+1) u n v) (within : g.distanceSq seed next ≤ radiusSq)
      (attempt : List (Receipt choice bits))
      (rest : Solve choice g seed radiusSq bits p n v next len rs es result) :
      Solve choice g seed radiusSq bits p (n+1) u a (len+1) rs (attempt.map Receipt.engine ++ es) result
  | hierarchical {n len start k : ℕ} {u v : Phase} {a next result q : ℂ} {rs : List Report}
      {used es : List Engine} {x : Jet} {e : Radii} {m : Method} {tol : ℝ}
      (edge : Edge (n+1) u n v) (within : g.distanceSq seed next ≤ radiusSq)
      (trail : Trail choice bits a start p used k x e) (separated : 0 < margin m x e)
      (paid : ‖(a-next)-q‖ + cost m x e q / margin m x e ≤ tol)
      (rest : Solve choice g seed radiusSq bits p n v next len rs es result) :
      Solve choice g seed radiusSq bits p (n+1) u a (len+1) (⟨m,a,next,tol⟩ :: rs) (used ++ es) result

variable {phase : Phase} {rs : List Report}

theorem Solve.erase (s : Solve choice g seed radiusSq bits p n phase c len rs es result) :
    Run g seed radiusSq bits p n phase c len rs result := by
  induction s with
  | accept pp within check => exact .accept pp within check.scan
  | retry edge _ _ ih => exact .retry edge ih
  | ordinary plain edge within _ _ ih => exact .ordinary plain edge within ih
  | hierarchical edge within t separated paid _ ih =>
    exact .hierarchical edge within t.path (checked separated paid) ih

theorem Solve.guard (s : Solve choice g seed radiusSq bits p n phase c len rs es result) :
    0 < p ∧ Nonempty (Guarded choice g result bits p) := by
  induction s with
  | accept pp _ check => exact ⟨pp,⟨check⟩⟩
  | retry _ _ _ ih | ordinary _ _ _ _ _ ih | hierarchical _ _ _ _ _ _ ih => exact ih

theorem Solve.manual {engine : Engine}
    (s : Solve (.pin engine) g seed radiusSq bits p n phase c len rs es result) :
    ∀ actual ∈ es, actual = engine := by
  induction s with
  | accept _ _ check =>
    intro actual h
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp h
    exact (check.request j).pinned
  | retry _ _ _ ih | ordinary _ _ _ _ _ ih =>
    intro actual h
    rcases List.mem_append.mp h with here | later
    · obtain ⟨r,_,rfl⟩ := List.mem_map.mp here
      exact r.pinned
    · exact ih _ later
  | hierarchical _ _ t _ _ _ ih =>
    intro actual h
    rcases List.mem_append.mp h with here | later
    · exact t.manual _ here
    · exact ih _ later

/-- One contract for all five choices, including both successful and
discarded ordinary work. The final test is a numerical test of the
represented coordinate, without an assumption of exact root finding. -/
def Contract (choice : Choice) (g : Guard) (seed result : ℂ) (radiusSq : ℝ) (bits p len : ℕ)
    (rs : List Report) (es : List Engine) : Prop :=
  g.distanceSq seed result ≤ radiusSq ∧ Final bits g.read (g.atIndex result p) ∧
  (∀ j, 0 < j → j < p → j ∣ p → ShortClear bits g.read (g.atIndex result j)) ∧
  (∀ r ∈ rs, Reliable p r ∧ g.distanceSq seed r.after ≤ radiusSq) ∧
  rs.length ≤ 32 ∧ len ≤ 198 ∧
  (∀ engine, choice = .pin engine → ∀ actual ∈ es, actual = engine) ∧
  ∃ h : Guarded choice g result bits p, h.saved = choice ∧
    (∀ j < p, bits+128 ≤ (h.request j).stage.bits ∧ (h.request j).stage.bits < bits+192) ∧
    ∀ j, 0 < j → j ∣ p →
      Test g bits p j (runSteps (fun i => h.body (h.request i).engine i) 0 j Jet.zero)

theorem end_to_end (s : Solve choice g seed radiusSq bits p 32 .mapped seed len rs es result) :
    Contract choice g seed result radiusSq bits p len rs es := by
  obtain ⟨inside,finalTest,short,reports,steps,limit⟩ := NewtonHierarchicalSolver.end_to_end s.erase
  obtain ⟨pp,⟨h⟩⟩ := s.guard
  refine ⟨inside,finalTest,short,reports,steps,limit,?_,h,slot_unique.mp h.matching,fun _ => h.width,?_⟩
  · rintro engine rfl
    exact s.manual
  · intro j hj dvd
    have checked := h.scan.coverage pp hj dvd
    rw [h.sequence _ (fun _ _ => rfl) (Nat.le_of_dvd pp dvd)] at checked
    exact checked

theorem auto (s : Solve .auto g seed radiusSq bits p 32 .mapped seed len rs es result) :
    Contract .auto g seed result radiusSq bits p len rs es := end_to_end s

theorem st (s : Solve (.pin .st) g seed radiusSq bits p 32 .mapped seed len rs es result) :
    Contract (.pin .st) g seed result radiusSq bits p len rs es := end_to_end s

theorem mt (s : Solve (.pin .team) g seed radiusSq bits p 32 .mapped seed len rs es result) :
    Contract (.pin .team) g seed result radiusSq bits p len rs es := end_to_end s

theorem direct (s : Solve (.pin .gpuDirect) g seed radiusSq bits p 32 .mapped seed len rs es result) :
    Contract (.pin .gpuDirect) g seed result radiusSq bits p len rs es := end_to_end s

theorem ntt (s : Solve (.pin .ntt) g seed radiusSq bits p 32 .mapped seed len rs es result) :
    Contract (.pin .ntt) g seed result radiusSq bits p len rs es := end_to_end s

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalOptions
