module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRouting

/-! Hierarchical scheduling for reference construction and Newton refinement.
The configured policy lives across retries. Only Auto may change products.
The stage request supplies the actual width, residency, remaining work and
cooperative eligibility. These inputs can vary, even within one solve. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalEngines

open GPU.Research.ColumnRouting (direct sustained)

inductive Engine where
  | st | mt2 | team | gpuDirect | ntt
  deriving DecidableEq, Repr

/-- MT2 runs the ST component schedule with an imaginary-product worker.
The team is MT3 for references or the existing product team for Newton.
Only reference construction exposes the MT2 selector. -/
inductive Choice where
  | auto
  | pin (engine : Engine)
  deriving DecidableEq, Repr

def slot : Choice → ℕ
  | .auto => 0
  | .pin .st => 1
  | .pin .team => 2
  | .pin .gpuDirect => 3
  | .pin .ntt => 4
  | .pin .mt2 => 5

/-- The five Newton checkpoint slots remain distinct, and the additional
reference-only tag cannot authorize any Newton checkpoint. -/
theorem slot_unique {a b : Choice} : slot a = slot b ↔ a = b := by
  cases a with
  | auto =>
    cases b with
    | auto => simp
    | pin y => cases y <;> decide
  | pin x =>
    cases b with
    | auto => cases x <;> decide
    | pin y => cases x <;> cases y <;> decide

def words (bits : ℕ) := (bits + 31) / 32
def guarded (bits : ℕ) := (bits + 128 + 63) / 64 * 64

theorem guard_width (bits : ℕ) :
    bits + 128 ≤ guarded bits ∧ guarded bits < bits + 192 ∧ 64 ∣ guarded bits := by
  unfold guarded
  omega

/-- CUDA availability and Direct capacity are tested before a forced attempt.
A forced Direct launch with no cooperative plan fails, even if NTT fits. -/
structure Device where
  cuda : Bool
  cooperative : Bool
  threads : ℕ

def force (device : Device) (bits : ℕ) : Engine → Option Engine
  | .st => some .st
  | .mt2 => some .mt2
  | .team => some .team
  | .gpuDirect =>
    if device.cuda && device.cooperative && decide (bits ≤ 4096*32) then some .gpuDirect else none
  | .ntt => if device.cuda && decide (bits ≤ 524288*32) then some .ntt else none

def choose (device : Device) (bits : ℕ) (automatic : Engine) : Choice → Option Engine
  | .auto => some automatic
  | .pin e => force device bits e

theorem pinned {d : Device} {bits : ℕ} {picked expected actual : Engine}
    (h : choose d bits picked (.pin expected) = some actual) : actual = expected := by
  cases expected <;> simp [choose, force] at h <;> grind

theorem direct_capacity {d : Device} {bits : ℕ} {e : Engine}
    (h : force d (guarded bits) .gpuDirect = some e) :
    d.cuda = true ∧ d.cooperative = true ∧ bits + 128 ≤ 4096*32 := by
  simp [force] at h
  have := (guard_width bits).1
  grind

/-- Full precision determines the CPU-only team once. When CUDA is
available a new capture needs 384 words and a resident capture can shrink
to 129. Crossing the sustained threshold is independent of timing. -/
structure ReferenceStage where
  device : Device
  full : ℕ
  bits : ℕ
  resident : Bool

def ReferenceStage.automatic (s : ReferenceStage) : Engine :=
  if !s.device.cuda || decide (524288*32 < s.full) then
    if 640 ≤ s.full ∧ 2 ≤ s.device.threads then .mt2 else .st
  else if (if s.resident then decide (words s.bits < 129) else decide (s.bits < 384*32)) then
    if 640 ≤ s.bits ∧ 2 ≤ s.device.threads then .mt2 else .st
  else if words s.bits ≤ sustained .render ∧ words s.bits ≤ 4096 ∧ s.device.cooperative then
    .gpuDirect
  else .ntt

def ReferenceStage.run (s : ReferenceStage) (choice : Choice) : Option Engine :=
  choose s.device s.full s.automatic choice

theorem cpu_team (s : ReferenceStage) (off : s.device.cuda = false)
    (width : 640 ≤ s.full) (workers : 2 ≤ s.device.threads) :
    s.run .auto = some .mt2 := by
  simp [ReferenceStage.run, choose, ReferenceStage.automatic, off, width, workers]

/-- The ordinary Newton work gate uses the whole period on a guarded
scan. A product team is priced only to the next required boundary. -/
structure NewtonStage where
  device : Device
  target : ℕ
  bits : ℕ
  period : ℕ
  span : ℕ
  fresh : Bool

def NewtonStage.gpu (s : NewtonStage) : Bool :=
  let w := words s.bits
  s.device.cuda && decide ((if 3 ≤ s.device.threads then 384 else 192) ≤ w ∧
    w ≤ 524288 ∧ (32000000-1)/(w*w) < s.period)

def NewtonStage.ordinary (s : NewtonStage) : Engine :=
  let w := words s.bits
  if s.gpu then
    if s.device.cooperative && direct .newton w s.span s.fresh then .gpuDirect else .ntt
  else if 3 ≤ s.device.threads ∧ (1024 ≤ w ∨ (192 ≤ w ∧ 2048 ≤ s.period)) then .team
  else .st

def NewtonStage.automatic (s : NewtonStage) : Engine :=
  if s.ordinary = .st ∧ 8 ≤ s.device.threads ∧ 4096 ≤ s.bits ∧ 2048 ≤ s.span then .team
  else s.ordinary

def NewtonStage.run (s : NewtonStage) (choice : Choice) : Option Engine :=
  if choice = .pin .mt2 then none else choose s.device (guarded s.target) s.automatic choice

theorem NewtonStage.no_mt2 (s : NewtonStage) (choice : Choice) :
    s.run choice ≠ some .mt2 := by
  cases choice with
  | auto =>
    simp only [run, choose, automatic, ordinary]
    split_ifs <;> simp
  | pin e => cases e <;> simp [run,choose,force]

/-- A fair fixed-input comparison can differ by product-team promotion.
Hierarchical can independently choose a different stage width or period. -/
theorem auto_difference (s : NewtonStage) (changed : s.automatic ≠ s.ordinary) :
    s.ordinary = .st ∧ s.automatic = .team ∧ 8 ≤ s.device.threads ∧
    4096 ≤ s.bits ∧ 2048 ≤ s.span := by
  unfold NewtonStage.automatic at *
  split at changed <;> grind

/-- A stage can include a retry or the unskipped final validation.
The statement covers any list, including changing precision and product
availability. An unavailable engine produces no successful trace. -/
inductive Attempt where
  | reference (s : ReferenceStage)
  | newton (s : NewtonStage)
  | recovery (device : Device) (bits : ℕ) (ordinary : Engine)

def Attempt.run (choice : Choice) : Attempt → Option Engine
  | .reference s => s.run choice
  | .newton s => s.run choice
  | .recovery d bits e => choose d bits e choice

theorem Attempt.manual {a : Attempt} {e actual : Engine}
    (h : a.run (.pin e) = some actual) : actual = e := by
  cases a with
  | reference s => exact pinned (picked := s.automatic) h
  | newton s =>
    change s.run (.pin e) = some actual at h
    unfold NewtonStage.run at h
    split at h
    · contradiction
    · exact pinned (picked := s.automatic) h
  | recovery _ _ x => exact pinned (picked := x) h

theorem trace_pinned {as : List Attempt} {es : List Engine} {e : Engine}
    (ok : as.mapM (Attempt.run (.pin e)) = some es) :
    es = List.replicate as.length e := by
  induction as generalizing es with
  | nil => simpa using ok.symm
  | cons a rest ih =>
    cases h : a.run (.pin e) with
    | none => simp [List.mapM_cons, h] at ok
    | some x =>
      cases tail : rest.mapM (Attempt.run (.pin e)) with
      | none => simp [List.mapM_cons, h, tail] at ok
      | some xs =>
        simp [List.mapM_cons, h, tail] at ok
        rw [← ok, ih tail, Attempt.manual h, List.length_cons, List.replicate_succ]

end FractalSharkProofs.ReferenceOrbit.HierarchicalEngines
