module
public import FractalSharkProofs.ReferenceOrbit.LAv3BuildWindow

/-! Three host LA construction experiments. Their scope is the
extension loop after initialization, in either worker role. The model
keeps the implementation's rounded payload opaque. A rejected tentative
extension is consulted for a lookahead, never published as the old row. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.BuilderVariants

structure Row (M R : Type) where
  minimum : M
  payload : R

structure Builder (M R Z : Type) where
  lower : M → Z → M
  extend : Row M R → Z → R
  stageZero : M → M → Bool
  detect : M → Z → Bool
  start : Z → Row M R

inductive Variant where
  | original | minimum | boundary | readOnly
  deriving DecidableEq

variable {M R Z W : Type}

structure Cut (M R : Type) where
  published : Option (Row M R × ℕ × ℕ)
  current : Row M R
  next : ℕ
  start : ℕ
  stop : ℕ

def step (b : Builder M R Z) (r : Row M R) (z : Z) : Row M R :=
  ⟨b.lower r.minimum z, b.extend r z⟩

-- The lookahead uses the general period threshold, which can differ
-- from the threshold used by Step. Do not omit this last comparison
-- at the boundary, where the original reader still consumes a sample.
def close (b : Builder M R Z) (r : Row M R) (m : M)
    (z successor : Z) (beginAt i n period : ℕ) : Cut M R :=
  let append := !b.detect m successor && decide (i+1 < n)
  let seed := b.start z
  ⟨some (r,i-beginAt,i),if append then step b seed successor else seed,
    i+1+append.toNat,i,i+period⟩

def original (b : Builder M R Z) (r : Row M R) (z y : Z)
    (start stop i n period : ℕ) : Cut M R :=
  let tmp := step b r z
  if b.stageZero r.minimum tmp.minimum || decide (stop ≤ i) then
    close b r tmp.minimum z y start i n period
  else ⟨none,tmp,i+1,start,stop⟩

-- This shortcut is available only for the minimum detector. A
-- threshold-based detector is passed straight through to its old Step.
def candidate (v : Variant) (b : Builder M R Z) (r : Row M R) (z y : Z)
    (start stop i n period : ℕ) : Cut M R :=
  let m := b.lower r.minimum z
  if (v == .minimum && (b.stageZero r.minimum m || decide (stop ≤ i))) ||
      (v == .boundary && decide (stop ≤ i)) then
    close b r m z y start i n period
  else original b r z y start stop i n period

theorem same (v : Variant) (b : Builder M R Z) (r : Row M R) (z y : Z)
    (start stop i n period : ℕ) :
    candidate v b r z y start stop i n period = original b r z y start stop i n period := by
  cases v <;> cases h : b.stageZero r.minimum (b.lower r.minimum z) <;>
    by_cases c : stop ≤ i <;> simp [candidate,original,step,h,c]

-- Every decision (including the advanced cursor used by the MT
-- termination test) is carried through arbitrary worker continuations.
theorem replay {S : Type} (v : Variant) (b : Builder M R Z)
    (drive : (Row M R → Z → Z → ℕ → ℕ → ℕ → ℕ → ℕ → Cut M R) → S) :
    drive (candidate v b) = drive (original b) := by
  congr 1
  funext r x y a e i n p
  exact same v b r x y a e i n p

-- Both initial reads have already been made. Baseline MakeOrbitEntry
-- rereads i, and i+1 only if appended. On a compressed reader permit
-- arbitrary state changes and preserve that same sequence of calls.
def reread (get : W → ℕ → Z × W) (after : W) (i : ℕ) (append : Bool) : Z × Option Z × W :=
  let (x,w) := get after i
  if append then
    let (y,u) := get w (i+1)
    (x,some y,u)
  else (x,none,w)

def cached (plain : Bool) (get : W → ℕ → Z × W) (after : W) (i : ℕ) (append : Bool)
    (z y : Z) :=
  if plain then (z,if append then some y else none,after)
  else reread get after i append

theorem sample (plain : Bool) (get : W → ℕ → Z × W) (after : W) (i : ℕ)
    (append : Bool) (z y : Z)
    (immutable : plain → get after i = (z,after) ∧ get after (i+1) = (y,after)) :
    cached plain get after i append z y = reread get after i append := by
  cases plain
  · rfl
  · obtain ⟨hx,hy⟩ := immutable rfl
    cases append <;> simp [cached,reread,hx,hy]

-- A cached read of a stateful decoder would change its cursor even
-- if the coordinates agree. This is why compression retains the reads.
theorem stateful :
    let read := fun (state index : ℕ) => (index,state+1)
    cached true read 4 6 true 6 7 ≠ reread read 4 6 true := by decide +kernel

-- Threshold publication copies each stage's first row. AT only
-- observes those fields. Trim and conversion see the same stage array.
def publish (firstRow : ℕ → M) (stages : List (ℕ × M)) :=
  stages.map fun p => (p.1,firstRow p.1)

theorem once (firstRow : ℕ → M) (stages : List (ℕ × M)) :
    publish firstRow (publish firstRow stages) = publish firstRow stages := by
  simp [publish,List.map_map,Function.comp_def]

theorem transform {A : Type} (firstRow : ℕ → M) (stages : List (ℕ × M))
    (observe : List (ℕ × M) → A) :
    let s := publish firstRow stages
    (observe s,publish firstRow s) = (observe s,s) := by
  simp only [once]

-- All terms are elapsed time on the slow worker path. Treat a cache
-- hit as the cost it actually saves, including zero. A rejected cut can
-- remove extension work and one or two reads, while checking every
-- accepted row can be expensive.
def saved (cuts reads stages stepCost readCost copyCost : ℕ) :=
  cuts*stepCost + reads*readCost + stages*copyCost

theorem gate (base benefit probes probeCost extra : ℕ) (within : benefit ≤ base) :
    100*(base-benefit+probes*probeCost+extra) ≤ 95*base ↔
      5*base+100*(probes*probeCost+extra) ≤ 100*benefit := by omega

theorem reads (cuts appends : ℕ) (subset : appends ≤ cuts) :
    cuts+appends ≤ 2*cuts := by omega

theorem amortize (tables kernel frames fixed savedPerBuild overheadPerFrame : ℕ)
    (ok : savedPerBuild ≤ tables) :
    fixed+(tables-savedPerBuild)+frames*(kernel+overheadPerFrame) <
      fixed+tables+frames*kernel ↔ frames*overheadPerFrame < savedPerBuild := by
  rw [Nat.mul_add]
  omega

end FractalSharkProofs.ReferenceOrbit.LAv3.BuilderVariants
