module

public import FractalSharkProofs.ReferenceOrbit.LAv3Leases

/-! The serialized RefOrbitCalc cache. One orbit has at most one attached
hierarchy. A renderer caches the entire upload. The history below is ghost
state for the proof, with no runtime table of old generations or readers. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.HostCache

open Reuse

-- Geometry includes the closed-box test and positivity of both radii
-- for a periodic stop. Units are iteration counts and reduced radii.
structure Coverage where
  inside : Bool
  precisionOK : Bool
  limit : ℕ
  stored : ℕ
  length : ℕ
  periodic : Bool
  viewRadius : ℚ
  generationRadius : ℚ

def usable (c : Coverage) : Prop :=
  c.inside ∧ c.precisionOK ∧ ¬ (c.stored ≤ c.length ∧ c.stored < c.limit) ∧
  (c.periodic → 0 < c.generationRadius ∧ c.generationRadius ≤ c.viewRadius)

theorem coverage {c : Coverage} (h : usable c) :
    (c.stored ≤ c.length → c.limit ≤ c.stored) ∧
    (c.periodic → 0 < c.viewRadius ∧ c.generationRadius ≤ c.viewRadius) := by
  refine ⟨fun hl => le_of_not_gt fun hg => h.2.2.1 ⟨hl,hg⟩,fun hp => ?_⟩
  obtain ⟨pos,sub⟩ := h.2.2.2 hp
  exact ⟨pos.trans_le sub,sub⟩

-- A conversion records its exact source identity, even after eviction.
-- An existing converted hit is self-contained. On a miss equality of
-- zoom or of the target format alone must never authorize copying rows.
variable {O P T U : Type}

structure Pair (P U : Type) where
  source : ℕ
  samples : P
  rows : Option (Config × U)

structure Pipeline (O P T U : Type) where
  source : ℕ → O
  narrow : O → P
  construct : O → Config → T
  convert : T → U

def Pipeline.rows (f : Pipeline O P T U) (id : ℕ) (q : Config) :=
  f.convert (f.construct (f.source id) q)

def sound (f : Pipeline O P T U) (x : Pair P U) :=
  x.samples = f.narrow (f.source x.source) ∧
  ∀ q t, x.rows = some (q,t) → t = f.rows x.source q

def preparePair (f : Pipeline O P T U) (x : Pair P U) (source : Option ℕ)
    (q : Config) : Option (Pair P U) :=
  if x.rows.map Prod.fst = some q then some x
  else if source = some x.source then some {x with rows := some (q,f.rows x.source q)}
  else none

theorem prepared {f : Pipeline O P T U} {x y : Pair P U} {src : Option ℕ} {q : Config}
    (ok : sound f x) (h : preparePair f x src q = some y) :
    y.source = x.source ∧ y.samples = x.samples ∧
    y.rows = some (q,f.rows x.source q) ∧ sound f y := by
  unfold preparePair at h
  split at h
  · rename_i hit
    cases h
    obtain ⟨⟨k,t⟩,row,eq⟩ := Option.map_eq_some_iff.mp hit
    change k = q at eq
    subst k
    exact ⟨rfl,rfl,by rw [← ok.2 q t row,row],ok⟩
  · split at h
    · cases h
      exact ⟨rfl,rfl,rfl,ok.1,by simp_all⟩
    · contradiction

theorem orphan (f : Pipeline O P T U) (x : Pair P U) (q : Config)
    (src : Option ℕ) (miss : x.rows.map Prod.fst ≠ some q) (other : src ≠ some x.source) :
    preparePair f x src q = none := by simp [preparePair,miss,other]

-- Render identities are stable across a table-only clear. An upload
-- serial changes even if a later build returns to the original config.
structure Image where
  orbit : ℕ
  rows : Option Config
  deriving DecidableEq

structure Tagged where
  serial : ℕ
  image : Image
  deriving DecidableEq

structure History where
  clock : ℕ
  atSerial : ℕ → Option Image

def known (h : History) (x : Tagged) :=
  0 < x.serial ∧ x.serial ≤ h.clock ∧ h.atSerial x.serial = some x.image

def assign (h : History) (v : Image) : History × Tagged :=
  (⟨h.clock+1,fun n => if n = h.clock+1 then some v else h.atSerial n⟩,⟨h.clock+1,v⟩)

theorem issue (h : History) (v : Image) :
    known (assign h v).1 (assign h v).2 ∧
    ∀ x, known h x → known (assign h v).1 x ∧ x.serial < (assign h v).2.serial := by
  constructor
  · simp [known,assign]
  · rintro x ⟨pos,le,ok⟩
    have lt : x.serial < h.clock+1 := Nat.lt_succ_of_le le
    exact ⟨⟨pos,lt.le,by simp [assign,lt.ne,ok]⟩,lt⟩

theorem unique {h : History} {x y : Tagged} (a : known h x) (b : known h y)
    (same : x.serial = y.serial) : x = y := by
  have i := a.2.2
  rw [same,b.2.2] at i
  have j := Option.some.inj i
  cases x; cases y
  simp_all

def change (h : History) (x : Tagged) (rows : Option Config) (forced : Bool) :=
  if !forced && decide (x.image.rows = rows) then (h,x)
  else assign h {x.image with rows := rows}

theorem replace {h : History} {x : Tagged} (ok : known h x) (rows : Option Config)
    (forced : Bool) :
    let r := change h x rows forced
    known r.1 r.2 ∧ r.2.image = ⟨x.image.orbit,rows⟩ ∧
    (r.2.serial = x.serial ↔ forced = false ∧ x.image.rows = rows) ∧
    (∀ y, known h y → known r.1 y) := by
  simp only [change,Bool.and_eq_true,Bool.not_eq_true',decide_eq_true_eq]
  split
  · rename_i hit
    exact ⟨ok,by rw [← hit.2],iff_of_true rfl hit,fun _ hy => hy⟩
  · rename_i miss
    have fresh := issue h (Image.mk x.image.orbit rows)
    exact ⟨fresh.1,rfl,iff_of_false (fresh.2 x ok).2.ne' miss,fun y hy => (fresh.2 y hy).1⟩

-- Any number of other renderer slots may still name older images.
-- A failed cold transfer clears the slot and produces no drawable.
def upload (d : Option Tagged) (x : Tagged) (copiesFinished : Bool) : Option Tagged :=
  if d.map Tagged.serial = some x.serial then d
  else if copiesFinished then some x else none

theorem drawable {h : History} {d : Option Tagged} {x y : Tagged} {done : Bool}
    (host : known h x) (slot : ∀ w, d = some w → known h w)
    (draw : upload d x done = some y) : y = x := by
  unfold upload at draw
  split at draw
  · rename_i hit
    rw [draw] at hit
    exact unique (slot _ draw) host (Option.some.inj hit)
  · split at draw
    · exact (Option.some.inj draw).symm
    · contradiction

theorem failed {h : History} {d x : Tagged} (slot : known h d) (host : known h x)
    (stale : d.image ≠ x.image) : upload (some d) x false = none := by
  have ne : d.serial ≠ x.serial := fun eq => stale (congrArg Tagged.image (unique slot host eq))
  simp [upload,ne]

-- A → detached → A defeats a check that compares only orbit identity
-- or just the LA version. Neither old upload can serve the last request.
theorem detach_rebuild {h : History} {x : Tagged} {q : Config} (ok : known h x)
    (attached : x.image.rows = some q) :
    let a := change h x none false
    let b := change a.1 a.2 (some q) false
    x.serial < a.2.serial ∧ a.2.serial < b.2.serial ∧ b.2.image = x.image ∧
    upload (some x) b.2 false = none ∧ upload (some a.2) b.2 false = none := by
  have lt := ok.2.1
  have eq : Image.mk x.image.orbit (some q) = x.image := by rw [← attached]
  simp [change,attached,assign,upload,eq,show x.serial ≠ h.clock+1+1 by omega,
    Nat.lt_succ_of_le lt]

end FractalSharkProofs.ReferenceOrbit.LAv3.HostCache
