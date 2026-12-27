module

public import FractalSharkProofs.ReferenceOrbit.LosslessRows

/-! End-to-end equality with a dense uncompressed renderer. The proposition
is equality of published counter words, not a claim about the true escape
time. The two machines use the same geometry, LA parameters and deterministic
rounded primitives. No hypothesis equates their references, rows or pixels. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.Lossless

variable {w i : Nat}

/-- The double to two-float split is identical for a directly uploaded
dictionary and on-demand conversion. The operations include signed zero
and the target's treatment of subnormals. -/
structure SplitOps where
  narrow : BitVec 64 → BitVec 32
  widen : BitVec 32 → BitVec 64
  sub64 : BitVec 64 → BitVec 64 → BitVec 64
  add32 : BitVec 32 → BitVec 32 → BitVec 32
  sub32 : BitVec 32 → BitVec 32 → BitVec 32

def SplitOps.split (op : SplitOps) (value : BitVec 64) : BitVec 64 :=
  let a := op.narrow value
  let b := op.narrow (op.sub64 value (op.widen a))
  let head := op.add32 a b
  let t := op.sub32 head a
  let tail := op.add32 (op.sub32 b t) (op.sub32 a (op.sub32 head t))
  tail ++ head

def SplitOps.publish (op : SplitOps) (a : Sample 64) : Sample 64 :=
  ⟨⟨op.split a.xy.x, op.split a.xy.y⟩,a.e⟩

theorem paired_exact (c : Codec 64) (u : Upload) (op : SplitOps)
    (guess : Strategy (Sample 64)) (xs : List (Sample 64)) (j : Nat) :
    readOrbit c u op.publish (intern guess xs) j = (xs.map op.publish)[j]? :=
  readOrbit_exact _ _ _ _ _ _

inductive Grouping where
  | standard | fine | medium | compact
  deriving DecidableEq, Repr, Inhabited

inductive Version where
  | cpu2 | cuda2 | cuda3
  deriving DecidableEq, Repr, Inhabited

inductive Path where
  | full | perturbOnly | laOnly
  deriving DecidableEq, Repr, Inhabited

structure Settings (i : Nat) where
  version : Version
  path : Path
  grouping : Grouping
  budget : BitVec i
  usingRC : Bool

structure Stage (w : Nat) where
  base : Nat
  count : Nat
  threshold : Scalar w
  deriving Repr, Inhabited

abbrev OrbitReader (w : Nat) := Nat → Option (Sample w)
abbrev RowReader (w i : Nat) := Nat → Option (Row w i)

inductive Storage (w i : Nat) where
  | dense
  | dedup (policy : RowPolicy w i)

def Storage.load (storage : Storage w i) (rows : List (Row w i)) : RowReader w i :=
  match storage with
  | .dense => (rows[·]?)
  | .dedup p => rowAt p rows

theorem Storage.load_eq (s : Storage w i) (width : Counter i) (rows : List (Row w i)) :
    s.load rows = (rows[·]?) := by
  cases s with
  | dense => rfl
  | dedup p => exact funext (row_exact p rows width)

/-- Builder state contains the published fields plus separate construction
scratch (minimum magnitudes, stage plans and transform candidates). -/
structure Builder (w i : Nat) where
  rows : List (Row w i)
  stages : List (Stage w)
  scratch : List (BitVec 64)

inductive Edit (w i : Nat) where
  | push (row : Row w i)
  | retract
  | stage (s : Stage w)
  | skip

def edit (b : Builder w i) (action : Edit w i) : Builder w i :=
  match action with
  | .push row => {b with rows := b.rows ++ [row]}
  | .retract => {b with rows := b.rows.dropLast}
  | .stage stage => {b with stages := b.stages ++ [stage]}
  | .skip => b

/-- The schedule fixes detection and grouping decisions as a deterministic
function of the reads. A builder cannot inspect addresses, payload IDs or
hash slots. One operation can read any earlier child, including a terminal. -/
abbrev BuildOp (w i : Nat) := Settings i → OrbitReader w → RowReader w i →
  List (Stage w) → List (BitVec 64) → Edit w i × List (BitVec 64)

def construct (cfg : Settings i) (orbit : OrbitReader w) (storage : Storage w i)
    (plan : List (BuildOp w i)) (start : Builder w i) : Builder w i :=
  plan.foldl (fun b f =>
    let (act,scratch) := f cfg orbit (storage.load b.rows) b.stages b.scratch
    edit {b with scratch} act) start

theorem construction_exact (cfg : Settings i) (orbit : OrbitReader w)
    (storage : Storage w i) (width : Counter i) (plan : List (BuildOp w i)) (b : Builder w i) :
    construct cfg orbit storage plan b = construct cfg orbit .dense plan b := by
  induction plan generalizing b with
  | nil => rfl
  | cons f fs ih =>
    simp only [construct,List.foldl_cons,Storage.load_eq _ width] at *


structure Pixel (w : Nat) where
  count : Nat
  cursor : Nat
  delta : Complex w
  deriving Repr, Inhabited

/-- Each operation acts only on words. The control flow below, including
trial evaluation, lookup of the next logical row and scalar rebasing, does
not rely on a numerical bound on the errors of these operations. -/
structure Ops (w i : Nat) where
  zero : Complex w
  transform : Settings i → List (Stage w) → List (BitVec 64) → RowReader w i →
    Complex w → Nat × Complex w
  accepts : Complex w → Scalar w → Bool
  prepare : Complex w → Complex w → Complex w
  evaluate : Complex w → Complex w → Complex w → Complex w → Complex w
  add : Complex w → Complex w → Complex w
  inside : Complex w → Bool
  reset : Complex w → Complex w → Bool
  cycle : Version → Nat → Nat → Complex w → Nat
  perturb : Version → Sample w → Complex w → Complex w → Complex w
  endpoint : Sample w → Complex w → Complex w
  screen : Version → Sample w → Complex w → Bool
  rebase : Complex w → Complex w → Bool

/-- Each trial returns a new state only if the step is usable and its
endpoint is accepted. Rejection preserves both the count and the delta. -/
def trial (op : Ops w i) (cfg : Settings i) (dc : Complex w)
    (stage : Stage w) (p : Pixel w) (row successor : Row w i) : Option (Pixel w) := do
  let d := row.data
  let length := d.length.toNat
  guard (0 < length ∧ length ≤ cfg.budget.toNat - p.count)
  guard (op.accepts dc d.limitC)
  let prepared := op.prepare d.reference p.delta
  guard (op.accepts prepared d.limitZ)
  let next := op.evaluate prepared d.zCoeff dc d.cCoeff
  let z := op.add successor.data.reference next
  guard (op.inside z)
  let count := p.count + length
  if p.cursor + 1 ≥ stage.count ∨ op.reset z next then
    return ⟨op.cycle cfg.version cfg.budget.toNat count z,0,z⟩
  else return ⟨count,p.cursor+1,next⟩

def traverse (op : Ops w i) (cfg : Settings i) (dc : Complex w) (read : RowReader w i) :
    Nat → List (Stage w) → Pixel w → Pixel w
  | 0, _, p => p
  | _+1, [], p => p
  | fuel+1, s::rest, p =>
    if p.count ≥ cfg.budget.toNat then p
    else if !op.accepts dc s.threshold || p.cursor ≥ s.count then
      traverse op cfg dc read fuel rest p
    else
      let k := s.base + p.cursor
      match read k,read (k+1) with
      | some row,some successor =>
        match trial op cfg dc s p row successor with
        | some next => traverse op cfg dc read fuel (s::rest) next
        | none => traverse op cfg dc read fuel rest {p with cursor := row.link.toNat}
      | _,_ => p

def tail (op : Ops w i) (cfg : Settings i) (dc : Complex w) (read : OrbitReader w)
    (last : Nat) : Nat → Pixel w → Pixel w
  | 0, p => p
  | fuel+1, p =>
    if p.count ≥ cfg.budget.toNat then p
    else
      match read p.cursor, read (p.cursor+1) with
      | some z, some successor =>
        let delta := op.perturb cfg.version z p.delta dc
        let next : Pixel w := ⟨p.count+1,p.cursor+1,delta⟩
        if next.cursor < last && op.screen cfg.version successor delta then
          tail op cfg dc read last fuel next
        else
          let endpoint := op.endpoint successor delta
          if !op.inside endpoint then p
          else if next.cursor ≥ last ∨ op.rebase endpoint delta then
            tail op cfg dc read last fuel ⟨next.count,0,endpoint⟩
          else tail op cfg dc read last fuel next
      | _,_ => p

def pixel (op : Ops w i) (cfg : Settings i) (last : Nat) (read : OrbitReader w)
    (stages : List (Stage w)) (scratch : List (BitVec 64)) (rows : RowReader w i)
    (dc : Complex w) : BitVec i :=
  let start : Pixel w := ⟨0,0,op.zero⟩
  let budget := cfg.budget.toNat
  let jump := if cfg.path = .perturbOnly then start else
    let atState := op.transform cfg stages scratch rows dc
    traverse op cfg dc rows (budget + stages.length) stages.reverse ⟨atState.1,0,atState.2⟩
  let finish := if cfg.path = .laOnly then jump else
    tail op cfg dc read last (budget-jump.count) jump
  BitVec.ofNat i finish.count

/-- The source width is used for construction. A paired kernel may convert
published orbit and coefficient words afterwards. Supersamples are individual
counter words in raster order, before palette mapping. -/
structure Renderer (w i : Nat) where
  ops : Ops w i
  sample : Sample w → Sample w
  coefficients : Payload w i → Payload w i
  stage : Stage w → Stage w
  plan : List (BuildOp w i)
  offsets : List (Complex w)

def convertRow (r : Renderer w i) (row : Row w i) : Row w i :=
  {row with data := r.coefficients row.data}

def render (r : Renderer w i) (cfg : Settings i) (n : Nat) (source published : OrbitReader w)
    (storage : Storage w i) : List (BitVec i) :=
  let built := construct cfg source storage r.plan ⟨[],[],[]⟩
  let rows := fun k => ((storage.load built.rows) k).map (convertRow r)
  r.offsets.map (pixel r.ops cfg (n-1) published (built.stages.map r.stage) built.scratch rows)

theorem storage_exact (r : Renderer w i) (cfg : Settings i) (n : Nat)
    (source published : OrbitReader w) (storage : Storage w i) (width : Counter i) :
    render r cfg n source published storage = render r cfg n source published .dense := by
  simp only [render,construction_exact _ _ _ width,Storage.load_eq _ width]

/-- RC can use either LA layout. This compares the same waypoint reader
on both sides. It makes no exactness claim about RC itself. -/
theorem waypoint_rows_exact (r : Renderer w i) (cfg : Settings i) (n : Nat)
    (rc published : OrbitReader w) (policy : RowPolicy w i) (width : Counter i) :
    render r cfg n rc published (.dedup policy) = render r cfg n rc published .dense :=
  storage_exact _ _ _ _ _ _ width

def raw (r : Renderer w i) (cfg : Settings i) (xs : List (Sample w)) :=
  render r cfg xs.length (xs[·]?) ((xs.map r.sample)[·]?) .dense

def compressed (r : Renderer w i) (cfg : Settings i) (c : Codec w) (upload : Upload)
    (strategy : Strategy (Sample w)) (storage : Storage w i) (xs : List (Sample w)) :=
  let d := intern strategy xs
  render r cfg xs.length (readOrbit c .packed id d) (readOrbit c upload r.sample d) storage

/-- All predictions, block sizes, normalization choices, row layouts and
target conversions, on the complete raster. In particular the theorem does
not assume that the raw and compressed sample or count planes coincide. -/
theorem rendered_words_exact (r : Renderer w i) (cfg : Settings i)
    (c : Codec w) (upload : Upload) (strategy : Strategy (Sample w)) (storage : Storage w i)
    (xs : List (Sample w)) (width : Counter i) :
    compressed r cfg c upload strategy storage xs = raw r cfg xs := by
  have source : readOrbit c .packed id (intern strategy xs) = (xs[·]?) := by
    funext k
    rw [readOrbit_exact,List.map_id]
  have target := funext (readOrbit_exact c upload r.sample strategy xs)
  unfold compressed raw
  dsimp only
  rw [source,target,storage_exact _ _ _ _ _ _ width]

end FractalSharkProofs.ReferenceOrbit.Lossless
