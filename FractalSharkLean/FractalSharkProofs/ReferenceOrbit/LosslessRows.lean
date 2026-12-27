module

public import FractalSharkProofs.ReferenceOrbit.LosslessSharing

/-! A row key covers the published fields, including the length and the
shared HDR exponents. The child link belongs to the occurrence. Equality is
word equality, including both halves of a paired mantissa. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.Lossless

variable {w i : Nat}

structure Scalar (w : Nat) where
  value : BitVec w
  exponent : BitVec 32
  deriving Repr, Inhabited, DecidableEq

structure Complex (w : Nat) where
  xy : Pair w
  exponent : BitVec 32
  deriving Repr, Inhabited, DecidableEq

structure Payload (w i : Nat) where
  reference : Complex w
  zCoeff : Complex w
  cCoeff : Complex w
  limitZ : Scalar w
  limitC : Scalar w
  length : BitVec i
  deriving Repr, Inhabited, DecidableEq

structure Row (w i : Nat) where
  data : Payload w i
  link : BitVec i
  deriving Repr, Inhabited, DecidableEq

/-- No row is allowed to cross an ID partition. A partition starts on
a page boundary, including partitions beyond the first 2^32 occurrences. -/
theorem one_partition (logical : Nat) :
    (4096 * (logical / 4096)) / 2^32 = logical / 2^32 := by omega

theorem partition_fits (first logical base id : Nat)
    (localId : base ≤ id) (index : id - base ≤ logical - first)
    (range : logical < first + 2^32) :
    id - base < 2^32 ∧ base + (BitVec.ofNat 32 (id - base)).toNat = id := by
  have h : id - base < 2^32 := by omega
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt h]
  omega

/-- One link word in a 32-bit render, two in a 64-bit render. -/
structure Record where
  id : BitVec 32
  low : BitVec 32
  high : BitVec 32
  deriving Repr, Inhabited, DecidableEq

def record (base id : Nat) (link : BitVec i) : Record :=
  ⟨BitVec.ofNat 32 (id-base),link.setWidth 32,(link >>> 32).setWidth 32⟩

def Record.link (r : Record) (i : Nat) :=
  r.low.setWidth i ||| (r.high.setWidth i <<< 32)

def Counter (i : Nat) := i = 32 ∨ i = 64

theorem link_exact (base id : Nat) (link : BitVec i) (width : Counter i) :
    (record base id link).link i = link := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  simp only [Record.link,record,BitVec.getLsbD_or,BitVec.getLsbD_shiftLeft,BitVec.getLsbD_setWidth,
    BitVec.getLsbD_ushiftRight,decide_eq_true hj,Bool.true_and]
  by_cases h : j < 32
  · simp [h]
  · have hi : j-32 < i := by omega
    have h32 : j-32 < 32 := by
      unfold Counter at width
      omega
    have eq : 32+(j-32) = j := by omega
    simp [h,hi,h32,eq]

/-- Dense pages use direct addressing. Indexed pages name a payload
partition and an array of occurrence records. Slots count rows. -/
inductive Page (w i : Nat) where
  | dense (rows : Nat → Option (Row w i))
  | indexed (base : Nat) (records : Nat → Option Record)

def Page.read (page : Page w i) (dict : List (Payload w i)) (slot : Nat) :
    Option (Row w i) :=
  match page with
  | .dense rows => rows slot
  | .indexed base entries => do
    let entry ← entries slot
    let data ← dict[base + entry.id.toNat]?
    return ⟨data,entry.link i⟩

structure RowPolicy (w i : Nat) where
  candidate : Strategy (Payload w i)
  indexed : Nat → Bool
  base : Nat → Nat

def dictionary (policy : RowPolicy w i) (xs : List (Row w i)) :=
  intern policy.candidate (xs.map Row.data)

/-- The dense alternative is available for every page. The address check
models the partition invariant. It is independent of the byte-cost policy. -/
def pageFor (policy : RowPolicy w i) (xs : List (Row w i)) (page : Nat) : Page w i :=
  let start := 4096 * page
  let d := dictionary policy xs
  let base := policy.base page
  let representable := (d.ids.drop start |>.take 4096).all
    fun id => decide (base ≤ id ∧ id - base < 2^32)
  if policy.indexed page && representable then
    let links := xs.map Row.link
    .indexed base (fun slot => do
      let id ← d.ids[start+slot]?
      let link ← links[start+slot]?
      return record base id link)
  else .dense (fun slot => xs[start+slot]?)

def rowAt (policy : RowPolicy w i) (xs : List (Row w i)) (n : Nat) : Option (Row w i) :=
  (pageFor policy xs (n/4096)).read (dictionary policy xs).physical (n%4096)

theorem row_exact (policy : RowPolicy w i) (xs : List (Row w i))
    (width : Counter i) (n : Nat) : rowAt policy xs n = xs[n]? := by
  let d := dictionary policy xs
  let base := policy.base (n/4096)
  have ok : d.Represents (xs.map Row.data) := intern_exact _ _
  have same := ok.2 n
  unfold Intern.lookup at same
  rw [List.getElem?_map] at same
  unfold rowAt pageFor
  dsimp only
  split
  · rename_i fit
    have can := List.all_eq_true.mp (Bool.and_eq_true_iff.mp fit).2
    simp only [Page.read,Nat.div_add_mod,List.getElem?_map]
    cases entry : xs[n]? with
    | none =>
      cases (dictionary policy xs).ids[n]? <;> rfl
    | some row =>
      rw [entry] at same
      obtain ⟨id,lookup,found⟩ := Option.bind_eq_some_iff.mp same
      have member : id ∈ (d.ids.drop (4096 * (n/4096)) |>.take 4096) := by
        refine List.mem_iff_getElem?.mpr ⟨n%4096,?_⟩
        rw [List.getElem?_take,ite_eq_left (by omega), List.getElem?_drop,Nat.div_add_mod]
        exact lookup
      have valid : base ≤ id ∧ id - base < 2^32 := of_decide_eq_true (can id member)
      have index : base + (record base id row.link).id.toNat = id := by
        simp only [record,BitVec.toNat_ofNat,Nat.mod_eq_of_lt valid.2]
        omega
      change (dictionary policy xs).ids[n]? = _ at lookup
      rw [lookup]
      change (do
        let data ← d.physical[base + (record base id row.link).id.toNat]?
        return (⟨data,(record base id row.link).link i⟩ : Row w i)) = _
      rw [index,found,link_exact _ _ _ width]
      rfl
  · simp [Page.read,Nat.div_add_mod]

/-- A real row may be used as a successor, terminal, or coefficient row.
No arithmetic on the child link is involved in finding its successor. -/
theorem row_pair (policy : RowPolicy w i) (xs : List (Row w i))
    (width : Counter i) (base slot : Nat) :
    (rowAt policy xs (base+slot),rowAt policy xs (base+slot+1)) =
      (xs[base+slot]?,xs[base+slot+1]?) := by
  rw [row_exact _ _ width, row_exact _ _ width]

/-- Re-reading the complete table in logical order restores all links.
This also applies at an ordered merge of independently compressed workers. -/
def logicalRows (policy : RowPolicy w i) (xs : List (Row w i)) :=
  List.ofFn fun j : Fin xs.length => (rowAt policy xs j.val).getD default

theorem logicalRows_exact (policy : RowPolicy w i) (xs : List (Row w i))
    (width : Counter i) : logicalRows policy xs = xs := by
  simp only [logicalRows,row_exact _ _ width,List.getElem?_eq_getElem (Fin.isLt _),
    Option.getD_some,List.ofFn_getElem]

theorem merge_exact (worker main : RowPolicy w i) (groups : List (List (Row w i)))
    (width : Counter i) :
    logicalRows main (groups.flatMap (logicalRows worker)) = groups.flatten := by
  simp [logicalRows_exact _ _ width, List.flatMap_def,funext (fun x => logicalRows_exact worker x width)]

end FractalSharkProofs.ReferenceOrbit.Lossless
