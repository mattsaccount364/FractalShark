module

public import FractalSharkProofs.ReferenceOrbit.LAv3ATReplay

/-! Reconstruct only the first selected LA block. Method 1 uses the
minimum of the interior Chebyshev norms. A parent tests the boundary
before incorporating the right child's minimum. Each split excludes
the boundary from both children. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ATReplay

structure Segment where
  start : Nat
  stop : Nat
  minimum : Nat
  row : Row
  deriving Inhabited

def units (n : Nat) : Array Segment :=
  (Array.range n).map fun i => ⟨i,i+1,4*scale,seed⟩

def merge (zero : Bool) (p : Arithmetic) (l r : Segment) (z : Z) : Segment :=
  ⟨l.start,r.stop,min (min l.minimum z.mag) r.minimum,
   if zero then step p l.row z else join p l.row z r.row⟩

-- Determine the first period, including the endpoint as a lookahead.
-- A failure to find it here means that the prefix cannot specify this
-- stage. Refuse to guess where a later reference would have split it.
def period (zero : Bool) (zs : Array Z) (rows : Array Segment) : Option Nat := do
  let mut mag := rows[0]!.minimum
  let factor := if zero then 4 else 32
  for i in [1:rows.size+1] do
    let k := rows[i-1]!.stop
    let m := zs[k]!.mag
    if i ≥ 2 && m*factor < mag then return k
    if i < rows.size then mag := min (min mag m) rows[i]!.minimum
  return ← none

def stage (zero : Bool) (p : Arithmetic) (zs : Array Z) (rows : Array Segment)
    (maxLength : Nat) : Array Segment := Id.run do
  let factor := if zero then 4 else 32
  let mut out := #[]
  let mut acc := rows[0]!
  let mut force := true
  for i in [1:rows.size] do
    let right := rows[i]!
    let z := zs[right.start]!
    let next := merge zero p acc right z
    if !force && (z.mag*factor < acc.minimum || acc.stop ≥ acc.start+maxLength) then
      -- InitializeOrbitStage unconditionally attaches the next sample
      -- after the initial natural period. Subsequent restarts look ahead.
      force := (zero && out.isEmpty) ||
        (i+1 < rows.size && zs[right.stop]!.mag*32 ≥ next.minimum)
      out := out.push acc
      acc := right
    else
      force := false
      acc := next
  return out.push acc

structure Table where
  row : Row
  periods : Array Nat
  stops : Array (Array Nat)
  joins : Nat

def Table.sizes (t : Table) := t.stops.map Array.size

def table (p : Arithmetic) (zs : Array Z) : Except String Table := do
  let mut rows := units steps
  let mut periods := #[]
  let mut stops := #[]
  let mut joins := 0
  for j in [0:5] do
    let some n := period (j == 0) zs rows | throw s!"period outside prefix at stage {j}"
    -- The first return must be natural. A longer period would use
    -- CalculatePeriod and need data outside this reconstruction.
    if n > rows[0]!.stop*64 then throw "synthetic period needed"
    let prev := rows.size
    rows := stage (j == 0) p zs rows n
    periods := periods.push n
    stops := stops.push (rows.map Segment.stop)
    if j != 0 then joins := joins + prev - rows.size
    if rows.size == 1 then
      unless rows[0]!.start == 0 && rows[0]!.stop == steps do throw "wrong period"
      return ⟨rows[0]!.row,periods,stops,joins⟩
  throw "unresolved stage"

end FractalSharkProofs.ReferenceOrbit.ATReplay
