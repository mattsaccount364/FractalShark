module

public import FractalSharkProofs.ReferenceOrbit.LAv3JetGuard
import Mathlib.Tactic.Ring

/-! Dynamic replay moves a physical reference cursor, independently of
the recorded table index. At a missing or rejected row it may descend
but must not advance the orbit. A decision to widen defers all writes
until the second attempt is available. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.JetRoute

-- M is the maximum absolute integer component of the 2^-p grid
-- vector. 2*M upper bounds its Euclidean norm in grid units, M lower
-- bounds it. Zero linear output has no positive relative budget.
def small (p bits q u l : ℕ) : Bool :=
  q == 0 || u == 0 || (0 < l &&
    q.log2+1+2*(u.log2+1)+3+bits ≤ 2*p+l.log2)

theorem relative {p bits q u l : ℕ} (yes : small p bits q u l = true) :
    (2*q)*(2*u)^2*2^bits ≤ 2^(2*p)*l := by
  simp only [small,Bool.or_eq_true,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at yes
  rcases yes with (rfl | rfl) | ⟨positive,room⟩
  · simp
  · simp
  have hq : q ≤ 2^(q.log2+1) := Nat.lt_log2_self.le
  have hu : u ≤ 2^(u.log2+1) := Nat.lt_log2_self.le
  calc
    _ = q*u^2*2^3*2^bits := by ring
    _ ≤ 2^(q.log2+1)*(2^(u.log2+1))^2*2^3*2^bits :=
      Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _
        (Nat.mul_le_mul hq (Nat.pow_le_pow_left hu 2)))
    _ = 2^(q.log2+1+2*(u.log2+1)+3+bits) := by
      rw [← pow_mul,Nat.mul_comm (u.log2+1),← pow_add,← pow_add,← pow_add]
    _ ≤ 2^(2*p+l.log2) := Nat.pow_le_pow_right (by decide) room
    _ ≤ _ := by rw [pow_add]; exact Nat.mul_le_mul_left _ (Nat.log2_self_le positive.ne')

structure Position where
  count : ℕ
  cursor : ℕ
  level : ℕ
  deriving Repr, BEq, Inhabited

-- level is one plus the stage number and becomes zero for scalar work.
def descend (s : Position) : Position := {s with level := s.level-1}

def ready (s : Position) (limit entries span : ℕ) : Bool :=
  0 < span && span ≤ limit-s.count && s.cursor+span < entries

def commit (s : Position) (span : ℕ) (reset : Bool) : Position :=
  ⟨s.count+span,if reset then 0 else s.cursor+span,s.level⟩

def fuel (s : Position) (limit : ℕ) := limit-s.count+s.level

theorem retry (s : Position) (limit : ℕ) (active : 0 < s.level) :
    (descend s).count = s.count ∧ (descend s).cursor = s.cursor ∧
    fuel (descend s) limit + 1 = fuel s limit := by
  refine ⟨rfl,rfl,?_⟩
  simp only [descend,fuel,Nat.add_assoc,Nat.sub_add_cancel active]

theorem progress {s : Position} {limit entries span : ℕ} (reset : Bool)
    (h : ready s limit entries span = true) :
    let t := commit s span reset
    s.count < t.count ∧ t.count ≤ limit ∧ t.cursor < entries ∧
      fuel t limit + span = fuel s limit := by
  simp only [ready,Bool.and_eq_true,decide_eq_true_eq] at h
  simp only [commit,fuel]
  split <;> omega

-- Exact reference rebasing in the model. If the stored sum is rounded,
-- the same explicit rounding term must be added to JetGuard.selected.
theorem rebase (z d : ℂ) (reset : Bool) :
    (if reset then (0:ℂ) else z) + (if reset then z+d else d) = z+d := by
  cases reset <;> simp

-- The threshold comparisons use two strict inequalities. A source
-- interval containing equality requires the actual comparison or repair.
def eligible (dc prepared tc tz : ℕ) := dc < tc ∧ prepared < tz

theorem robust {dc u tc tz e : ℕ} (x : dc+e < tc) (y : u+e < tz)
    {b v : ℕ} (m : b ≤ dc+e) (n : v ≤ u+e) : eligible b v tc tz :=
  ⟨m.trans_lt x,n.trans_lt y⟩

theorem reject {dc u tc tz lowC lowU : ℕ} (x : tc ≤ lowC ∨ tz ≤ lowU)
    (m : lowC ≤ dc) (n : lowU ≤ u) : ¬ eligible dc u tc tz := by
  unfold eligible
  omega

-- Count the attempted descent, preparation, wide retry and scalar suffix.
-- Build/upload are paid once across all reused frames.
structure Ledger where
  probes : ℕ
  accepted : ℕ
  squares : ℕ
  wide : ℕ
  tail : ℕ
  deriving Inhabited, Repr

def add (a b : Ledger) : Ledger :=
  ⟨a.probes+b.probes,a.accepted+b.accepted,a.squares+b.squares,a.wide+b.wide,a.tail+b.tail⟩

def charge (p a : Ledger) :=
  p.probes*a.probes+p.accepted*a.accepted+p.squares*a.squares+p.wide*a.wide+p.tail*a.tail

theorem aggregate (p a b : Ledger) : charge p (add a b) = charge p a + charge p b := by
  simp only [charge,add]
  ring

def deadline (baseline fixed extra : ℕ) : Option ℕ :=
  if 0 < extra ∧ fixed ≤ 95*baseline/100 then some ((95*baseline/100-fixed)/extra)
  else none

theorem break_even {baseline fixed extra top : ℕ}
    (pay : deadline baseline fixed extra = some top) (price : ℕ) :
    100*(fixed + extra*price) ≤ 95*baseline ↔ price ≤ top := by
  unfold deadline at pay
  split at pay
  · rename_i ok
    cases pay
    rw [Nat.mul_comm 100,← Nat.le_div_iff_mul_le (by decide),Nat.le_div_iff_mul_le ok.1,
      Nat.mul_comm price]
    omega
  · contradiction

theorem amortize (build frames old live : ℕ) :
    build+frames*live < frames*old ↔ build < frames*(old-live) := by
  rw [Nat.mul_sub]
  omega

-- The work selector may read the stored short coefficient. Trimming
-- its magnitude changes neither the leading exponent nor the zero tag.
theorem leading (bits : ℕ) (x : ℤ) :
    (Jet.trim bits x).natAbs ≤ x.natAbs ∧
    (x.natAbs ≠ 0 → 2^x.natAbs.log2 ≤ (Jet.trim bits x).natAbs) := by
  let n := x.natAbs
  let d := if bits = 0 then 0 else n.log2+1-bits
  have hd : d ≤ n.log2 := by unfold d; split <;> omega
  have pos : 0 < 2^d := by positivity
  have eq : (Jet.trim bits x).natAbs = n/2^d*2^d := by
    simp only [Jet.trim,Nat.shiftRight_eq_div_pow]
    split <;> simp only [Int.natAbs_neg,Int.natAbs_natCast] <;> rfl
  rw [eq]
  refine ⟨Nat.div_mul_le_self ..,?_⟩
  intro nz
  have l : 2^(n.log2-d) ≤ n/2^d := by
    rw [Nat.le_div_iff_mul_le pos,← pow_add,Nat.sub_add_cancel hd]
    exact Nat.log2_self_le nz
  have bound := Nat.mul_le_mul_right (2^d) l
  rw [← pow_add,Nat.sub_add_cancel hd] at bound
  exact bound

theorem magnitude (bits : ℕ) (x y : ℤ) :
    let old := max x.natAbs y.natAbs
    let new := max (Jet.trim bits x).natAbs (Jet.trim bits y).natAbs
    (new = 0 ↔ old = 0) ∧ new.log2 = old.log2 := by
  let old := max x.natAbs y.natAbs
  let new := max (Jet.trim bits x).natAbs (Jet.trim bits y).natAbs
  have bound : new ≤ old := max_le_max (leading bits x).1 (leading bits y).1
  by_cases zero : old = 0
  · change (new = 0 ↔ old = 0) ∧ new.log2 = old.log2
    rw [show new = 0 by omega,zero]
    simp
  have lo : 2^old.log2 ≤ new := by
    rcases le_total x.natAbs y.natAbs with a | a
    · unfold old at *
      rw [max_eq_right a] at zero ⊢
      exact ((leading bits y).2 zero).trans (le_max_right ..)
    · unfold old at *
      rw [max_eq_left a] at zero ⊢
      exact ((leading bits x).2 zero).trans (le_max_left ..)
  have nz : new ≠ 0 := (lt_of_lt_of_le (by positivity) lo).ne'
  have a := (Nat.le_log2 nz).mpr lo
  have b := (Nat.le_log2 zero).mpr ((Nat.log2_self_le nz).trans bound)
  exact ⟨iff_of_false nz zero,by change new.log2 = old.log2; omega⟩

theorem lookup (p bits width : ℕ) (x y : ℤ) (u l : ℕ) :
    small p bits (max (Jet.trim width x).natAbs (Jet.trim width y).natAbs) u l =
      small p bits (max x.natAbs y.natAbs) u l := by
  obtain ⟨zero,log⟩ := magnitude width x y
  apply Bool.eq_iff_iff.mpr
  simp only [small,log,Bool.or_eq_true,beq_iff_eq,zero]

-- Keep unsuccessful lookups and a conservative selector charge visible
-- as separate quantities, expressed in units of the same probe price.
def priced (a : Ledger) (missing checks : ℕ) : Ledger :=
  {a with probes := a.probes+missing+checks}

theorem surcharge (r a : Ledger) (missing checks : ℕ) :
    charge r (priced a missing checks) = charge r a + r.probes*(missing+checks) := by
  simp only [priced,charge]
  ring

-- Compare against applying the square at every accepted row only
-- when the visits to all other states have the same cost.
theorem selector (shared probes fee rows kept product : ℕ) (fit : kept ≤ rows) :
    shared+probes*fee+kept*product < shared+rows*product ↔
      probes*fee < (rows-kept)*product := by
  rw [Nat.sub_mul]
  have := Nat.mul_le_mul_right product fit
  omega

end FractalSharkProofs.ReferenceOrbit.LAv3.JetRoute
