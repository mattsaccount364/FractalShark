module
public import FractalSharkProofs.ReferenceOrbit.GPU.EndToEnd

/-! Assemble rows from contiguous children. The detector chooses how many
children to consume. No detector-specific statistical property is required. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Assembly
open LAv2Handoff LAv2Acceptance LAv2Table LAv2Coefficients ScalarRebase
noncomputable section

/-- Each requested width is one plus the supplied natural number.
Clipping the last group prevents both an empty row and a sentinel read. -/
def partition (want : ℕ → ℕ) (n : ℕ) : Partition n :=
  if h : n = 0 then Partition.raw n else
    let len := min (want n + 1) n
    let one : Partition len := ⟨1,fun i => len*i,by simp,by simp,by
      intro j hj
      have : 0 < len := by unfold len; omega
      rw [show j = 0 by omega]; simpa using this⟩
    have sum : len + (n-len) = n := Nat.add_sub_of_le (min_le_right _ _)
    sum ▸ one.append (partition want (n-len))
termination_by n
decreasing_by omega

structure Builder where
  group : (level count : ℕ) → Partition count
  extend : ∀ a z, Step a z
  merge : ∀ a z b, Composite a z b
  zScale : ℝ
  cScale : ℝ

structure Packet where
  stored : Coefficients
  limits : Thresholds

variable (p : Prefix) (b : Builder)

def samples (i k : ℕ) : ℂ := if h : i+k ≤ p.last then p.sample ⟨i+k,by omega⟩ else 0

def layout : ℕ → Partition p.last
  | 0 => Partition.raw p.last
  | k+1 => let fine := layout k; fine.compose (b.group k fine.count)

def children (k : ℕ) := b.group k (layout p b k).count

/-- At level zero extend the linear tail by one sample. At higher levels
the child already has two stored coefficients and its own restrictions. -/
def combine (k : ℕ) (left : Packet) (z : ℂ) (right : Packet) : Packet :=
  if k = 0 then
    ⟨(b.extend left.stored z).value,left.limits.step left.stored z b.zScale b.cScale⟩
  else
    ⟨(b.merge left.stored z right.stored).value,
      left.limits.composite right.limits left.stored z b.zScale b.cScale⟩

def gather (k : ℕ) (read : ℕ → Packet) (j : ℕ) : ℕ → Packet
  | 0 => read j
  | n+1 => combine b k (gather k read j n)
      (samples p ((layout p b k).cut (j+n+1)) 0) (read (j+n+1))

def packet : ℕ → ℕ → Packet
  | 0,_ => ⟨⟨1,1⟩,.seed⟩
  | k+1,j =>
    let g := children p b k
    gather p b k (packet k) (g.cut j) (g.cut (j+1)-g.cut j-1)

def recipe (height : ℕ) (prepareOp : ScalarRebase.State p → ℂ) : Pipeline.Recipe p where
  height := height
  cuts := layout p b
  raw := rfl
  group := children p b
  emit := by intros; rfl
  payload k j :=
    let t := packet p b k j
    ⟨0,t.stored,t.limits.prepared,t.limits.offset,0⟩
  prepare := prepareOp

theorem extending (k : ℕ) (read : ℕ → Packet) (n : ℕ) :
    NativePipeline.Origin (read 0).limits (gather p b (k+1) read 0 n).limits := by
  induction n with
  | zero => exact .same _
  | succ n ih => exact .merge ih _ _ _ _ _

theorem emitted (height : ℕ) (prep : ScalarRebase.State p → ℂ) :
    NativePipeline.emitted (recipe p b height prep) := by
  intro k _
  refine ⟨(packet p b (k+1) 0).limits,(packet p b (k+2) 0).limits,rfl,rfl,?_⟩
  change NativePipeline.Origin _ (gather p b (k+1) (packet p b (k+1))
    ((children p b (k+1)).cut 0) ((children p b (k+1)).cut 1-(children p b (k+1)).cut 0-1)).limits
  rw [(children p b (k+1)).origin]
  exact extending _ _ _ _ _

def Built (i j : ℕ) (u : Packet) :=
  Nonempty (Build (samples p i) (j-i-1) u.stored)

/-- The junction uses the actual cut rather than the local row number.
An upper merge drops the second Prepare square at this boundary. -/
theorem concatenate {i j l k : ℕ} {x y : Packet} (ij : i < j) (jl : j < l)
    (unit : k = 0 → l = j+1) (hx : Built p i j x) (hy : Built p j l y) :
    Built p i l (combine b k x (samples p j 0) y) := by
  obtain ⟨a⟩ := hx
  obtain ⟨v⟩ := hy
  have atCut : samples p j 0 = samples p i (j-i-1+1) := by
    simp only [samples,Nat.add_zero,show i+(j-i-1+1) = j by omega]
  unfold Built combine
  split
  next h =>
    have hl := unit h
    rw [show l-i-1 = j-i-1+1 by omega,atCut]
    exact ⟨.extend a _⟩
  next =>
    have shifted : samples p j = fun t => samples p i (j-i-1+1+t) := by
      funext t
      simp only [samples,show i+(j-i-1+1+t) = j+t by omega]
    rw [shifted] at v
    rw [show l-i-1 = j-i-1+1+(l-j-1) by omega,atCut]
    exact ⟨.join a v _⟩

theorem assembled (k : ℕ) :
    ∀ j, j < (layout p b k).count →
      Built p ((layout p b k).cut j) ((layout p b k).cut (j+1)) (packet p b k j) := by
  induction k with
  | zero =>
    intro j _
    change Built p j (j+1) _
    unfold Built
    rw [show j+1-j-1 = 0 by omega]
    exact ⟨.seed _⟩
  | succ k ih =>
    intro j valid
    let g := children p b k
    let t := layout p b k
    have scan (i n : ℕ) (last : i+n < t.count) :
        Built p (t.cut i) (t.cut (i+n+1)) (gather p b k (packet p b k) i n) := by
      induction n with
      | zero => exact ih i last
      | succ n prev =>
        rw [gather]
        have live : i+n+1 < t.count := by omega
        exact concatenate p b (k := k) (j := t.cut (i+n+1))
          (t.strict (by omega) live.le) (t.adjacent _ live)
          (by intro h; subst k; rfl) (prev (by omega)) (ih _ live)
    have ok := g.complete_row (j := j) valid
    have endpt : g.cut j + (g.cut (j+1)-g.cut j-1) + 1 = g.cut (j+1) := by omega
    change Built p (t.cut (g.cut j)) (t.cut (g.cut (j+1)))
      (gather p b k (packet p b k) (g.cut j) (g.cut (j+1)-g.cut j-1))
    have bound : g.cut (j+1) ≤ t.count := ok.2
    have done := scan (g.cut j) (g.cut (j+1)-g.cut j-1) (by omega)
    rw [endpt] at done
    exact done

def origin (height : ℕ) (prep : ScalarRebase.State p → ℂ) (live : 0 < p.last)
    (k : ℕ) (active : k < height) (nz : (packet p b (k+1) 0).stored.zCoeff ≠ 0) :
    GPU.EndToEnd.Origin (recipe p b height prep) live := by
  refine ⟨k,active,nz,?_⟩
  have pos : 0 < (layout p b (k+1)).count := by
    by_contra! h
    have e := (layout p b (k+1)).terminal
    rw [Nat.eq_zero_of_le_zero h,Partition.origin] at e
    omega
  have valid := assembled p b (k+1) 0 pos
  have eq : (layout p b (k+1)).cut 0 = 0 := Partition.origin _
  change Build (samples p 0) ((layout p b (k+1)).cut 1 - (layout p b (k+1)).cut 0 - 1)
    (packet p b (k+1) 0).stored
  rw [eq] at valid ⊢
  exact Classical.choice valid

end
end FractalSharkProofs.ReferenceOrbit.LAv3.Assembly
