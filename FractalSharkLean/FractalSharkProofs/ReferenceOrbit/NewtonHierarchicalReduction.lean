module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalDevice
public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalFitExecution
import Mathlib.Tactic.Ring

/-! The cooperative derivative fitter evaluates an ordered composition tree.
A block owns a sequence of jobs, with a grid barrier between tree levels.
This file connects the arithmetic of a Horner column to the common signed
reducer, proves the diagonal error recurrence, and separates the schedule
from the exact ordered substitution. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchical.Reduction
open HierarchicalReference.DeviceFit Device Majorant FitExecution Polynomial
noncomputable section

section Columns
set_option linter.concreteInstances false
variable [cfg : Layout]

def atPower (x : Digits) (p : ℤ) : ℤ :=
  if 0 ≤ p-x.low ∧ p-x.low < x.count then x.valueAt (p-x.low) else 0

/-- The pure parameter term of the right factor is copied into a
column without passing through a second multiply or conversion. -/
theorem read_column (x : Digits) (v : ℤ) (h : |v| ≤ 1) (p : ℤ) :
    column x (impulse v h) p = atPower x p * v := by
  unfold atPower
  split
  next yes =>
    have only : overlap x (impulse v h) (p-x.low) = {p-x.low} := by
      ext i
      simp [overlap,impulse]
      omega
    simp only [column,show (impulse v h).low = 0 from rfl,sub_zero,only,Finset.sum_singleton]
    rfl
  next no =>
    have none : overlap x (impulse v h) (p-x.low) = ∅ := by
      ext i
      simp [overlap,impulse]
      omega
    simp only [column,show (impulse v h).low = 0 from rfl,sub_zero,none,Finset.sum_empty, zero_mul]

def copied (x : Pair) : Columns := ⟨atPower x.re,atPower x.im⟩

theorem copied_exact (x : Pair) : (copied x).exact 2 x.value := by
  let one : Pair := ⟨impulse 1 (by decide),impulse 0 (by decide)⟩
  have v : one.value = 1 := by apply Complex.ext <;> simp [one, Pair.value, impulse_value]
  have h : x.product one = copied x := by
    unfold Pair.product copied
    congr 1 <;> funext p <;> simp [one, read_column]
  simpa only [h,v,mul_one] using x.exact one

/-- Each split into two nonconstant terms is used once. The extra
constant product is L[k,i] times the previous Horner constant. For
an absent pure b term set r to the zero pair. -/
theorem horner_column {k i : ℕ} (pos : 0 < k) (deg : k ≤ 7) (slot : i ≤ k)
    (mode : Shape k i) (r : Pair) (xs : List (Pair × Pair))
    (cost : xs.length ≤ decompositions k i + 1) (e : ℤ) (n : ℕ)
    (size : ‖accumulated r.value xs‖ ≤ (2:ℝ)^(e+1)) :
    let c := accumulate (copied r) xs
    let off := top e - (↑(n+1):ℤ)
    (∀ p, |c.re p| < limit ∧ |c.im p| < limit) ∧
    ‖accumulated r.value xs - c.digits off n‖ ≤ 8*base^off := by
  have cert := accumulate_exact (copied_exact r) xs
  have h := shape_budget pos deg slot mode
  have le : 2 + 2*xs.length ≤ productBudget := by omega
  exact ⟨fun p => ⟨cert.1.safe le p,cert.2.safe le p⟩,(Columns.fold cert le e n size).some.bound⟩

end Columns

/-- A Horner constant or a coefficient of b^k is extracted from one
already enclosed diagonal. No extra folding charge is needed here. -/
theorem selected {p q : Diagonal} {M E : ℝ} (mass : Paid q M) (err : Paid (p-q) E) (i : ℕ) :
    Paid (C (q.coeff i)) M ∧ Paid (C (p.coeff i) - C (q.coeff i)) E := by
  rw [← map_sub,← coeff_sub]
  exact ⟨(Paid.constant _).widen (mass.cell i),(Paid.constant _).widen (err.cell i)⟩

/-- The left input has no constant. Its partner may have a constant,
so the second subscript runs all the way down to zero. -/
def dot {α : Type} [CommSemiring α] (k : ℕ) (l r : ℕ → α) : α :=
  ∑ a ∈ Finset.range k, l (a+1) * r (k-(a+1))

variable {d k : ℕ} {L l R r : Table} {A B M E : Bound}

theorem dot_paid (lhs : Enclosed d L l A B) (lo : k ≤ d)
    (mass : ∀ b, b < k → Paid (r b) (M b))
    (err : ∀ b, b < k → Paid (R b - r b) (E b)) :
    Paid (dot k l r) (dot k A M) ∧
    Paid (dot k L R - dot k l r)
      (dot k (fun a => A a + B a) E + dot k B M) := by
  have pre (a : ℕ) (h : a ∈ Finset.range k) :=
    lhs.storedMass (a+1) (by omega) ((Finset.mem_range.mp h).trans_le lo)
  have dif (a : ℕ) (h : a ∈ Finset.range k) :=
    lhs.errorMass (a+1) (by omega) ((Finset.mem_range.mp h).trans_le lo)
  constructor
  · apply Paid.sum
    intro a ha
    have lt := Finset.mem_range.mp ha
    exact (pre a ha).mul (mass _ (by omega))
  · unfold dot
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Paid.sum
    intro a ha
    have lt := Finset.mem_range.mp ha
    have up : Paid (L (a+1)) (A (a+1)+B (a+1)) := by
      simpa only [add_sub_cancel] using (pre a ha).add (dif a ha)
    have c := (up.mul (err (k-(a+1)) (by omega))).add
      ((dif a ha).mul (mass (k-(a+1)) (by omega)))
    convert c using 1
    ring

theorem plan_diagonal (lhs : Enclosed d L l A B) (lo : k ≤ d)
    (mass : ∀ b, b < k → Paid (r b) (M b))
    (err : ∀ b, b < k → Paid (R b - r b) (E b))
    {b b' v : Diagonal} {m delta clip : ℝ}
    (add : Paid b' m) (addErr : Paid (b-b') delta)
    (fold : Paid (b' + dot k l r - v) clip) :
    Paid v (m + dot k A M + clip) ∧
    Paid (b + dot k L R - v)
      (delta + (dot k (fun a => A a + B a) E + dot k B M) + clip) := by
  obtain ⟨s,e⟩ := dot_paid lhs lo mass err
  constructor
  · have neg : Paid (C (-1:ℂ)) 1 := by simpa using Paid.constant (-1)
    have t := neg.mul fold
    rw [map_neg,map_one,neg_one_mul,neg_sub,one_mul] at t
    simpa only [add_sub_cancel] using (add.add s).add t
  · convert (addErr.add e).add fold using 1
    ring

/-- State zero has no positive diagonals. The implicit constant is
read at each stage from a different right coefficient. -/
structure Stage (L l : Table) (A B : Bound) (n : ℕ)
    (R r P p : Table) (M E m e : Bound) where
  constant : Paid (r 0) (M 0) ∧ Paid (R 0-r 0) (E 0)
  source : Table
  stored : Table
  size : Bound
  delta : Bound
  clip : Bound
  cell : ∀ k, 0 < k → k ≤ n+1 →
    Paid (stored k) (size k) ∧ Paid (source k - stored k) (delta k)
  ideal : ∀ k, 0 < k → k ≤ n+1 → P k = source k + dot k L R
  fold : ∀ k, 0 < k → k ≤ n+1 → Paid (stored k + dot k l r - p k) (clip k)
  mass : ∀ k, 0 < k → k ≤ n+1 → size k + dot k A M + clip k ≤ m k
  error : ∀ k, 0 < k → k ≤ n+1 →
    delta k + (dot k (fun a => A a+B a) E + dot k B M) + clip k ≤ e k

theorem stage {n : ℕ} (lhs : Enclosed d L l A B) (le : n < d)
    {P p : Table} {m e : Bound}
    (prev : Enclosed n R r M E) (s : Stage L l A B n R r P p M E m e) :
    Enclosed (n+1) P p m e := by
  have both (i : ℕ) (pos : 0 < i) (lt : i ≤ n+1) := by
    have right (j : ℕ) (hj : j < i) : Paid (r j) (M j) ∧ Paid (R j-r j) (E j) := by
      cases j with
      | zero => exact s.constant
      | succ j => exact ⟨prev.storedMass _ (by omega) (by omega), prev.errorMass _ (by omega) (by omega)⟩
    exact plan_diagonal lhs (lt.trans le) (fun j hj => (right j hj).1)
      (fun j hj => (right j hj).2) (s.cell i pos lt).1 (s.cell i pos lt).2 (s.fold i pos lt)
  constructor
  · intro i pos lt
    exact (both i pos lt).1.widen (s.mass i pos lt)
  · intro i pos lt
    rw [s.ideal _ pos lt]
    exact (both i pos lt).2.widen (s.error i pos lt)

theorem reduction (lhs : Enclosed d L l A B)
    (P p : ℕ → Table) (m e : ℕ → Bound)
    (steps : ∀ i, i < d → Stage L l A B i (P i) (p i) (P (i+1)) (p (i+1))
        (m i) (e i) (m (i+1)) (e (i+1))) :
    Enclosed d (P d) (p d) (m d) (e d) := by
  suffices ∀ n, n ≤ d → Enclosed n (P n) (p n) (m n) (e n) from this d le_rfl
  intro n
  induction n with
  | zero => intro; constructor <;> intros <;> omega
  | succ n ih =>
    intro lt
    exact stage lhs lt (ih (by omega)) (steps n lt)

/-- Cooperative launch limits physical blocks, but each strided
job has exactly one owner, even after the first wave. -/
theorem owner {resident job : ℕ} (h : 0 < resident) :
    job % resident < resident ∧ job = job % resident + resident * (job / resident) ∧
    ∀ b w, b < resident → job = b + resident*w → b = job % resident ∧ w = job/resident := by
  refine ⟨Nat.mod_lt _ h,(Nat.mod_add_div _ _).symm,?_⟩
  intro b w lt same
  rw [same, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt, Nat.add_mul_div_left _ _ h,
      Nat.div_eq_of_lt lt, zero_add]
  exact ⟨rfl,rfl⟩

-- A pair writes left in place. Its right slot is never written.
-- A phase is a publication of the previous phase's result. For each
-- disjoint group the result is independent of scheduling, even when
-- floating-point composition itself is neither commutative nor associative.
structure Job where
  left : ℕ
  right : ℕ

def apart (x y : Job) := x.left < x.right ∧ x.right < y.left ∧ y.left < y.right

variable {α : Type} (combine : α → α → α)

def publish (s : ℕ → α) (j : Job) (i : ℕ) :=
  if i = j.left then combine (s j.left) (s j.right) else s i

theorem commute {x y : Job} (h : apart x y) (s : ℕ → α) :
    publish combine (publish combine s x) y = publish combine (publish combine s y) x := by
  unfold apart at h
  funext i
  by_cases e : i = y.left
  · simp [publish,e,show y.left ≠ x.left by omega,show y.right ≠ x.left by omega]
  · simp [publish,e,show x.left ≠ y.left by omega,show x.right ≠ y.left by omega]

def separated (js : List Job) := js.Pairwise (fun x y => apart x y ∨ apart y x)

theorem phase {js ks : List Job} (perm : js.Perm ks) (safe : separated js) (s : ℕ → α) :
    js.foldl (publish combine) s = ks.foldl (publish combine) s := by
  induction perm generalizing s with
  | nil => rfl
  | cons x _ ih =>
    simp only [List.foldl_cons]
    exact ih (List.pairwise_cons.mp safe).2 _
  | swap x y js =>
    have h := (List.pairwise_cons.mp safe).1 x (by simp)
    simp only [List.foldl_cons]
    rcases h with h|h
    · rw [commute combine h]
    · rw [commute combine h]
  | trans p _ ih ik =>
    apply (ih safe s).trans
    exact ik ((p.pairwise_iff (fun h => Or.symm h)).mp safe) s

/-- The grid barrier is *outside* the job loop. A block with no job
on the current level still executes exactly the same barrier sequence. -/
inductive Event where
  | barrier (i : ℕ)
  | work (j : ℕ)

def schedule (b resident : ℕ) : List (ℕ × ℕ) → List Event
  | [] => []
  | (i,count)::rest =>
    Event.barrier i :: (((List.range count).filter (fun j => j % resident = b)).map Event.work ++
      schedule b resident rest)

def barrier : Event → Option ℕ
  | .barrier i => some i
  | .work _ => none

theorem uniform (b resident : ℕ) (rounds : List (ℕ × ℕ)) :
    (schedule b resident rounds).filterMap barrier = rounds.map Prod.fst := by
  have silent (jobs : List ℕ) : (jobs.map Event.work).filterMap barrier = [] := by
    induction jobs <;> simp_all [barrier]
  induction rounds with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨i,n⟩ := x
    rw [schedule,List.filterMap_cons,List.filterMap_append,silent,ih]
    rfl

-- The CPU decodes only surviving intervals. It reads both endpoints
-- before moving the result from its left slot to the next packed slot.
-- The unspecified value left by a move is modeled explicitly. The
-- decoder also has immutable access to its grids, bounds and digits.
def gather (first last : ℕ → ℕ) (decode : ℕ → α → α → α)
    (vacant : α) (source : ℕ → α) : ℕ → ℕ → α
  | 0 => source
  | n+1 =>
    let prev := gather first last decode vacant source n
    fun i => if i = n then decode n (prev (first n)) (prev (last n))
             else if i = first n then vacant else prev i

private theorem untouched (first last : ℕ → ℕ) (decode : ℕ → α → α → α)
    (vacant : α) (source : ℕ → α) (n i : ℕ)
    (later : n ≤ i) (after : ∀ j < n, first j < i) :
    gather first last decode vacant source n i = source i := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h := after n (Nat.lt_succ_self n)
    simp only [gather, ite_eq_right (by omega : i ≠ n), ite_eq_right (by omega : i ≠ first n)]
    exact ih (by omega) (fun j hj => after j (by omega))

/-- In-place compaction of disjoint intervals in increasing order
is equivalent to decoding from immutable leaves. A singleton can
read and write the same slot. No associativity of rounded joins is used. -/
theorem gather_eq (first last : ℕ → ℕ) (decode : ℕ → α → α → α)
    (vacant : α) (source : ℕ → α) (n : ℕ)
    (valid : ∀ j < n, first j ≤ last j)
    (ordered : ∀ j k, j < k → k < n → last j < first k) :
    ∀ i < n, gather first last decode vacant source n i =
      decode i (source (first i)) (source (last i)) := by
  have pos : ∀ i < n, i ≤ first i := by
    intro i
    induction i with
    | zero => exact fun _ => Nat.zero_le _
    | succ i ih =>
      intro hi
      exact Nat.succ_le_of_lt (lt_of_le_of_lt
        ((ih (by omega)).trans (valid i (by omega))) (ordered i (i+1) (by omega) hi))
  induction n with
  | zero => simp
  | succ n ih =>
    intro i hi
    have h := pos n (by omega)
    have after : ∀ j < n, first j < first n :=
      fun j hj => lt_of_le_of_lt (valid j (by omega)) (ordered j n hj (by omega))
    by_cases eq : i = n
    · subst i
      have hn := valid n (by omega)
      simp only [gather, ite_eq_left (rfl : n = n)]
      rw [untouched _ _ _ _ _ n (first n) h after,
        untouched _ _ _ _ _ n (last n) (h.trans hn)
          (fun j hj => lt_of_lt_of_le (after j hj) hn)]
    · simp only [gather, ite_eq_right eq, ite_eq_right (by omega : i ≠ first n)]
      exact ih (fun j hj => valid j (by omega))
        (fun j k hj hk => ordered j k hj (by omega))
        (fun j hj => pos j (by omega)) i (by omega)

open NewtonHierarchicalPieces NewtonHierarchicalPolynomial

def clear (cuts : Set ℕ) (s n : ℕ) : Prop :=
  ∀ i ∈ cuts, i ≤ s ∨ s+n ≤ i

/-- Requested prefix lengths are expressed here in coefficient rows
(length minus one). A disabled pair carries its earlier root to the
next level. A permitted pair preserves every cut and the ordered map. -/
theorem protected_join {a : ℂ} {s j u : ℕ} {p q : List Term} {cuts : Set ℕ}
    (left : Pieces a d s j p) (right : Pieces a d (s+j) u q)
    (hl : clear cuts s j) (hr : clear cuts (s+j) u) (allowed : s+j ∉ cuts) :
    clear cuts s (j+u) ∧ Model a d s (j+u) (substitute d p q) := by
  refine ⟨?_, left.model.join right.model⟩
  intro i hi
  have l := hl i hi
  have r := hr i hi
  have ne : i ≠ s+j := fun h => allowed (h ▸ hi)
  omega

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHierarchicalTransport

/-- A full grid bounds every coefficient on the diagonal by E. The CPU
reader assigns this bound to each slot separately. The actual sensitivity
of its value, first derivative and curvature is measured by the jet norm,
with the same scaling as the displacement at evaluation. -/
def errorTerm (δ : Table) (k i : ℕ) : Term := ⟨i,k-i,(δ k).coeff i⟩

theorem norm_sum {r : ℝ} (hr : 0 ≤ r) (n : ℕ) (f : ℕ → Jet) (g : ℕ → ℝ)
    (le : ∀ i, i < n → size r (f i) ≤ g i) :
    size r (∑ i ∈ Finset.range n, f i) ≤ ∑ i ∈ Finset.range n, g i := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ,Finset.sum_range_succ]
    exact (triangle hr _ _).trans (add_le_add
      (ih (fun i hi => le i (by omega))) (le n (by omega)))

def charge (E : Bound) (k : ℕ) := E k * (2:ℝ)^k.log2.succ

theorem diagonal {r R : ℝ} (hr : 0 ≤ r) (hR : 0 ≤ R) {t b : Jet}
    (ht : size r t ≤ R) (hb : size r b ≤ R) {δ : Table}
    (enclosed : Paid (δ k) (E k)) (lo : 1 ≤ k) (hi : k ≤ 7) :
    size r (∑ i ∈ Finset.range (k+1), (errorTerm δ k i).eval t b) ≤ charge E k * R^k := by
  have unit (i : ℕ) (h : i < k+1) :
      size r ((errorTerm δ k i).eval t b) ≤ E k * R^k := by
    have bound := monomial hr hR (by norm_num : (0:ℝ) ≤ 1)
      (by simpa using ht : size r t ≤ R*1) (by simpa using hb : size r b ≤ R*1)
      (errorTerm δ k i)
    have deg : (errorTerm δ k i).degree = k := by simp [Term.degree,errorTerm]; omega
    rw [one_pow,mul_one,Term.mass,deg] at bound
    exact bound.trans (mul_le_mul_of_nonneg_right (enclosed.cell i) (pow_nonneg hR k))
  apply (norm_sum hr _ _ (fun _ => E k * R^k) unit).trans
  rw [Finset.sum_const,nsmul_eq_mul,← mul_assoc,mul_comm _ (E k)]
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
    (by exact_mod_cast (slots k lo hi).1) enclosed.nonneg) (pow_nonneg hR _)

/-- The host processes the highest degree first, adding one envelope
and rescaling once per iteration. No multiplication of binary exponents
by the degree is necessary. -/
def roll (R : ℝ) (f : Bound) : ℕ → ℝ
  | 0 => 0
  | n+1 => (roll R (fun k => f (k+1)) n + f 1)*R

theorem roll_sum (R : ℝ) (f : Bound) (n : ℕ) :
    roll R f n = ∑ i ∈ Finset.range n, f (i+1)*R^(i+1) := by
  induction n generalizing f with
  | zero => simp [roll]
  | succ n ih =>
    rw [roll,ih,Finset.sum_range_succ',add_mul,Finset.sum_mul]
    simp [pow_succ,mul_assoc]

/-- The screening budget bounds the perturbation of the retained
mixed triangle in its local bidisk. Later blocks can amplify this
error. It cannot replace the endpoint test or the independent scan. -/
theorem useful_merge {r R budget : ℝ} (hr : 0 ≤ r) (hR : 0 ≤ R) {t b : Jet}
    (ht : size r t ≤ R) (hb : size r b ≤ R) {δ : Table}
    (enclosed : ∀ k, 1 ≤ k → k ≤ d → Paid (δ k) (E k)) (cap : d ≤ 7)
    (passed : roll R (charge E) d < budget) :
    size r (∑ j ∈ Finset.range d, ∑ i ∈ Finset.range (j+2),
      (errorTerm δ (j+1) i).eval t b) < budget := by
  rw [roll_sum] at passed
  apply lt_of_le_of_lt _ passed
  apply norm_sum hr
  intro j hj
  exact diagonal hr hR ht hb (enclosed _ (by omega) hj) (by omega) (by omega)

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchical.Reduction
