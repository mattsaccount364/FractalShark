module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPublication
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Bounded retries, work accounting and the per-level observation limit.
All costs here are counts or supplied weights, never timing estimates. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalWork
noncomputable section

open FeatureEndpoint NewtonHierarchicalPath NewtonHierarchicalTransport NewtonHierarchicalPublication

/-- A suffix retains one bit of information: can this parameter
still qualify for a fresh family? Rebuilding sets the full target
and clears the use of a prior parameter. -/
inductive Phase where
  | mapped
  | suffix (mayBuild : Bool)
  | rebuilt
  | ordinary
  | validation
  | complete

def Phase.fuel : Phase → ℕ
  | .mapped => 6
  | .suffix true => 5
  | .rebuilt => 4
  | .suffix false => 3
  | .ordinary => 2
  | .validation => 1
  | .complete => 0

/-- The counter is the number of corrections remaining. A guarded
pass which corrects the coordinate has to scan again. -/
inductive Edge : ℕ → Phase → ℕ → Phase → Prop where
  | restore (n : ℕ) (b : Bool) : Edge n .mapped n (.suffix b)
  | restoreFresh (n : ℕ) : Edge n .rebuilt n (.suffix false)
  | rebuild (n : ℕ) : Edge n .mapped n .rebuilt
  | rebuildAfter (n : ℕ) : Edge n (.suffix true) n .rebuilt
  | fallback {p : Phase} (n : ℕ) (eligible : 2 < p.fuel) : Edge n p n .ordinary
  | check {p : Phase} (n : ℕ) (eligible : 1 < p.fuel) : Edge n p n .validation
  | correct {p : Phase} (n : ℕ) (eligible : 1 < p.fuel) : Edge (n+1) p n .mapped
  | checkCorrection {p : Phase} (n : ℕ) (active : 0 < p.fuel) : Edge (n+1) p n .validation
  | publish (n : ℕ) : Edge n .validation n .complete

def budget (n : ℕ) (p : Phase) := 6*n + p.fuel

theorem decreases {n m : ℕ} {p q : Phase} (h : Edge n p m q) :
    budget m q < budget n p := by
  unfold budget
  cases h with
  | restore _ b => cases b <;> simp [Phase.fuel]
  | restoreFresh | rebuild | rebuildAfter | publish => simp [Phase.fuel]
  | fallback _ h | check _ h | correct _ h | checkCorrection _ h =>
    simp only [Phase.fuel] at h ⊢; omega

inductive Chain : ℕ → Phase → ℕ → Phase → ℕ → Prop where
  | stop (n : ℕ) (p : Phase) : Chain n p n p 0
  | next {m n j len : ℕ} {p q r : Phase} :
    Edge m p n q → Chain n q j r len → Chain m p j r (len+1)

/-- One uninterrupted invocation. Cancellation and another invocation
are not edges of this graph. -/
theorem attempts {n m len : ℕ} {p q : Phase} (h : Chain n p m q len) :
    len + budget m q ≤ budget n p := by
  induction h with
  | stop => simp
  | next e _ ih => have step := decreases e; omega

theorem bounded {m len : ℕ} {q : Phase} (h : Chain 32 .mapped m q len) : len ≤ 198 := by
  have b := attempts h
  rw [show budget 32 .mapped = 198 from rfl] at b
  omega

theorem publication_gate {n m : ℕ} {p : Phase} (h : Edge n p m .complete) :
    p = .validation ∧ n = m := by cases h; exact ⟨rfl,rfl⟩

/-- A pass with a retained path and all discarded ordinary updates.
The counter for physically re-traversed indices is different: it
also counts ordinary updates that replace an abandoned jump. -/
structure Pass (p : ℕ) where
  c : ℂ
  x : Jet
  e : Radii
  start : ℕ
  direct : ℕ
  skipped : ℕ
  discarded : ℕ
  path : Path c start p direct skipped x e

def Pass.executed {p : ℕ} (w : Pass p) := w.direct + w.discarded

variable {p : ℕ}

theorem accounting (passes : List (Pass p)) :
    (passes.map Pass.executed).sum + (passes.map Pass.skipped).sum +
      (passes.map Pass.start).sum =
    passes.length*p + (passes.map Pass.discarded).sum := by
  induction passes with
  | nil => simp
  | cons h t ih =>
    simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul,Pass.executed]
    have path := h.path.account
    omega

/-- A full ordinary validation scan contributes p updates. A resumed
validation pays only its suffix. The same charge is included on both
sides when comparing against the same policy with skipping disabled. -/
theorem scans {g : Guard} {c : ℂ} {bits : ℕ} (s : Scan g c bits p)
    (bounds : Local g c p) :
    (s.start + (p-s.start) = p) ∧
    Path c 0 p p 0 (g.atIndex c p) (bounds.errors p) :=
  ⟨Nat.add_sub_of_le s.index,bounds.path le_rfl⟩

theorem break_even (passes : List (Pass p)) (work validation extras : ℕ) :
    ((passes.map Pass.executed).sum * work + validation + extras <
     (passes.length*p-(passes.map Pass.start).sum) * work + validation) ↔
    ((passes.map Pass.discarded).sum * work + extras <
     (passes.map Pass.skipped).sum * work) := by
  have fit : (passes.map Pass.start).sum ≤ passes.length*p := by
    induction passes with
    | nil => simp
    | cons h t ih =>
      simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul]
      have good := h.path.account
      omega
  have account := congrArg (· * work) (accounting passes)
  simp only [Nat.add_mul] at account
  rw [Nat.sub_mul]
  have mono := Nat.mul_le_mul_right work fit
  omega


/-- The comparison replays each pass from the same starting index.
Use a different shadow ordinary price for each pass. Record real mixed
widths by their *total* cost on the retained and discarded ordinary
spans. Include the coverage checks in extras and any actual scan in
finalCost. A full scan on the other side need not cancel. -/
theorem measured_break_even (passes : List (Pass p))
    (price : Pass p → ℕ) (discarded retained extras finalCost baselineCost : ℕ) :
    (retained + discarded + extras + finalCost <
      (passes.map (fun w => (p-w.start)*price w)).sum + baselineCost) ↔
    (retained + discarded + extras + finalCost <
      (passes.map (fun w => w.direct*price w)).sum +
      (passes.map (fun w => w.skipped*price w)).sum + baselineCost) := by
  have partition :
      (passes.map (fun w => (p-w.start)*price w)).sum =
      (passes.map (fun w => w.direct*price w)).sum +
      (passes.map (fun w => w.skipped*price w)).sum := by
    induction passes with
    | nil => simp
    | cons w ws ih =>
      have row := w.path.account
      have count : p - w.start = w.direct + w.skipped := by omega
      simp only [List.map_cons,List.sum_cons,count,ih,Nat.add_mul]
      omega
  rw [partition]

/-- At equal retained prices a proof paying for all previous rows can
save the entire final scan even on a trajectory with no reusable block.
Any cost for producing that evidence still belongs on the left. -/
theorem bounded_break_even (passes : List (Pass p))
    (price : Pass p → ℕ) (discarded extras scan : ℕ) :
    ((passes.map (fun w => w.direct*price w)).sum + discarded + extras <
      (passes.map (fun w => (p-w.start)*price w)).sum + scan) ↔
    (discarded + extras < (passes.map (fun w => w.skipped*price w)).sum + scan) := by
  have cmp := measured_break_even passes price discarded
    (passes.map (fun w => w.direct*price w)).sum extras 0 scan
  omega

/-- At most eight scheduled pairs per active length, including
requests whose endpoint is skipped. The exact zero is shared. -/
theorem archive (requests : List ℕ) (limit : ∀ n ∈ requests, n ≤ 8) :
    1+2*requests.sum ≤ 1+16*requests.length := by
  induction requests with
  | nil => simp
  | cons h t ih =>
    have head := limit h List.mem_cons_self
    have tail := ih fun n hn => limit n (List.mem_cons_of_mem _ hn)
    rw [List.sum_cons,List.length_cons]
    omega

/-- Count the scalar complex products in one training iteration of
the C++ triangle. For each output (k,i), a+b=k with a≤b. Terms of the
same degree are evaluated once per unordered pair. -/
def crossProducts (k i : ℕ) : ℕ :=
  ((List.range (k/2)).map fun a₀ =>
    let a := a₀+1
    let b := k-a
    let hi := min a (if a=b then i/2 else i)
    (hi+1)-(i-b)).sum

def trainProducts (axis : Bool) (degree : ℕ) : ℕ :=
  1 + ((List.range degree).map fun k₀ =>
    let k := k₀+1
    if axis then 1+crossProducts k k
    else ((List.range (k+1)).map fun i => 1+crossProducts k i).sum).sum

theorem cheaper {d : ℕ} (lo : 1 ≤ d) (hi : d ≤ 7) :
    trainProducts true d < trainProducts false d := by
  have cases : d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 := by omega
  rcases cases with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> decide

/-- Gauss multiplication uses three real products. A square uses
two. There is one base square and one square per coefficient of
degree a when 2*a is retained by the two-variable triangle. -/
def rowPrice (d : ℕ) : ℕ :=
  3 * trainProducts false d - (1 + ((List.range (d/2)).map fun i => i+2).sum)

theorem row_prices : [2,3,4,5,6,7].map rowPrice = [24,54,108,192,320,500] := by decide

/-- One job sums all contributions at t^i b^(k-i). Remove the two
constant-factor splits, pair symmetric terms, and charge a square for
the possible unpaired middle product. The leading three multiply by 2Z. -/
def jobPrice (k i : ℕ) : ℕ :=
  let pairs := (i+1)*(k-i+1)-2
  3 + 3*(pairs/2) + 2*(pairs%2)

theorem job_prices {d : ℕ} (lo : 1 ≤ d) (hi : d ≤ 7) :
    2 + ((List.range d).map fun k =>
      ((List.range (k+2)).map (jobPrice (k+1))).sum).sum = rowPrice d ∧
    2 + ((List.range d).map fun k => jobPrice (k+1) (k+1)).sum =
      3*trainProducts true d - (1+d/2) := by
  have cases : d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 := by omega
  rcases cases with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> decide

/-- Initial charges include the scalar Z update on the caller. Each
coefficient job goes to a least-loaded lane. B bounds the largest
single weight, including the initial charge. Weights can include the
square of the actual working limb count as in AssignJobs. -/
inductive Assigned {n : ℕ} (B : ℕ) : (Fin n → ℕ) → Prop where
  | start (load : Fin n → ℕ) (small : ∀ i, load i ≤ B) : Assigned B load
  | add {load : Fin n → ℕ} (prev : Assigned B load) (j : Fin n)
      (least : ∀ i, load j ≤ load i) (price : ℕ) (small : price ≤ B) :
      Assigned B (fun i => if i = j then load i + price else load i)

theorem Assigned.gap {n B : ℕ} {load : Fin n → ℕ} (h : Assigned B load) :
    ∀ i j, load i ≤ load j + B := by
  induction h with
  | start load small => exact fun i j => (small i).trans (Nat.le_add_left _ _)
  | add prev k least price small ih =>
    intro i j
    specialize ih i j
    specialize least j
    dsimp only
    split <;> split <;> subst_vars <;> omega

/-- The heaviest lane exceeds the average by at most (n-1)/n times
the largest job. This measures assigned work, excluding synchronization. -/
theorem Assigned.peak {n B : ℕ} {load : Fin n → ℕ} (h : Assigned B load) (i : Fin n) :
    n * load i ≤ (∑ j, load j) + (n-1)*B := by
  have mem := Finset.mem_univ i
  have other := Finset.sum_le_sum (s := Finset.univ.erase i) (fun j _ => h.gap i j)
  simp only [Finset.sum_const, Finset.sum_add_distrib, Finset.card_erase_of_mem mem,
    Finset.card_univ, Fintype.card_fin, smul_eq_mul] at other
  have positive := i.isLt
  calc
    n * load i = (n-1) * load i + load i := by
      rw [← Nat.succ_mul, show (n-1).succ = n by omega]
    _ ≤ _ := by
      have total := Finset.sum_erase_add Finset.univ load mem
      omega

/-- The runtime compares quotients before multiplying the two small
remainders. The products in this specification are unbounded integers. -/
def fitsWork (n price left credit : ℕ) : Prop :=
  n / credit < left / price ∨
    n / credit = left / price ∧ (n % credit) * price ≤ (left % price) * credit

private theorem earlier {x y a b : ℕ} (ha : 0 < a) (hb : 0 < b)
    (h : x / a < y / b) : x * b < y * a := by
  have below : x < (x / a + 1) * a := by
    have div := Nat.mod_add_div x a
    have rem := Nat.mod_lt x ha
    rw [Nat.add_mul,Nat.one_mul,Nat.mul_comm (x / a) a]
    omega
  calc
    _ < (x / a + 1) * a * b := Nat.mul_lt_mul_of_pos_right below hb
    _ ≤ (y / b) * a * b :=
      Nat.mul_le_mul_right b (Nat.mul_le_mul_right a (Nat.succ_le_of_lt h))
    _ = (y / b) * b * a := by ring
    _ ≤ y * a := Nat.mul_le_mul_right a (Nat.div_mul_le_self y b)

theorem fitsWork_iff {n price left credit : ℕ} (hp : 0 < price) (hc : 0 < credit) :
    fitsWork n price left credit ↔ n * price ≤ left * credit := by
  unfold fitsWork
  rcases lt_trichotomy (n / credit) (left / price) with h | h | h
  · exact iff_of_true (.inl h) (earlier hc hp h).le
  · have first := congrArg (· * price) (Nat.mod_add_div n credit)
    have second := congrArg (· * credit) (Nat.mod_add_div left price)
    simp only [Nat.add_mul,h] at first second
    rw [show credit * (left / price) * price = price * (left / price) * credit by ring] at first
    omega
  · have more := earlier hp hc h
    omega

/-- If both estimates are realized, one longer fit with the extra
diagonal costs no more real MPIR products than separate long and
short passes. The calculation does not predict their wall time. -/
theorem promotion {n m low high : ℕ} (growth : low < high)
    (allowed : fitsWork n (high-low) m high) :
    n*high ≤ n*low + m*high := by
  have h := (fitsWork_iff (Nat.sub_pos_of_lt growth) (by omega)).mp allowed
  rw [Nat.mul_sub] at h
  omega

/-- When a parent is already needed at a given order, every nonempty
avoided independent training pass at that order is a strict saving. -/
theorem shared_saves {m cost : ℕ} (n : ℕ) (hm : 0 < m) (hc : 0 < cost) :
    n * cost < n * cost + m * cost :=
  Nat.lt_add_of_pos_right (Nat.mul_pos hm hc)

/-- Even when the current suffix never pays for a fit, cumulative
demand at one fixed length cannot keep the cost gate closed forever. -/
theorem demand {d m hits : ℕ} (lo : 2 ≤ d) (hi : d ≤ 7) (many : 72 ≤ hits) :
    fitsWork (m-1) (rowPrice d) m (7*hits) := by
  have price : 0 < rowPrice d ∧ rowPrice d ≤ 500 := by
    have cases : d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 := by omega
    rcases cases with rfl | rfl | rfl | rfl | rfl | rfl <;> decide
  rw [fitsWork_iff price.1 (by omega)]
  exact Nat.mul_le_mul (Nat.sub_le _ _) (price.2.trans (by omega))

/-- Each half-family keeps at most one length in each binary interval. The
head is the longest active length. The next interval may be missing. -/
inductive Levels : ℕ → List ℕ → Prop where
  | nil (cap : ℕ) : Levels cap []
  | cons {cap low l : ℕ} {ls : List ℕ}
      (fits : 2*low ≤ cap) (lo : low ≤ l) (hi : l < 2*low)
      (rest : Levels low ls) : Levels cap (l::ls)

theorem Levels.sum {cap : ℕ} {ls : List ℕ} (h : Levels cap ls) :
    ls.sum ≤ 2*cap := by
  induction h with
  | nil => simp
  | cons fit lo hi _ ih => rw [List.sum_cons]; omega

/-- Charging every length once costs at most 3/2 of the period. There
is no factor proportional to the number of nested return levels. -/
theorem Levels.total {cap : ℕ} {ls : List ℕ} (h : Levels cap ls)
    (within : ∀ j ∈ ls, j ≤ p/2) : 2*ls.sum ≤ 3*p := by
  cases h with
  | nil => simp
  | @cons cap low l ls fit lo hi rest =>
    have head := within l List.mem_cons_self
    have bound := rest.sum
    rw [List.sum_cons]; omega

/-- Each attempted degree updates the per-axis high water mark before
training. A failed fit cannot keep launching that same degree. -/
structure Fits where
  entrance : List ℕ
  both : List ℕ
  once : entrance.Sublist [1,2,3,4,5,6,7]
  reusable : both.Sublist [2,3,4,5,6,7]

def Fits.products (w : Fits) : ℕ :=
  (w.entrance.map (trainProducts true)).sum + (w.both.map (trainProducts false)).sum

theorem sub_cost {as bs : List ℕ} (f : ℕ → ℕ) (h : as.Sublist bs) :
    (as.map f).sum ≤ (bs.map f).sum := by
  induction h with
  | slnil => simp
  | cons _ _ ih => rw [List.map_cons,List.sum_cons]; omega
  | cons_cons _ _ ih => simp only [List.map_cons,List.sum_cons]; omega

theorem Fits.limit (w : Fits) : w.products ≤ 481 := by
  exact (Nat.add_le_add (sub_cost (trainProducts true) w.once)
    (sub_cost (trainProducts false) w.reusable)).trans (by decide)

/-- Unpromoted fits, including failed attempts and retraining at every
allowed degree. A fresh family pays separately. -/
theorem Levels.training {cap : ℕ} {ls : List ℕ} (h : Levels cap ls)
    (within : ∀ j ∈ ls, j ≤ p/2) (w : ℕ → Fits) :
    2*(ls.map (fun j => (j-1)*(w j).products)).sum ≤ 1443*p := by
  have bound (xs : List ℕ) :
      (xs.map (fun j => (j-1)*(w j).products)).sum ≤ 481*xs.sum := by
    induction xs with
    | nil => simp
    | cons l xs ih =>
      rw [List.map_cons,List.sum_cons,List.sum_cons,Nat.mul_add]
      exact Nat.add_le_add ((Nat.mul_le_mul (Nat.sub_le l 1) (w l).limit).trans_eq (Nat.mul_comm _ _)) ih
  have total := h.total within
  have cheap := bound ls
  omega

/-- Forecasting can promote even an entrance-only fit through the
degree cap. Count the entire triangle on each admitted request, even
if prefix sharing or an earlier fit actually supplies some rows. The
additional cost of a failed piece attempt is charged separately. -/
def Fits.worst (w : Fits) : ℕ :=
  (w.entrance.map fun _ => trainProducts true 7).sum +
    (w.both.map fun _ => trainProducts false 7).sum

theorem promoted_rows (axis : Bool) (requested actual : List ℕ)
    (count : actual.length ≤ requested.length) (legal : ∀ d ∈ actual, 1 ≤ d ∧ d ≤ 7) :
    (actual.map (trainProducts axis)).sum ≤
      (requested.map fun _ => trainProducts axis 7).sum := by
  induction requested generalizing actual with
  | nil =>
    have : actual = [] := by simpa using count
    simp [this]
  | cons _ requests ih =>
    cases actual with
    | nil => simp
    | cons d ds =>
      have cap : trainProducts axis d ≤ trainProducts axis 7 := by
        have h := legal d List.mem_cons_self
        have c : d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 := by omega
        rcases c with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> cases axis <;> decide
      rw [List.map_cons,List.sum_cons,List.map_cons,List.sum_cons]
      exact Nat.add_le_add cap (ih ds (by simpa using count)
        (fun i hi => legal i (List.mem_cons_of_mem _ hi)))

theorem Fits.promoted_limit (w : Fits) : w.worst ≤ 1160 := by
  exact (Nat.add_le_add (sub_cost (fun _ => trainProducts true 7) w.once)
    (sub_cost (fun _ => trainProducts false 7) w.reusable)).trans (by decide)

theorem Fits.promoted (w : Fits) (entrance mixed : List ℕ)
    (n : entrance.length ≤ w.entrance.length) (m : mixed.length ≤ w.both.length)
    (e : ∀ d ∈ entrance, 1 ≤ d ∧ d ≤ 7) (b : ∀ d ∈ mixed, 1 ≤ d ∧ d ≤ 7) :
    (entrance.map (trainProducts true)).sum + (mixed.map (trainProducts false)).sum ≤ 1160 :=
  (Nat.add_le_add (promoted_rows true _ _ n e) (promoted_rows false _ _ m b)).trans w.promoted_limit

theorem Levels.promoted_training {cap : ℕ} {ls : List ℕ} (h : Levels cap ls)
    (within : ∀ j ∈ ls, j ≤ p/2) (w : ℕ → Fits) :
    2*(ls.map (fun j => (j-1)*(w j).worst)).sum ≤ 3480*p := by
  have bound (xs : List ℕ) :
      (xs.map (fun j => (j-1)*(w j).worst)).sum ≤ 1160*xs.sum := by
    induction xs with
    | nil => simp
    | cons l xs ih =>
      rw [List.map_cons,List.sum_cons,List.sum_cons,Nat.mul_add]
      exact Nat.add_le_add
        ((Nat.mul_le_mul (Nat.sub_le l 1) (w l).promoted_limit).trans_eq (Nat.mul_comm _ _)) ih
  have total := h.total within
  have cost := bound ls
  omega

/-- The two halves of each binary bin are independent subsequences. The
old single-bin argument applies to each. A missing bin costs nothing. -/
structure Families (cap p : ℕ) where
  lower : List ℕ
  upper : List ℕ
  lowerGeometric : Levels cap lower
  upperGeometric : Levels cap upper
  lowerLimit : ∀ n ∈ lower, n ≤ p/2
  upperLimit : ∀ n ∈ upper, n ≤ p/2

theorem Families.total {cap : ℕ} (h : Families cap p) :
    h.lower.sum + h.upper.sum ≤ 3*p := by
  have f := h.lowerGeometric.total h.lowerLimit
  have g := h.upperGeometric.total h.upperLimit
  omega


/-- The production slot number. Discovery is restricted to positive
lengths, and reads the bit immediately below the leading one. -/
def returnSlot (n : ℕ) : ℕ :=
  2*n.log2 + (if n.log2 = 0 then 0 else (n >>> (n.log2-1)) &&& 1)

/-- Reserve twice the total length of all slots with index below i.
In the interval starting at B = 2^k the lower half contributes at most
3B and the upper half 4B to this doubled count. -/
def capacity (i : ℕ) := (if i % 2 = 0 then 7 else 10) * 2^(i/2)

theorem capacity_even (k : ℕ) : capacity (2*k) = 7 * 2^k := by
  simp [capacity]

theorem capacity_odd (k : ℕ) : capacity (2*k+1) = 10 * 2^k := by
  unfold capacity
  rw [show (2*k+1)%2 = 1 by omega, show (2*k+1)/2 = k by omega]
  rfl

theorem capacity_mono {x y : ℕ} (le : x ≤ y) : capacity x ≤ capacity y := by
  induction y, le using Nat.le_induction with
  | base => rfl
  | succ y _ ih =>
    apply ih.trans
    obtain ⟨k, rfl | rfl⟩ : ∃ k, y = 2*k ∨ y = 2*k+1 := ⟨y/2, by omega⟩
    · rw [capacity_even,capacity_odd]; omega
    · rw [capacity_odd,show 2*k+1+1 = 2*(k+1) by omega,capacity_even,pow_succ]; omega

/-- Reading a slot pays for its actual length. The second inequality
also bounds *all* the smaller slots relative to this length. -/
theorem slot_price {n : ℕ} (pos : 0 < n) :
    2*n + capacity (returnSlot n) ≤ capacity (returnSlot n+1) ∧
    capacity (returnSlot n) ≤ 7*n := by
  have lo := Nat.log2_self_le pos.ne'
  have hi := Nat.lt_log2_self (n := n)
  by_cases h : n.log2 = 0
  · rw [h] at hi
    have : n = 1 := by norm_num at hi; omega
    subst n
    decide
  have bit : n.log2 = (n.log2-1)+1 := by omega
  have base : 2^n.log2 = 2^(n.log2-1)*2 := by
    conv => lhs; rw [bit,pow_succ]
  rw [pow_succ] at hi
  let d := 2^(n.log2-1)
  have den : 0 < d := by unfold d; positivity
  change 2^n.log2 = d * 2 at base
  have low : 2 ≤ n/d := (Nat.le_div_iff_mul_le den).mpr (by omega)
  have high : n/d < 4 := (Nat.div_lt_iff_lt_mul den).mpr (by omega)
  unfold returnSlot
  rw [ite_eq_right h,Nat.and_one_is_mod,Nat.shiftRight_eq_div_pow]
  rcases (show n/d = 2 ∨ n/d = 3 by omega) with l | r
  · have small := (Nat.div_lt_iff_lt_mul den).mp (show n/d < 3 by omega)
    rw [l, show 2%2=0 by decide,Nat.add_zero,capacity_even,capacity_odd]
    omega
  · have large := (Nat.le_div_iff_mul_le den).mp (show 3 ≤ n/d by omega)
    rw [r,show 3%2=1 by decide,capacity_odd,show 2*n.log2+1+1 = 2*(n.log2+1) by omega,
      capacity_even,pow_succ]
    omega

/-- Nonempty entries of the finite level array, read in descending
slot order. Any number of entries can be missing. -/
inductive Packed : ℕ → List ℕ → Prop
  | empty {limit : ℕ} : Packed limit []
  | entry {limit n : ℕ} {rest : List ℕ} (pos : 0 < n) (slot : returnSlot n < limit)
      (smaller : Packed (returnSlot n) rest) : Packed limit (n::rest)

theorem Packed.before {limit : ℕ} {lengths : List ℕ} (sorted : Packed limit lengths) :
    2*lengths.sum ≤ capacity limit := by
  induction sorted with
  | empty => simp
  | entry pos slot _ ih =>
    rw [List.sum_cons]
    have available := (slot_price pos).1.trans (capacity_mono slot)
    omega

/-- Even if all shorter slots are filled and the longest return is
exactly half a period, one fit at every live length visits at most
9p/4 rows. Applies separately to discarded and replacement entries.
Counting every degree or every fresh family requires separate charges. -/
theorem Packed.total {limit : ℕ} {lengths : List ℕ} (sorted : Packed limit lengths)
    (within : ∀ n ∈ lengths, n ≤ p/2) : 4*lengths.sum ≤ 9*p := by
  cases sorted with
  | empty => simp
  | entry pos _ smaller =>
    have head := within _ List.mem_cons_self
    have tail := smaller.before.trans (slot_price pos).2
    rw [List.sum_cons]
    omega

/-- Replay a deferred validation summary once, on the first qualifying
jump. Only that subset of levels pays for its mass recurrence again.
The comparison cancels the original mass and sensitivity work. A level
that is never used saves the entire summary, while a used one pays for
the replay but builds exactly one summary either way. -/
theorem deferred_summary (used unused replay summary : ℕ) :
    used * (replay + summary) < (used + unused) * summary ↔
      used * replay < unused * summary := by
  rw [Nat.mul_add, Nat.add_mul]
  omega

/-- Across a family of retained lengths the extra read traffic is
linear in the period even if a map is visited repeatedly. Count only
the m-1 interior brackets. Charge replacements and new families apart. -/
theorem Packed.replay {limit : ℕ} {lengths : List ℕ} (sorted : Packed limit lengths)
    (within : ∀ n ∈ lengths, n ≤ p/2) (deferred : ℕ → Bool) :
    4 * (lengths.map fun n => if deferred n then n-1 else 0).sum ≤ 9*p := by
  refine le_trans (Nat.mul_le_mul_left 4 ?_) (sorted.total within)
  clear sorted within
  induction lengths with
  | nil => simp
  | cons n ns ih =>
    simp only [List.map_cons, List.sum_cons]
    split <;> omega

/-- The two nested lengths in the short View 32 experiment survive the
same binary interval. The theorem concerns slot availability only. -/
theorem distinct_slots : returnSlot 1058 = 20 ∧ returnSlot 1901 = 21 := by decide

/-- A Horner merge takes k choices on the axis. For a mixed slot
(i,k-i) its rectangle loses only the zero left factor: the constant
right factor is a legal Horner coefficient. -/
def joinProducts (axis : Bool) (d : ℕ) :=
  ((List.range (d+1)).map fun step =>
    ((List.range (step+1)).map fun k =>
      if axis then k else
      ((List.range (k+1)).map fun i => (i+1)*(k-i+1)-1).sum).sum).sum

theorem join_prices :
    [1,2,3,4,5,6,7].map (joinProducts true) = [1,4,10,20,35,56,84] ∧
    [1,2,3,4,5,6,7].map (joinProducts false) = [2,11,36,91,196,378,672] := by decide

/-- Positive-length pieces cover the coefficient rows exactly once.
The critical t+b seed accounts for the first step, which uses no row.
Every merge consumes two existing roots and creates one new root. -/
inductive Partition : ℕ → ℕ → ℕ → Prop where
  | leaf (n : ℕ) : Partition (n+1) 1 0
  | join {m n l r a b : ℕ} (left : Partition m l a) (right : Partition n r b) :
      Partition (m+n) (l+r) (a+b+1)

theorem Partition.work {n leaves joins : ℕ} (h : Partition n leaves joins) :
    joins+1 = leaves ∧ leaves ≤ n := by
  induction h with
  | leaf => omega
  | join _ _ ih h => omega

/-- Upper bound in complex products for any grouping. Scalar tape
hits reduce the row charge. The measured comparison can charge
different host and device prices. This count is not a running time. -/
theorem Partition.linear {n pieces joins : ℕ} (h : Partition n pieces joins)
    (axis : Bool) {d : ℕ} (lo : 1 ≤ d) (hi : d ≤ 7) :
    n*trainProducts axis d + joins*joinProducts axis d ≤ 842*n := by
  have cap : trainProducts axis d ≤ 170 ∧ joinProducts axis d ≤ 672 := by
    have c : d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 := by omega
    rcases c with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> cases axis <;> decide
  have work := h.work
  have a := Nat.mul_le_mul_left n cap.1
  have b := Nat.mul_le_mul (show joins ≤ n by omega) cap.2
  omega

/-- Discount the already shared first row and the later independent
anchors. Separate replay ranges cannot turn these savings negative. -/
theorem anchor_saving (shared ordinary anchors : ℕ) :
    (0 < anchors ∨ 0 < shared) →
    ordinary < shared+ordinary+anchors := by omega

/-- The short-device path discounts the serial charge by at most eight
and can budget one later traversal. It must have four applications left.
The estimate counts scalar products, without assuming a GPU speedup. -/
theorem parallel_budget {rows left price : ℕ} (pos : 0 < price)
    (enough : 4 ≤ left / (rows+1)) (gate : fitsWork rows price left 112) :
    4 * (rows+1) ≤ left ∧ rows*price ≤ 8*((left+left)*7) := by
  have work := (fitsWork_iff pos (by decide)).mp gate
  exact ⟨(Nat.le_div_iff_mul_le (by omega)).mp enough, by omega⟩

/-- At the critical entrance, a parallel translated fit with a shared
shorter prefix can be budgeted at most twice the usual shared price.
This is a bound on prospective work, independent of reuse success. -/
theorem translated_budget {rows left price : ℕ} (pos : 0 < price)
    (gate : fitsWork rows price left 28) :
    rows*price ≤ 2*((left+left)*7) := by
  have work := (fitsWork_iff pos (by decide)).mp gate
  omega

/-- Admission using the credit for a possible second traversal.
The benefit exists only if enough of those ordinary steps are saved. -/
theorem two_pass {rows left price : ℕ} (pos : 0 < price)
    (gate : fitsWork rows price left 14) :
    rows*price ≤ (left+left)*7 := by
  have work := (fitsWork_iff pos (by decide)).mp gate
  omega


/-- A cached fit of length s accounts for s-1 coefficient rows. Only
length-s further rows are run, including when a slightly wider scalar
grid is kept. Both price arguments are squares of positive limb counts. -/
theorem extend_grid {s length newer old : ℕ} (start : 1 < s) (later : s < length)
    (proposed : 0 < newer) (previous : 0 < old)
    (gate : fitsWork (length-s) (old*old) (length-1) (newer*newer)) :
    s-1 + (length-s) = length-1 ∧ length-s < length-1 ∧
    (length-s)*(old*old) ≤ (length-1)*(newer*newer) := by
  exact ⟨by omega,by omega,(fitsWork_iff (Nat.mul_pos previous previous)
    (Nat.mul_pos proposed proposed)).mp gate⟩

/-- m successive extensions partition the longest fit's rows,
independently of the number of nested returns and their spacings. -/
inductive Extensions : ℕ → ℕ → Prop
  | first (n : ℕ) : Extensions n (n-1)
  | next {s n cost : ℕ} (initial : 1 < s) (later : s < n)
      (saved : Extensions s cost) : Extensions n (cost + (n-s))

theorem Extensions.single_pass {n rows : ℕ} (fits : Extensions n rows) : rows = n-1 := by
  induction fits with
  | first => rfl
  | next _ _ _ ih => omega

/-- One compatible chain on a retained grid of w limbs. Each extension
compares with a fresh fit using its own requested width v and the same
number r of scalar products per row. The cap need only bound all r.
A shorter snapshot is free in coefficient rows. Its copy and any
additional joins are charged separately by break_even. The indices
are the longest length, charged work, independent work and saved work. -/
inductive GridCharges (w cap : ℕ) : ℕ → ℕ → ℕ → ℕ → Prop
  | first {n r : ℕ} (bounded : r ≤ cap) :
      GridCharges w cap n ((n-1)*(w*w)*r) ((n-1)*(w*w)*r) 0
  | extend {s n v r paid fresh saved : ℕ}
      (prior : GridCharges w cap s paid fresh saved)
      (start : 1 < s) (later : s < n) (requested : 0 < v) (bounded : r ≤ cap)
      (gate : fitsWork (n-s) (w*w) (n-1) (v*v)) :
      GridCharges w cap n (paid + (n-s)*(w*w)*r) (fresh + (n-1)*(v*v)*r)
        (saved + ((n-1)*(v*v)*r - (n-s)*(w*w)*r))
  | snapshot {n m v r paid fresh saved : ℕ}
      (prior : GridCharges w cap n paid fresh saved)
      (shorter : m ≤ n) (width : v ≤ w) (bounded : r ≤ cap) :
      GridCharges w cap n paid (fresh + (m-1)*(v*v)*r) (saved + (m-1)*(v*v)*r)

/-- The sum of work on the retained grid never exceeds one longest
fit at the cap, even if a cheaper grid was proposed for every suffix.
The savings are exact for this price model, without truncated debt. -/
theorem GridCharges.account {w cap n paid fresh saved : ℕ} (positive : 0 < w)
    (bill : GridCharges w cap n paid fresh saved) :
    paid ≤ (n-1)*(w*w)*cap ∧ paid + saved = fresh := by
  induction bill with
  | first bounded =>
    exact ⟨Nat.mul_le_mul_left _ bounded, Nat.add_zero _⟩
  | @extend s n v r p f a _ start later requested bounded gate ih =>
    obtain ⟨partition,_,cheaper⟩ := extend_grid start later requested positive gate
    have affordable := Nat.mul_le_mul_right r cheaper
    constructor
    · calc
        _ ≤ (s-1)*(w*w)*cap + (n-s)*(w*w)*cap :=
          Nat.add_le_add ih.1 (Nat.mul_le_mul_left _ bounded)
        _ = (n-1)*(w*w)*cap := by rw [← Nat.add_mul, ← Nat.add_mul, partition]
    · omega
  | snapshot _ _ _ _ ih =>
    exact ⟨ih.1, by omega⟩

/-- Extra transfers, merges, retries and preparation can consume all of
the credit. Compare in the same units, with common costs cancelled. -/
theorem GridCharges.break_even {w cap n paid fresh saved : ℕ} (positive : 0 < w)
    (bill : GridCharges w cap n paid fresh saved) (extra : ℕ) :
    paid + extra < fresh ↔ extra < saved := by
  rw [← (bill.account positive).2, Nat.add_lt_add_iff_left]

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalWork
