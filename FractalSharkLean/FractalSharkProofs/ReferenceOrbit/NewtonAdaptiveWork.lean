module

public import FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePublication
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Bounded retries, work accounting and the per-level observation limit.
All costs here are counts or supplied weights, never timing estimates. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveWork
noncomputable section

open FeatureEndpoint NewtonAdaptivePath NewtonAdaptiveTransport NewtonAdaptivePublication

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

theorem cheaper {d : ℕ} (lo : 1 ≤ d) (hi : d ≤ 5) :
    trainProducts true d < trainProducts false d := by
  have cases : d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 := by omega
  rcases cases with rfl|rfl|rfl|rfl|rfl <;> decide

/-- Gauss multiplication uses three real products. A square uses
two. There is one base square and one square per coefficient of
degree a when 2*a is retained by the two-variable triangle. -/
def rowPrice (d : ℕ) : ℕ :=
  3 * trainProducts false d - (1 + ((List.range (d/2)).map fun i => i+2).sum)

theorem row_prices : [2,3,4,5].map rowPrice = [24,54,108,192] := by decide

/-- One job sums all contributions at t^i b^(k-i). Remove the two
constant-factor splits, pair symmetric terms, and charge a square for
the possible unpaired middle product. The leading three multiply by 2Z. -/
def jobPrice (k i : ℕ) : ℕ :=
  let pairs := (i+1)*(k-i+1)-2
  3 + 3*(pairs/2) + 2*(pairs%2)

theorem job_prices {d : ℕ} (lo : 1 ≤ d) (hi : d ≤ 5) :
    2 + ((List.range d).map fun k =>
      ((List.range (k+2)).map (jobPrice (k+1))).sum).sum = rowPrice d ∧
    2 + ((List.range d).map fun k => jobPrice (k+1) (k+1)).sum =
      3*trainProducts true d - (1+d/2) := by
  have cases : d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 := by omega
  rcases cases with rfl|rfl|rfl|rfl|rfl <;> decide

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
theorem demand {d m hits : ℕ} (lo : 2 ≤ d) (hi : d ≤ 5) (many : 28 ≤ hits) :
    fitsWork (m-1) (rowPrice d) m (7*hits) := by
  have price : 0 < rowPrice d ∧ rowPrice d ≤ 192 := by
    have cases : d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 := by omega
    rcases cases with rfl | rfl | rfl | rfl <;> decide
  rw [fitsWork_iff price.1 (by omega)]
  exact Nat.mul_le_mul (Nat.sub_le _ _) (price.2.trans (by omega))

/-- A family keeps at most one length in each binary interval. The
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
  once : entrance.Sublist [1,2,3,4,5]
  reusable : both.Sublist [2,3,4,5]

def Fits.products (w : Fits) : ℕ :=
  (w.entrance.map (trainProducts true)).sum + (w.both.map (trainProducts false)).sum

theorem sub_cost {as bs : List ℕ} (f : ℕ → ℕ) (h : as.Sublist bs) :
    (as.map f).sum ≤ (bs.map f).sum := by
  induction h with
  | slnil => simp
  | cons _ _ ih => rw [List.map_cons,List.sum_cons]; omega
  | cons_cons _ _ ih => simp only [List.map_cons,List.sum_cons]; omega

theorem Fits.limit (w : Fits) : w.products ≤ 165 := by
  exact (Nat.add_le_add (sub_cost (trainProducts true) w.once)
    (sub_cost (trainProducts false) w.reusable)).trans (by decide)

/-- Unpromoted fits, including failed attempts and retraining at every
allowed degree. A fresh family pays separately. -/
theorem Levels.training {cap : ℕ} {ls : List ℕ} (h : Levels cap ls)
    (within : ∀ j ∈ ls, j ≤ p/2) (w : ℕ → Fits) :
    2*(ls.map (fun j => (j-1)*(w j).products)).sum ≤ 495*p := by
  have bound (xs : List ℕ) :
      (xs.map (fun j => (j-1)*(w j).products)).sum ≤ 165*xs.sum := by
    induction xs with
    | nil => simp
    | cons l xs ih =>
      rw [List.map_cons,List.sum_cons,List.sum_cons,Nat.mul_add]
      exact Nat.add_le_add ((Nat.mul_le_mul (Nat.sub_le l 1) (w l).limit).trans_eq (Nat.mul_comm _ _)) ih
  have total := h.total within
  have cheap := bound ls
  omega

/-- Charge a whole extra row for every eligible bivariate request,
including a failed speculative row and an unused prefix. Snapshot
copies themselves do not multiply coefficients. -/
def Fits.worst (w : Fits) : ℕ :=
  (w.entrance.map (trainProducts true)).sum +
    (w.both.map fun d => trainProducts false (min 5 (d+1))).sum

theorem Fits.promoted_limit (w : Fits) : w.worst ≤ 222 := by
  exact (Nat.add_le_add (sub_cost (trainProducts true) w.once)
    (sub_cost (fun d => trainProducts false (min 5 (d+1))) w.reusable)).trans (by decide)

theorem Levels.promoted_training {cap : ℕ} {ls : List ℕ} (h : Levels cap ls)
    (within : ∀ j ∈ ls, j ≤ p/2) (w : ℕ → Fits) :
    (ls.map (fun j => (j-1)*(w j).worst)).sum ≤ 333*p := by
  have bound (xs : List ℕ) :
      (xs.map (fun j => (j-1)*(w j).worst)).sum ≤ 222*xs.sum := by
    induction xs with
    | nil => simp
    | cons l xs ih =>
      rw [List.map_cons,List.sum_cons,List.sum_cons,Nat.mul_add]
      exact Nat.add_le_add
        ((Nat.mul_le_mul (Nat.sub_le l 1) (w l).promoted_limit).trans_eq (Nat.mul_comm _ _)) ih
  have total := h.total within
  have cost := bound ls
  omega

end
end FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveWork
