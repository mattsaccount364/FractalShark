module

public import FractalSharkProofs.ReferenceOrbit.LAv3Grouping
public import FractalSharkProofs.ReferenceOrbit.LAv3Adaptive

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.SIMT.Scheduling

/-- Each nonzero limit applies to one window. A renewal restarts the
offer counter only on an accepted sibling. A failure never renews it. -/
structure Limits where
  failures : ℕ := 0
  offers : ℕ := 0
  renew : Bool := false
  deriving Inhabited

structure Window where
  misses : ℕ := 0
  used : ℕ := 0
  deriving Inhabited

def Window.live (s : Window) (l : Limits) : Bool :=
  (l.failures == 0 || s.misses < l.failures) && (l.offers == 0 || s.used < l.offers)

def Window.step (s : Window) (l : Limits) (hit : Bool) : Window :=
  ⟨if hit then 0 else s.misses+1, if hit && l.renew then 0 else s.used+1⟩

/-- Zero slots means that arbitrary rows at the same stage may participate.
The span threshold is a total over offered lanes, before knowing acceptance. -/
structure Filter where
  quorum : ℕ := 0
  slots : ℕ := 0
  span : ℕ := 0
  deriving Inhabited

def Filter.admit (f : Filter) (lanes rows span : ℕ) : Bool :=
  f.quorum ≤ lanes && (f.slots == 0 || rows ≤ f.slots) && f.span ≤ span

/-- Lane scores pause until the next recovery. A warp score may also
recover on a later dense offer. The lower and upper thresholds differ
so one sparse group cannot oscillate between modes. -/
structure Credit where
  value : ℕ
  active : Bool
  deriving Inhabited

def seed (bits : ℕ) : Credit := ⟨2^bits-1,true⟩

def Credit.update (s : Credit) (bits earned spent : ℕ) : Credit :=
  let v := min (2^bits-1) (s.value + earned - spent)
  ⟨v,decide (2^bits/(if s.active then 4 else 2) ≤ v)⟩

/-- The score depends only on delivered observations, with saturating
arithmetic even if many more lanes vote than there are score bits. -/
theorem saturation (s : Credit) (bits earned spent : ℕ) :
    (s.update bits earned spent).value < 2^bits := by
  have : 0 < 2^bits := Nat.two_pow_pos _
  simp only [Credit.update]
  omega

/-- A quorum cannot introduce a participant or confer numerical
eligibility. Its span uses only offered lengths, never future hits. -/
def commitMask (f : Filter) (offers : Finset ℕ) (slot len : ℕ → ℕ)
    (active : Bool) (eligible : ℕ → Bool) :=
  if f.admit offers.card (offers.image slot).card (∑ i ∈ offers, len i) && active
  then offers.filter (fun i => eligible i) else ∅

theorem participants {f : Filter} {offers live : Finset ℕ} {slot len : ℕ → ℕ}
    {active : Bool} {eligible : ℕ → Bool} {i : ℕ} (h : offers ⊆ live)
    (hi : i ∈ commitMask f offers slot len active eligible) :
    i ∈ live ∧ i ∈ offers ∧ eligible i ∧ active ∧ f.quorum ≤ offers.card := by
  unfold commitMask at hi
  split at hi
  · rename_i ok
    simp only [Bool.and_eq_true,Filter.admit,decide_eq_true_eq] at ok
    obtain ⟨ho,he⟩ := Finset.mem_filter.mp hi
    exact ⟨h ho,ho,he,ok.2,ok.1.1.1⟩
  · simp at hi

/-- Denying an optional transition restores the guarded continuation
including its numerical state and carried error. -/
def choose {α : Type} (enabled eligible : Bool) (guarded jump : α) :=
  if enabled && eligible then jump else guarded

theorem disabled {α : Type} (eligible : Bool) (guarded jump : α) :
    choose false eligible guarded jump = guarded := rfl

theorem fallback {α : Type} (enabled : Bool) (guarded jump : α) :
    choose enabled false guarded jump = guarded := by simp [choose]

/-- The route suffix must begin at precisely the state and error where
the prefix ended. This works for every possible branch of the policy. -/
theorem append_route {p : ScalarRebase.Prefix} {f : Precision} {a q c : ℂ}
    {engine : Engine p f a q} {s t u : ScalarRebase.State p} {x y z : ℝ}
    (prior : Route engine c s x t y) (suffix : Route engine c t y u z)
    (start : Covered f c s x) :
    Route engine c s x u z ∧ Covered f c u z := by
  suffices path : Route engine c s x u z from ⟨path,path.sound start⟩
  induction suffix with
  | start => exact prior
  | jump level _ ran progress w ih => exact .jump level ih ran progress w
  | next _ safe ih => exact .next ih safe

/-- Rank counts remaining scalar fuel and the remaining bounded scan
and descent work before the next advancing transition. An optional
rejection consumes one such slot. Replenishment needs real progress. -/
def rank (bound fuel slots : ℕ) := fuel*(bound+1)+slots

theorem decreases {b f g i j : ℕ} (hj : j ≤ b)
    (h : g < f ∨ (g = f ∧ j < i)) : rank b g j < rank b f i := by
  unfold rank
  rcases h with h | ⟨rfl,h⟩
  · have step := Nat.mul_le_mul_right (b+1) h
    rw [Nat.succ_mul] at step
    omega
  · omega

/-- A reached opportunity is consumed once. Consecutive successful
siblings may renew the offer budget, but failed attempts never do. -/
inductive History (l : Limits) : Window → ℕ → ℕ → Prop
  | init : History l {} 0 0
  | offer {s h r} (prior : History l s h r) (live : s.live l) (ok : Bool) :
      History l (s.step l ok) (h+ok.toNat) (r+(!ok).toNat)

theorem bounded {l : Limits} {s : Window} {h r : ℕ} (path : History l s h r) :
    (l.offers ≠ 0 → s.used ≤ l.offers ∧
      h+r ≤ (if l.renew then h*l.offers else 0)+s.used) ∧
    (l.failures ≠ 0 → s.misses ≤ l.failures ∧ r ≤ h*l.failures+s.misses) := by
  induction path with
  | init => simp
  | @offer s h r prior live ok ih =>
    simp only [Window.live,Bool.and_eq_true,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq] at live
    constructor
    · intro hp
      have := ih.1 hp
      cases ok <;> cases hr : l.renew <;>
        simp [Window.step,hr,Nat.add_mul] at this ⊢ <;> omega
    · intro hp
      have := ih.2 hp
      cases ok <;> simp [Window.step,Nat.add_mul] <;> omega

/-- Sum these per-window bounds over lanes or issue groups with
known histories. Activation and ballot charges belong in control. -/
theorem interval_bill {l : Limits} {s : Window} {h r : ℕ} (path : History l s h r)
    (limited : l.failures ≠ 0) (hit miss control : ℕ) :
    h*hit+r*miss+control ≤ h*hit+(h+1)*l.failures*miss+control := by
  have e := (bounded path).2 limited
  have hr : r ≤ (h+1)*l.failures := by rw [Nat.add_mul,one_mul]; omega
  have := Nat.mul_le_mul_right miss hr
  omega

/-- Use actual remaining maxima. A beneficiary with slack can save
many scalar ticks while the warp saves none. -/
def passes (live : Finset ℕ) (remaining : ℕ → ℕ) := live.sup remaining

theorem critical_lane {live : Finset ℕ} {before after : ℕ → ℕ} {i : ℕ}
    (hi : i ∈ live) (critical : before i = passes live before)
    (idle : before i ≤ after i) : passes live before ≤ passes live after := by
  rw [← critical]
  exact idle.trans (Finset.le_sup (f := after) hi)

theorem break_even (live : Finset ℕ) (before after : ℕ → ℕ) (extra : ℕ) :
    work ptPrice (passes live after) extra < work ptPrice (passes live before) 0 ↔
      extra < 246*(passes live before-passes live after) := by
  unfold work ptPrice
  rw [Nat.mul_sub]
  omega

/-- A sufficient jump size must cover *every* lane close enough to
the maximum to matter. Absolute participant counts cannot imply this. -/
theorem margin {live admitted : Finset ℕ} {before after : ℕ → ℕ} {k cost : ℕ}
    (enough : k ≤ passes live before)
    (saving : ∀ i ∈ live, i ∈ admitted → after i ≤ before i-k)
    (slack : ∀ i ∈ live, i ∉ admitted → after i ≤ passes live before-k)
    (paid : cost < 246*k) :
    work ptPrice (passes live after) cost < work ptPrice (passes live before) 0 := by
  have bound : passes live after ≤ passes live before-k := by
    refine Finset.sup_le fun i hi => ?_
    by_cases h : i ∈ admitted
    · exact (saving i hi h).trans (Nat.sub_le_sub_right (Finset.le_sup (f := before) hi) k)
    · exact slack i hi h
  rw [break_even]
  omega

/-- The oracle takes a minimum over *complete* replays, including
both unswitched controls. It cannot splice incompatible suffixes. -/
def best (base : ℕ) (alternatives : List ℕ) := alternatives.foldr min base

theorem optimal (base : ℕ) (xs : List ℕ) :
    best base xs ∈ base :: xs ∧ ∀ x ∈ base :: xs, best base xs ≤ x := by
  induction xs with
  | nil => simp [best]
  | cons a xs ih =>
    change min a (best base xs) ∈ _ ∧ ∀ x ∈ _, min a (best base xs) ≤ x
    constructor
    · by_cases h : a ≤ best base xs
      · simp [min_eq_left h]
      · rw [min_eq_right (le_of_not_ge h)]
        simp only [List.mem_cons] at ih ⊢
        tauto
    · intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · exact (min_le_right _ _).trans (ih.2 _ (by simp))
      rcases List.mem_cons.mp hx with rfl | hx
      · exact min_le_left _ _
      exact (min_le_right _ _).trans (ih.2 _ (List.mem_cons_of_mem _ hx))

/-- Pilot cost is paid even when the decision is to keep the guard.
No representativeness of those samples is assumed by the equivalence. -/
theorem amortized (pilot guard selected warps : ℕ) :
    pilot + warps*selected < warps*guard ↔ pilot < warps*(guard-selected) := by
  rw [Nat.mul_sub]
  omega

/-- Use two pilot paths. A tie retains the guard. The sample only
predicts the remaining work, so report its actual holdout loss too. -/
def useResume (guard resume warps : ℕ) : Bool :=
  decide (guard+resume < warps*(guard-resume))

theorem pilot_decision (guard resume warps : ℕ) :
    useResume guard resume warps ↔
    guard+resume+warps*resume < warps*guard := by
  rw [amortized]
  exact decide_eq_true_iff

end FractalSharkProofs.ReferenceOrbit.LAv3.SIMT.Scheduling
