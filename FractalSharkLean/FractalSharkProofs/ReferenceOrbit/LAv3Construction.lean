module

public import FractalSharkProofs.ReferenceOrbit.LAv3Scheduling
public import FractalSharkProofs.ReferenceOrbit.LAv2Table
public import FractalSharkProofs.ReferenceOrbit.LAv2Acceptance
public import FractalSharkProofs.ReferenceOrbit.LAv2AT
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Construction

/-- Repartitioning a parent preserves its raw start on descent, leaves
a readable successor, and passes the first child's offset gate. The
last conclusion concerns the modeled minima, not floating-point division. -/
theorem legal_merge {last : ℕ} (fine : LAv2Table.Partition last)
    (groups : LAv2Table.Partition fine.count) (j : ℕ) (hj : j < groups.count)
    (l r : LAv2Acceptance.Thresholds) (a : LAv2Handoff.Coefficients)
    (z : ℂ) (p q dc : ℝ) (gate : dc < (l.composite r a z p q).offset) :
    groups.cut j < fine.count ∧
    (fine.compose groups).cut j = fine.cut (groups.cut j) ∧
    (fine.compose groups).cut j < (fine.compose groups).cut (j+1) ∧
    (fine.compose groups).cut (j+1) ≤ last ∧ dc < l.offset := by
  obtain ⟨h, e⟩ := fine.composed_fallback groups j hj
  obtain ⟨pos, bound⟩ := (fine.compose groups).complete_row hj
  exact ⟨h, e, pos, bound, gate.trans_le (l.composite_offset_le r a z p q)⟩

/-- Each vertex is a cut. Only permitted positive spans occur in the
adjacency list. Charge bytes for rows and any new descriptors/sentinels.
A planner can encode a whole table as one edge, or each interval separately. -/
structure Edge where
  width : ℕ
  bytes : ℕ
  price : ℕ
  deriving Repr

abbrev Graph := ℕ → List Edge

/-- A path starts at i, has at most k edges, consumes at most b bytes and
finishes exactly at the terminal. Every traversed edge must advance. -/
inductive Path (g : Graph) (terminal : ℕ) : ℕ → ℕ → ℕ → ℕ → Prop
  | done (k b) : Path g terminal k terminal b 0
  | step {k i b cost} {e : Edge} (listed : e ∈ g i) (pos : 0 < e.width)
      (fits : e.bytes ≤ b)
      (rest : Path g terminal k (i+e.width) (b-e.bytes) cost) :
      Path g terminal (k+1) i b (e.price+cost)

/-- Use a finite upper cutoff, e.g., one plus the native cost. Saturation
represents infeasibility or a price at least as high as the cutoff. -/
def solve (g : Graph) (terminal cutoff : ℕ) : ℕ → ℕ → ℕ → ℕ
  | 0, i, _ => if i = terminal then 0 else cutoff
  | k+1, i, b =>
    if i = terminal then 0 else
    (g i).foldr (fun e best =>
      if 0 < e.width ∧ e.bytes ≤ b then
        min (e.price + solve g terminal cutoff k (i+e.width) (b-e.bytes)) best
      else best) cutoff

private theorem fold_iff (es : List Edge) (f : Edge → ℕ) (b t cutoff : ℕ)
    (h : t < cutoff) :
    (es.foldr (fun e best =>
      if 0 < e.width ∧ e.bytes ≤ b then min (f e) best else best) cutoff ≤ t) ↔
    ∃ e ∈ es, 0 < e.width ∧ e.bytes ≤ b ∧ f e ≤ t := by
  induction es with
  | nil => simp [not_le.mpr h]
  | cons e es ih =>
    rw [List.foldr_cons, List.exists_mem_cons_iff]
    split
    · rename_i ok
      rw [min_le_iff, ih]
      simp [ok.1, ok.2]
    · rename_i bad
      rw [ih]
      simp only [← and_assoc, bad, false_and, false_or]

/-- Both directions matter. An optimistic lower bound alone cannot
justify that a construction of the predicted cost exists. -/
theorem solve_iff (g : Graph) (terminal cutoff k i b t : ℕ) (h : t < cutoff) :
    solve g terminal cutoff k i b ≤ t ↔ ∃ c ≤ t, Path g terminal k i b c := by
  induction k generalizing i b t with
  | zero =>
    constructor
    · simp only [solve]
      split
      · intro _; subst i; exact ⟨0, Nat.zero_le _, .done _ _⟩
      · omega
    · rintro ⟨c, _, path⟩
      cases path
      simp [solve]
  | succ k ih =>
    by_cases eq : i = terminal
    · subst i
      exact iff_of_true (by simp [solve]) ⟨0, Nat.zero_le _, .done _ _⟩
    rw [solve, ite_eq_right eq, fold_iff _ _ _ _ _ h]
    constructor
    · rintro ⟨e, mem, pos, fits, price⟩
      obtain ⟨c, hc, path⟩ := (ih (i+e.width) (b-e.bytes) (t-e.price) (by omega)).mp
        (by omega)
      exact ⟨_, show e.price+c ≤ t by omega, .step mem pos fits path⟩
    · rintro ⟨c, hc, path⟩
      cases path with
      | done => contradiction
      | @step _ _ _ cost e mem pos fits rest =>
        exact ⟨e, mem, pos, fits, Nat.add_le_add_left
          ((ih _ _ cost (by omega)).mpr ⟨_, le_rfl, rest⟩) _ |>.trans hc⟩

/-- Including the native path supplies an upper bound and a witness
under the same byte cap. Optimality is for the additive predictor. -/
theorem optimum {g : Graph} {last k i b native : ℕ}
    (base : Path g last k i b native) :
    let v := solve g last (native+1) k i b
    Path g last k i b v ∧ v ≤ native ∧ ∀ c, Path g last k i b c → v ≤ c := by
  let v := solve g last (native+1) k i b
  have bound : v ≤ native :=
    (solve_iff g last _ k i b native (by omega)).mpr ⟨_, le_rfl, base⟩
  have best (c : ℕ) (pc : Path g last k i b c) : v ≤ c := by
    by_cases h : c ≤ native
    · exact (solve_iff g last _ k i b c (by omega)).mpr ⟨_, le_rfl, pc⟩
    · omega
  obtain ⟨c, hc, pc⟩ := (solve_iff g last (native+1) k i b v (by omega)).mp (le_refl v)
  have eq := le_antisymm hc (best c pc)
  rw [eq] at pc
  exact ⟨pc, bound, best⟩

/-- Each stored depth needs one successor and one descriptor. -/
def storage (rows levels stride descriptor : ℕ) := (rows+levels)*stride + levels*descriptor

theorem exchange {rows levels stride descriptor split merge : ℕ}
    (h : split ≤ merge) (s : merge ≤ rows) :
    storage (rows-merge+split) levels stride descriptor ≤ storage rows levels stride descriptor :=
  Nat.add_le_add_right (Nat.mul_le_mul_right _ (by omega)) _

/-- A benefit must pay for building the table, the AT iterations and the
additional LA/control work. The comparison applies even when PT grows. -/
theorem amortize (runs build extra atPrice oldAT newAT ptPrice oldPT newPT oldLA newLA : ℤ) :
    build + extra + runs*(atPrice*newAT + ptPrice*newPT + newLA) <
      build + runs*(atPrice*oldAT + ptPrice*oldPT + oldLA) ↔
    extra < runs*(ptPrice*(oldPT-newPT) + atPrice*(oldAT-newAT) + oldLA-newLA) := by
  constructor <;> intro h <;> linarith

/-- Replacing k successive identical full returns is beneficial only
if the repeated savings exceed the setup and remainder costs. -/
theorem period_break_even (k ordinary transform setup tail : ℤ) :
    setup + k*transform + tail < k*ordinary ↔ setup + tail < k*(ordinary-transform) := by
  constructor <;> intro h <;> linarith

/-- Equal weighting by view commutes with comparing the products of
normalized positive costs. Multiplying every candidate by the same
positive baseline product cannot change the ordering. -/
theorem equal_views (a b c d x y z w scale : ℝ) (pos : 0 < scale) :
    scale*(a*b*c*d) < scale*(x*y*z*w) ↔ a*b*c*d < x*y*z*w :=
  mul_lt_mul_iff_right₀ pos

/-- Fixing the exit counts isolates the maximum possible effect of a
later LA handoff. Passes include the failed escape test where present.
The lane attaining the old maximum may change. No equality of actual
escape counts is asserted by this theorem. -/
theorem handoff_bound {n : ℕ} (endAt old new : ℕ → ℕ) (gain : ℕ)
    (h : ∀ i < n, new i ≤ old i + gain) :
    (Finset.range n).sup (fun i => endAt i - old i) ≤
      (Finset.range n).sup (fun i => endAt i - new i) + gain := by
  apply Finset.sup_le
  intro i hi
  have later := h i (Finset.mem_range.mp hi)
  have member := Finset.le_sup (f := fun j => endAt j - new j) hi
  omega

/-- A stopped scalar prefix is a lower bound. The cap supplies the
upper bound independently of how, or whether, that pixel escapes. -/
theorem prefix_bounds {n : ℕ} (observed actual upper : ℕ → ℕ)
    (h : ∀ i < n, observed i ≤ actual i ∧ actual i ≤ upper i) :
    (Finset.range n).sup observed ≤ (Finset.range n).sup actual ∧
    (Finset.range n).sup actual ≤ (Finset.range n).sup upper := by
  constructor
  · exact Finset.sup_le fun i hi =>
      (h i (Finset.mem_range.mp hi)).1.trans (Finset.le_sup hi)
  · exact Finset.sup_le fun i hi =>
      (h i (Finset.mem_range.mp hi)).2.trans (Finset.le_sup hi)

/-- Sum the worst positive handoff differences once per warp. Even
eliminating every LA instruction cannot recover more than this bound
when the AT and the number of issued workspaces are unchanged. -/
theorem ceiling (p q gain la fixed : ℕ) (h : p ≤ q + gain) :
    SIMT.work SIMT.ptPrice p (fixed+la) ≤
      SIMT.work SIMT.ptPrice q fixed + SIMT.ptPrice*gain + la := by
  unfold SIMT.work SIMT.ptPrice
  omega

/-- A common endpoint is the number of attempts, including the escape
test where present. If every lane enters PT at least d iterations later,
the warp must save at least d passes. An inactive lane is not allowed
to supply a positive d. -/
theorem uniform_saving {n : ℕ} (hn : 0 < n) (endAt old new : ℕ → ℕ) (d : ℕ)
    (h : ∀ i < n, old i + d ≤ new i ∧ new i ≤ endAt i) :
    (Finset.range n).sup (fun i => endAt i - new i) + d ≤
      (Finset.range n).sup (fun i => endAt i - old i) := by
  obtain ⟨i, hi, eq⟩ := Finset.exists_mem_eq_sup (Finset.range n)
    (Finset.nonempty_range_iff.mpr hn.ne') (fun i => endAt i - new i)
  obtain ⟨gain, bound⟩ := h i (Finset.mem_range.mp hi)
  have member := Finset.le_sup (f := fun j => endAt j - old j) hi
  rw [eq]
  omega

/-- For FP32 an aligned sector holds four reference pairs. On one
residue class the successor sector has slope one. Signed division is
essential after a rebase. The two-entry case is SIMT.sector_run. -/
theorem sector_four (start len cursor u r : ℕ) (hr : r < 4) :
    (start ≤ 4*u+r ∧ 4*u+r < start+len ↔
      (start+3-r)/4 ≤ u ∧ u < (start+len+3-r)/4) ∧
    ((cursor : ℤ)+1+(4*u+r)-start)/4 =
      (u : ℤ)+((cursor : ℤ)+1-start+r)/4 := by
  omega

/-- The cost of the still-unobserved scalar tail is conditional on common
endpoints. A uniform signed handoff difference g gives Q + g ≤ P.
Bound the relative change at the smaller denominator for a regression
and at the larger one for a saving. All prices have the same units. -/
theorem relative_bound (p q lo hi old new price g : ℤ)
    (hlo : lo ≤ p) (hhi : p ≤ hi) (saving : q + g ≤ p)
    (positive : 0 ≤ price) (other : 0 ≤ old) (count : 0 ≤ lo) :
    let diff := new-old-price*g
    let denom := old+price*(if diff ≤ 0 then hi else lo)
    (new+price*q)*denom ≤ (old+price*p)*(denom+diff) := by
  intro diff denom
  have h : new+price*q ≤ old+price*p+diff := by
    unfold diff
    have := mul_le_mul_of_nonneg_left saving positive
    linarith
  have hd : 0 ≤ denom := by
    unfold denom
    split <;> exact add_nonneg other (mul_nonneg positive (by omega))
  have scale : diff*denom ≤ diff*(old+price*p) := by
    unfold denom
    split
    · exact mul_le_mul_of_nonpos_left
        (add_le_add_right (mul_le_mul_of_nonneg_left hhi positive) _) (by assumption)
    · exact mul_le_mul_of_nonneg_left
        (add_le_add_right (mul_le_mul_of_nonneg_left hlo positive) _) (by omega)
  have := mul_le_mul_of_nonneg_right h hd
  linarith

theorem signed_saving {n : ℕ} (hn : 0 < n) (endAt old new : ℕ → ℕ) (g : ℤ)
    (h : ∀ i < n, (old i : ℤ) + g ≤ new i ∧ old i ≤ endAt i ∧ new i ≤ endAt i) :
    ((Finset.range n).sup (fun i => endAt i - new i) : ℕ) + g ≤
      ((Finset.range n).sup (fun i => endAt i - old i) : ℕ) := by
  obtain ⟨i, hi, eq⟩ := Finset.exists_mem_eq_sup (Finset.range n)
    (Finset.nonempty_range_iff.mpr hn.ne') (fun i => endAt i - new i)
  obtain ⟨gain, a, b⟩ := h i (Finset.mem_range.mp hi)
  have member := Finset.le_sup (f := fun j => endAt j - old j) hi
  rw [eq]
  omega

/-- The measured prefix of a candidate can falsify equal counts even
when scalar replay stops early. Charge the candidate's observed attempts
from the *original* handoff. Clipping the terminal escape attempt to the
cap is nonexpansive. A uniform count error d can add at most d passes
to the old maximum in any one warp. -/
theorem projected_passes {n : ℕ} (old new start seen : ℕ → ℕ) (cap d : ℕ)
    (lower : ∀ i < n, seen i ≤ min (new i+1) cap)
    (close : ∀ i < n, new i ≤ old i+d) :
    (Finset.range n).sup (fun i => seen i-start i) ≤
      (Finset.range n).sup (fun i => min (old i+1) cap-start i) + d := by
  apply Finset.sup_le
  intro i hi
  have attempt := lower i (Finset.mem_range.mp hi)
  have near := close i (Finset.mem_range.mp hi)
  have member := Finset.le_sup (f := fun j => min (old j+1) cap-start j) hi
  omega

theorem panel_projection {n : ℕ} (observed actual : ℕ → ℕ) (d : ℕ)
    (warp : ∀ i < n, observed i ≤ actual i+d) :
    ∑ i ∈ Finset.range n, observed i ≤ (∑ i ∈ Finset.range n, actual i) + n*d := by
  have h := Finset.sum_le_sum (s := Finset.range n)
    (f := observed) (g := fun i => actual i + d)
    (fun i hi => warp i (Finset.mem_range.mp hi))
  simpa [Finset.sum_add_distrib] using h

/-- A fine stage refines a coarse row exactly. In particular, the sum of
the child lengths equals the distance to the old successor, even when the
last child is short. This applies to nonuniform and selective cuts too. -/
theorem refine_span {last : ℕ} (fine : LAv2Table.Partition last)
    (groups : LAv2Table.Partition fine.count) (j : ℕ) (hj : j < groups.count) :
    let a := groups.cut j
    let b := groups.cut (j+1)
    let parent := fine.compose groups
    a < b ∧ b ≤ fine.count ∧ fine.cut a = parent.cut j ∧
      (∑ k ∈ Finset.range (b-a), (fine.cut (a+k+1) - fine.cut (a+k))) =
        parent.cut (j+1) - parent.cut j := by
  obtain ⟨pos, bound⟩ := groups.complete_row hj
  let a := groups.cut j
  have dist (n : ℕ) (h : a+n ≤ fine.count) :
      fine.cut a + (∑ k ∈ Finset.range n, (fine.cut (a+k+1)-fine.cut (a+k))) =
        fine.cut (a+n) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, ← Nat.add_assoc, ih (by omega)]
      exact Nat.add_sub_of_le (fine.adjacent (a+n) h).le
  refine ⟨pos, bound, rfl, ?_⟩
  have eq := dist (groups.cut (j+1)-a) (by unfold a; omega)
  rw [Nat.add_sub_of_le pos.le] at eq
  change _ = fine.cut (groups.cut (j+1)) - fine.cut a
  rw [← eq, Nat.add_sub_cancel_left]

/-- Keeping the old Stage 0 verbatim is safe for descent into a new
shorter first row. Every appended Step can only shrink its offset limit.
The new child still has to pass its own local tests. -/
theorem fine_origin (sample : ℕ → ℂ) (p c dc : ℝ) {small large : ℕ}
    (h : small ≤ large)
    (gate : dc < (LAv2Acceptance.stage0Thresholds sample p c large).offset) :
    dc < (LAv2Acceptance.stage0Thresholds sample p c small).offset := by
  induction large with
  | zero => simpa only [Nat.eq_zero_of_le_zero h] using gate
  | succ n ih =>
    rcases eq_or_lt_of_le h with rfl | hlt
    · exact gate
    apply ih (by omega)
    unfold LAv2Acceptance.stage0Thresholds LAv2Acceptance.Thresholds.step at gate
    simp only [LAv2Acceptance.restrict] at gate
    split at gate
    · exact gate
    · exact gate.trans_le (min_le_left _ _)

/-- A fallback is admitted against the *new* Stage 0 row, not the failed
parent. Both contributions obey every restriction in the linear tail.
This is a construction-domain statement, not an escape certificate. -/
theorem fine_admission (sample : ℕ → ℂ) {p c : ℝ} (hp : 0 ≤ p) (hc : 0 ≤ c)
    (stage : ℝ) (prepared dc : ℂ) {tail : ℕ}
    (admitRow : LAv2Acceptance.Accepts (LAv2Acceptance.stage0Thresholds sample p c tail)
      stage prepared dc) (k : ℕ) (hk : k < tail) :
    let a := LAv2Handoff.coefficients sample k
    LAv2Handoff.chebyshev a.zCoeff * LAv2Handoff.chebyshev prepared ≤
      LAv2Handoff.chebyshev (sample (k+1)) * p ∧
    LAv2Handoff.chebyshev a.cCoeff * LAv2Handoff.chebyshev dc ≤
      LAv2Handoff.chebyshev (sample (k+1)) * c := by
  have nn (z : ℂ) : 0 ≤ LAv2Handoff.chebyshev z :=
    (abs_nonneg z.re).trans (le_max_left _ _)
  obtain ⟨hz, hd⟩ := LAv2Acceptance.stage0_prefix_restrictions sample hp hc hk
  exact ⟨(mul_le_mul_of_nonneg_left admitRow.1.le (nn _)).trans hz,
    (mul_le_mul_of_nonneg_left (admitRow.2.le.trans (min_le_right _ _)) (nn _)).trans hd⟩

/-- One observation is a successful machine step or a failed guard.
The state may include the entire raw floating-point representation.
The index of the fallback child is needed only upon failure. -/
def accepted {α : Type} (step : α → Option α) : ℕ → α → Option α
  | 0, z => some z
  | n+1, z => (step z).bind (accepted step n)

theorem accepted_append {α : Type} (step : α → Option α) (n m : ℕ) (z : α) :
    accepted step (n+m) z = (accepted step n z).bind (accepted step m) := by
  induction n generalizing z with
  | zero => simp [accepted]
  | succ n ih =>
    rw [Nat.succ_add, accepted, accepted]
    cases step z <;> simp [ih]

/-- Preserve the accepted prefix through insertion of a lower stage.
Only the old reachable successful calls need agree. Rejected calls may
select different children, and no result after descent is assumed. -/
theorem unchanged_prefix {α : Type} (old new : α → Option α) (invariant : α → Prop)
    (agree : ∀ a b, invariant a → old a = some b → new a = some b ∧ invariant b)
    (n : ℕ) (a b : α) (ha : invariant a) (run : accepted old n a = some b) :
    accepted new n a = some b ∧ invariant b := by
  induction n generalizing a with
  | zero =>
    simp only [accepted, Option.some.injEq] at run
    subst b
    exact ⟨rfl, ha⟩
  | succ n ih =>
    rw [accepted] at run ⊢
    cases h : old a with
    | none => simp [h] at run
    | some next =>
      obtain ⟨eq, hn⟩ := agree _ _ ha h
      rw [eq]
      rw [h] at run
      exact ih next hn run

/-- After a witnessed, guard-passing cycle the remainder alone determines
the exit state. Unsuccessful AT attempts cannot be bypassed. -/
theorem skip_cycle {α : Type} (step : α → Option α) (z : α) {period : ℕ}
    (pos : 0 < period) (cycle : accepted step period z = some z) (fuel : ℕ) :
    accepted step fuel z = accepted step (fuel % period) z ∧
    (fuel / period) * period + fuel % period = fuel ∧
    ∃ last, accepted step fuel z = some last := by
  have many (n r : ℕ) : accepted step (n*period+r) z = accepted step r z := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Nat.succ_mul, Nat.add_comm (n*period), Nat.add_assoc, accepted_append, cycle]
      exact ih
  have parts := Nat.div_add_mod fuel period
  rw [Nat.mul_comm] at parts
  have eq := many (fuel/period) (fuel%period)
  rw [parts] at eq
  refine ⟨eq, parts, ?_⟩
  rw [eq]
  cases h : accepted step (fuel%period) z with
  | some last => exact ⟨last, rfl⟩
  | none =>
    have part := accepted_append step (fuel%period) (period-fuel%period) z
    rw [Nat.add_sub_of_le (Nat.mod_lt fuel pos).le, cycle, h] at part
    contradiction

/-- Charge the escaping attempt once, including the case where the last
allowed attempt escapes. For a completed warp the critical lane may
differ from both the old one and the one with the longest LA prefix. -/
def passes (n cap : ℕ) (count handoff : ℕ → ℕ) : ℕ :=
  (Finset.range n).sup (fun i => min (count i + 1) cap - handoff i)

theorem completed_work (n cap : ℕ) (count handoff attempts : ℕ → ℕ)
    (run : ∀ i < n, handoff i ≤ count i ∧ count i ≤ cap ∧
      attempts i = count i - handoff i + (if count i < cap then 1 else 0)) :
    (Finset.range n).sup attempts = passes n cap count handoff := by
  apply Finset.sup_congr rfl
  intro i hi
  obtain ⟨_, _, h⟩ := run i (Finset.mem_range.mp hi)
  split at h <;> omega

def countGap (a b : ℕ) : ℕ := (a-b)+(b-a)

/-- Compare measured work with the counterfactual that keeps native exit
counts. When a changed count is the only source of a saving, this bound
shows exactly how much credit must be treated as suspect. -/
theorem endpoint_sensitivity (n cap d : ℕ) (old new start : ℕ → ℕ)
    (close : ∀ i < n, countGap (old i) (new i) ≤ d) :
    countGap (passes n cap old start) (passes n cap new start) ≤ d := by
  have bound (f g : ℕ → ℕ) (h : ∀ i < n, f i ≤ g i + d) :
      passes n cap f start ≤ passes n cap g start + d := by
    apply Finset.sup_le
    intro i hi
    have member := Finset.le_sup (f := fun j => min (g j+1) cap - start j) hi
    have := h i (Finset.mem_range.mp hi)
    unfold passes
    omega
  have smaller := bound old new (fun i hi => by
    have := close i hi; unfold countGap at this; omega)
  have larger := bound new old (fun i hi => by
    have := close i hi; unfold countGap at this; omega)
  unfold countGap
  omega

/-- Fixed initialization and AT work F strictly limit the benefit of any
change confined to LA and PT. Target and share use parts per million. -/
theorem fixed_ceiling (fixed old new goal : ℕ)
    (tooSmall : (1000000-goal)*(fixed+old) < 1000000*fixed) :
    (1000000-goal)*(fixed+old) < 1000000*(fixed+new) :=
  tooSmall.trans_le (Nat.mul_le_mul_left _ (Nat.le_add_right _ _))

/-- Remapping an old Stage 0 fallback changes no floating-point inputs
or observed contract. In particular the reset branch still commits the
same reconstructed value and the same endpoint error certificate. -/
def remap {p : ScalarRebase.Prefix} {s : ScalarRebase.State p}
    {row : LAv2Handoff.Row} {anchor dc : ℂ}
    (b : LAv2Handoff.Block s row anchor dc) (child : ℕ) :
    LAv2Handoff.Block s {row with nextStageIndex := child} anchor dc :=
  ⟨b.fits, b.prepared, b.output, b.reconstructed, b.preparationError,
   b.zCoeffError, b.cCoeffError, b.evaluationError, b.reconstructionError,
   b.preparation_le, b.zCoeff_le, b.cCoeff_le, b.evaluation_le, b.reconstruction_le,
   b.prepared_lt⟩

theorem remap_commit {p : ScalarRebase.Prefix} {s : ScalarRebase.State p}
    {row : LAv2Handoff.Row} {anchor dc : ℂ}
    (b : LAv2Handoff.Block s row anchor dc) (child : ℕ) (reset : Bool)
    (next : reset = false → s.cursor.val + row.length < p.last)
    (refs : Fin p.last → ℝ) (limits : LAv2Acceptance.Thresholds)
    (offsetError incoming : ℝ) :
    (remap b child).commit reset next = b.commit reset next ∧
    LAv2Acceptance.certifiedBound (remap b child) refs limits offsetError incoming reset =
      LAv2Acceptance.certifiedBound b refs limits offsetError incoming reset :=
  ⟨rfl, rfl⟩

/-- Specialize the guarded iteration relation to the existing AT model.
Only a completely accepted prefix can be used as a cycle witness. -/
theorem accepted_at (step : ℂ → ℂ) (measure : ℂ → ℝ) (radius : ℝ)
    (n : ℕ) (z last : ℂ) :
    accepted (fun x => if radius < measure x then none else some (step x)) n z = some last →
      LAv2AT.run step measure radius n z = (n,last) := by
  induction n generalizing z with
  | zero => simp [accepted, LAv2AT.run]
  | succ n ih =>
    by_cases stop : radius < measure z
    · simp [accepted, stop]
    · simp only [accepted, ite_eq_right stop, Option.bind_some, LAv2AT.run]
      intro h
      rw [ih _ h]

theorem skip_at (step : ℂ → ℂ) (measure : ℂ → ℝ) (radius : ℝ)
    (period fuel length : ℕ) (z : ℂ) (pos : 0 < period)
    (cycle : accepted (fun x => if radius < measure x then none else some (step x))
      period z = some z) :
    let full := LAv2AT.run step measure radius fuel z
    let tail := LAv2AT.run step measure radius (fuel%period) z
    full.2 = tail.2 ∧ full.1 * length = (fuel/period * period + tail.1) * length := by
  obtain ⟨eq, parts, last, success⟩ := skip_cycle _ z pos cycle fuel
  have h := accepted_at step measure radius fuel z last success
  rw [eq] at success
  have r := accepted_at step measure radius _ _ _ success
  simp only [h, r, parts, and_self]

/-- A diagnostic even where an independent direct orbit is too expensive.
The correct count is completely unconstrained, including a capped count. -/
theorem incompatible_counts (old new truth : ℕ) :
    (countGap old new + 1)/2 ≤ max (countGap old truth) (countGap new truth) := by
  unfold countGap
  omega

/-- A strict ranking can survive a nonzero direct-orbit error. The same
uncertainty is charged once against each absolute error. No accuracy
assumption on either competing algorithm is needed. -/
theorem robust_ranking {better worse witness truth radius : ℕ}
    (near : countGap truth witness ≤ radius)
    (gap : countGap better witness + 2*radius < countGap worse witness) :
    countGap better truth < countGap worse truth := by
  unfold countGap at *
  omega

/-- Witnesses can be discovered after an uninstrumented warm-up. From
the original start, reaching the same state again after p guarded calls
allows full p-blocks to be omitted from the remaining fuel. -/
theorem delayed_cycle {α : Type} (step : α → Option α) (start z : α)
    (warm p fuel : ℕ) (hp : 0 < p)
    (first : accepted step warm start = some z)
    (again : accepted step (warm+p) start = some z) :
    accepted step (warm+p+fuel) start = accepted step (fuel%p) z ∧
    ∃ last, accepted step (warm+p+fuel) start = some last := by
  have loop := again
  rw [accepted_append, first] at loop
  have saved := skip_cycle step z hp loop fuel
  rw [accepted_append step (warm+p), again]
  exact ⟨saved.1, saved.2.2⟩

/-- Warp rounds aggregated over one panel. The body and the post-loop
remainders have separate maxima. Units match SIMT.exposed (10,000 per
instruction equivalent), including a split charge for every warp. -/
structure CycleLedger where
  original : ℕ
  retained : ℕ
  comparisons : ℕ
  checkpoints : ℕ
  hitWarps : ℕ

def CycleLedger.before (s : CycleLedger) (fixed atPrice : ℕ) :=
  fixed + 10000 * (atPrice * s.original)

def CycleLedger.after (s : CycleLedger) (warps fixed atPrice probePrice : ℕ) :=
  fixed + 10000 * (atPrice * s.retained + 2 * warps + probePrice * s.comparisons +
    8 * s.checkpoints + 80 * s.hitWarps)

/-- Two MPIR runs store completed counts plus one. An unfinished run
cannot attest to an exit, even if both runs stopped at the same limit. -/
def pairedCount (a b : ℕ) : Option ℕ :=
  if a = 0 ∨ a ≠ b then none else some (a-1)

theorem pairedCount_iff (a b n : ℕ) :
    pairedCount a b = some n ↔ a = n+1 ∧ b = n+1 := by
  unfold pairedCount
  split <;> simp <;> omega

/-- DirectEscapes returns the probe budget on exhaustion. An unfinished
prefix cannot label a pixel unless the budget is the requested cap. -/
def boundedPair (limit budget a b : ℕ) : Option ℕ :=
  let encode := fun x => if x < budget ∨ x = limit then x+1 else 0
  pairedCount (encode a) (encode b)

theorem boundedPair_iff {limit budget a b n : ℕ}
    (fuel : budget ≤ limit) (ha : a ≤ budget) (hb : b ≤ budget) :
    boundedPair limit budget a b = some n ↔
      a = n ∧ b = n ∧ (n < budget ∨ n = budget ∧ budget = limit) := by
  have complete (x : ℕ) (hx : x ≤ budget) :
      (if x < budget ∨ x = limit then x+1 else 0) = n+1 ↔
        x = n ∧ (n < budget ∨ n = budget ∧ budget = limit) := by
    split <;> omega
  unfold boundedPair
  rw [pairedCount_iff, complete a ha, complete b hb]
  tauto

/-- One-based nearest rank. The checker also verifies the order statistic
by counting the values strictly below and at or below the reported value. -/
def rankNeeded (percent size : ℕ) := (percent*size+99)/100

theorem rank_iff (percent size covered : ℕ) :
    rankNeeded percent size ≤ covered ↔ percent*size ≤ 100*covered := by
  unfold rankNeeded
  omega

/-- A percentage error is measured against the independent count, with
denominator one for immediate escape. Cross multiplication keeps strict
tail bins exact, including the bin boundaries. -/
abbrev exceedsPercent (p actual witness : ℕ) :=
  100 * countGap actual witness > p * max 1 witness

theorem exceedsPercent_iff (p actual witness : ℕ) :
    exceedsPercent p actual witness ↔
      (countGap actual witness : ℚ) / (max 1 witness : ℕ) > (p : ℚ) / 100 := by
  unfold exceedsPercent
  rw [gt_iff_lt, gt_iff_lt, div_lt_div_iff₀ (by norm_num) (by positivity), mul_comm _ (100 : ℚ)]
  exact_mod_cast Iff.rfl

/-- Quantile comparison after granting the candidate one count per
sample. The slack is applied before division by the witness count. -/
abbrev withinMargin (reference adjusted : ℚ) (margin : ℕ) : Prop :=
  100 * adjusted ≤ (100 + (margin : ℚ)) * reference

theorem margin_mono {reference adjusted : ℚ} {m n : ℕ}
    (nonneg : 0 ≤ reference) (le : m ≤ n) (ok : withinMargin reference adjusted m) :
    withinMargin reference adjusted n :=
  ok.trans (mul_le_mul_of_nonneg_right (add_le_add_right (by exact_mod_cast le) _) nonneg)

/-- A scan is compared in integer sample units before AA averaging.
The permitted increase in the directed distances is one output pixel. -/
abbrev withinPixel (aa baseline candidate : ℕ) := candidate ≤ baseline + aa

theorem pixel_iff {aa : ℕ} (ha : 0 < aa) (baseline candidate : ℕ) :
    withinPixel aa baseline candidate ↔
      (candidate : ℚ) / aa ≤ (baseline : ℚ) / aa + 1 := by
  have pos : (0 : ℚ) < aa := by exact_mod_cast ha
  conv_rhs => rhs; rhs; rw [← div_self pos.ne']
  rw [← add_div, div_le_div_iff_of_pos_right pos]
  unfold withinPixel
  exact_mod_cast Iff.rfl

/-- The order-statistic check gives a finite-sample guarantee. For
example, at p = 99 the accepted margin covers at least 507 of 512
values, regardless of ties. Values may be adjusted relative errors.
The baseline quantile is fixed, and the lanes covered by the two
methods need not be the same. -/
theorem margin_coverage (errors : ℕ → ℚ) (n p m : ℕ) (ref q : ℚ)
    (below : ((Finset.range n).filter (fun i => errors i < q)).card < rankNeeded p n)
    (through : rankNeeded p n ≤ ((Finset.range n).filter (fun i => errors i ≤ q)).card) :
    withinMargin ref q m ↔
      p*n ≤ 100*((Finset.range n).filter (fun i => withinMargin ref (errors i) m)).card := by
  rw [← rank_iff]
  constructor
  · intro h
    apply through.trans
    apply Finset.card_le_card
    intro i hi
    obtain ⟨mem,le⟩ := Finset.mem_filter.mp hi
    exact Finset.mem_filter.mpr ⟨mem, (mul_le_mul_of_nonneg_left le (by norm_num : (0:ℚ) ≤ 100)).trans h⟩
  · intro h
    by_contra fail
    apply (Nat.not_le.mpr below)
    apply h.trans
    apply Finset.card_le_card
    intro i hi
    obtain ⟨mem,ok⟩ := Finset.mem_filter.mp hi
    refine Finset.mem_filter.mpr ⟨mem,lt_of_not_ge (fun hle => fail ?_)⟩
    exact (mul_le_mul_of_nonneg_left hle (by norm_num : (0:ℚ) ≤ 100)).trans ok

/-- A warp that receives any credit for reducing PT work under the
common-endpoint rule must have delivered every lane before or at its
independent count. In particular, natural subtraction cannot manufacture
a saving by saturating a negative remaining iteration count to zero. -/
def guardedRounds (old new late : ℕ) := if late = 0 then new else max old new

theorem credit_iff (old new late : ℕ) :
    guardedRounds old new late < old ↔ late = 0 ∧ new < old := by
  unfold guardedRounds
  split <;> omega

/-- A useful bound even without affordable direct iteration. If every
candidate count is within d updates of its paired baseline, *any* common
truth produces an absolute-error quantile no more than d higher. Only
the below-rank condition for the new quantile and the through-rank
condition for the baseline are needed. Swapping the two samples also
bounds the possible improvement. -/
theorem rank_transfer (old new truth : ℕ → ℕ) (n p d a b : ℕ)
    (gap : ∀ i < n, countGap (old i) (new i) ≤ d)
    (through : rankNeeded p n ≤
      ((Finset.range n).filter (fun i => countGap (old i) (truth i) ≤ a)).card)
    (below : ((Finset.range n).filter (fun i => countGap (new i) (truth i) < b)).card <
      rankNeeded p n) : b ≤ a+d := by
  by_contra! h
  apply Nat.not_le.mpr below
  apply through.trans
  apply Finset.card_le_card
  intro i hi
  obtain ⟨mem,ok⟩ := Finset.mem_filter.mp hi
  refine Finset.mem_filter.mpr ⟨mem,?_⟩
  have := gap i (Finset.mem_range.mp mem)
  unfold countGap at *
  omega

/-- Split a jump into five independently measurable changes. In order:
the exact target, the exact pixel orbit restarted at the incoming
state, ideal LA on a locally exact reference, LA on the stored reference,
exact evaluation with stored coefficients, and the delivered state.
These are complex values in the same (unrebased) coordinate system. -/
theorem jump_components (target restarted ideal sampled stored delivered : ℂ) :
    norm1 (delivered-target) ≤
      norm1 (restarted-target) + norm1 (ideal-restarted) + norm1 (sampled-ideal) +
      norm1 (stored-sampled) + norm1 (delivered-stored) := by
  have path (x y z : ℂ) : norm1 (z-x) ≤ norm1 (y-x)+norm1 (z-y) := by
    convert norm1_add_le (y-x) (z-y) using 2
    ring
  exact (path target stored delivered).trans (add_le_add_left
    ((path target sampled stored).trans (add_le_add_left
      ((path target ideal sampled).trans (add_le_add_left
        (path target restarted ideal) _)) _)) _)

/-- A sequence of measured row bounds, with arbitrary amplification
and local contributions. Each amplification must bound the restarted
orbit's response to the incoming error on this trajectory. -/
noncomputable def cascade (initial : ℝ) (gain localError : ℕ → ℝ) : ℕ → ℝ
  | 0 => initial
  | i+1 => gain i * cascade initial gain localError i + localError i

theorem cascade_bound (target rendered restarted ideal sampled stored : ℕ → ℂ)
    (gain localError : ℕ → ℝ) (n : ℕ)
    (pos : ∀ i < n, 0 ≤ gain i)
    (response : ∀ i < n, norm1 (restarted i - target (i+1)) ≤
      gain i * norm1 (rendered i - target i))
    (budget : ∀ i < n, norm1 (ideal i - restarted i) + norm1 (sampled i - ideal i) +
      norm1 (stored i - sampled i) + norm1 (rendered (i+1) - stored i) ≤ localError i) :
    norm1 (rendered n - target n) ≤
      cascade (norm1 (rendered 0 - target 0)) gain localError n := by
  induction n with
  | zero => exact le_rfl
  | succ n ih =>
    have prev := ih (fun i hi => pos i (by omega)) (fun i hi => response i (by omega))
      (fun i hi => budget i (by omega))
    have step := (response n (by omega)).trans (mul_le_mul_of_nonneg_left prev (pos n (by omega)))
    rw [cascade]
    apply (jump_components _ (restarted n) (ideal n) (sampled n) (stored n) _).trans
    linarith only [step, budget n (by omega)]

/-- A strict gate accepts negative signed margins. Both the input
and the threshold may move. Equality at the threshold rejects. -/
theorem decision_stable {x threshold actual gate dx dt : ℝ}
    (hx : |actual-x| ≤ dx) (ht : |gate-threshold| ≤ dt)
    (margin : dx+dt < |threshold-x|) :
    actual < gate ↔ x < threshold := by
  rw [abs_le] at hx ht
  rcases lt_or_ge x threshold with h|h
  · rw [abs_of_pos (sub_pos.mpr h)] at margin
    exact iff_of_true (by linarith) h
  · rw [abs_of_nonpos (sub_nonpos.mpr h)] at margin
    exact iff_of_false (by linarith) (not_lt.mpr h)

/-- Each component changes by at most the complex one-norm error.
Taking the larger component preserves this same error budget. -/
theorem rebase_norm_error (a b : ℂ) :
    |LAv2Handoff.chebyshev a - LAv2Handoff.chebyshev b| ≤ norm1 (a - b) := by
  have hr := abs_le.mp (abs_abs_sub_abs_le_abs_sub a.re b.re)
  have hi := abs_le.mp (abs_abs_sub_abs_le_abs_sub a.im b.im)
  simp only [LAv2Handoff.chebyshev, norm1, Complex.sub_re, Complex.sub_im]
  have r := abs_nonneg (a.re - b.re)
  have i := abs_nonneg (a.im - b.im)
  rw [abs_le, neg_le_sub_iff_le_add, sub_le_iff_le_add]
  constructor
  · apply max_le
    · linarith [le_max_left |a.re| |a.im|]
    · linarith [le_max_right |a.re| |a.im|]
  · apply max_le
    · linarith [le_max_left |b.re| |b.im|]
    · linarith [le_max_right |b.re| |b.im|]

/-- The LA magnitude reset compares the reconstructed endpoint and
displacement on the same row. A terminal reset is unconditional.
The margin may be checked on the available rounded pair. -/
theorem rebase_stable (terminal : Prop) {z d actualZ actualD : ℂ} {ez ed : ℝ}
    (hz : norm1 (z - actualZ) ≤ ez) (hd : norm1 (d - actualD) ≤ ed)
    (margin : ez + ed < |LAv2Handoff.chebyshev actualD - LAv2Handoff.chebyshev actualZ|) :
    (terminal ∨ LAv2Handoff.chebyshev z < LAv2Handoff.chebyshev d) ↔
    (terminal ∨ LAv2Handoff.chebyshev actualZ < LAv2Handoff.chebyshev actualD) :=
  or_congr_right (decision_stable
    ((rebase_norm_error _ _).trans hz) ((rebase_norm_error _ _).trans hd) margin)

/-- Extra scalar work induced by the conservative late-warp rule,
in rounds. No other term of the common-endpoint projection changes. -/
theorem guard_charge (old new late price : ℕ) :
    price * guardedRounds old new late =
      price * new + price * (if late = 0 then 0 else old-new) := by
  rw [← Nat.left_distrib]
  congr 1
  unfold guardedRounds
  split <;> omega

/-- Minimality can be checked with two local comparisons. -/
theorem minimum_margin {q t : ℚ} {m : ℕ} (hq : 0 ≤ q)
    (pass : withinMargin q t m)
    (prev : m = 0 ∨ ¬ withinMargin q t (m-1)) (k : ℕ) :
    withinMargin q t k ↔ m ≤ k := by
  refine ⟨fun hk => ?_, fun le => margin_mono hq le pass⟩
  by_contra! h
  exact (prev.resolve_left (by omega)) (margin_mono hq (by omega) hk)

/-- Exact two-dimensional frontiers. Each plot uses one cost and one
error metric; additional measures are retained on the same output row. -/
structure Outcome where
  cost : ℕ
  error : ℚ
  deriving Inhabited

def dominates (x y : Outcome) : Bool :=
  x.cost ≤ y.cost && x.error ≤ y.error && (x.cost < y.cost || x.error < y.error)

def frontier {α : Type} (score : α → Outcome) (xs : List α) : List α :=
  xs.filter (fun x => !(xs.any fun y => dominates (score y) (score x)))

theorem frontier_iff {α : Type} (score : α → Outcome) (xs : List α) (x : α) :
    x ∈ frontier score xs ↔ x ∈ xs ∧ ∀ y ∈ xs,
      ¬ ((score y).cost ≤ (score x).cost ∧ (score y).error ≤ (score x).error ∧
         ((score y).cost < (score x).cost ∨ (score y).error < (score x).error)) := by
  simp [frontier, dominates, Bool.and_eq_true, Bool.or_eq_true, and_assoc]

end FractalSharkProofs.ReferenceOrbit.LAv3.Construction
