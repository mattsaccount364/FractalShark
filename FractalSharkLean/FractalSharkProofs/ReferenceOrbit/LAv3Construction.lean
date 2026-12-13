module

public import FractalSharkProofs.ReferenceOrbit.LAv3Scheduling
public import FractalSharkProofs.ReferenceOrbit.LAv2Table
public import FractalSharkProofs.ReferenceOrbit.LAv2Acceptance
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

end FractalSharkProofs.ReferenceOrbit.LAv3.Construction
