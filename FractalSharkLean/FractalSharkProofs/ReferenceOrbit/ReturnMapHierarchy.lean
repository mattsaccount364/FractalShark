module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapPassages
public import FractalSharkProofs.ReferenceOrbit.ReturnMapCertificates
public import FractalSharkProofs.ReferenceOrbit.HierarchicalReferencePipeline
import Mathlib.Data.Nat.Size
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! # Building longer sparse return maps from shorter accepted passages

A word is useful twice. It supplies the renderer with a projection and
it can certify the geometry of a later, longer prefix. The latter use
spends the displacement, including finite recurrence noise, from the
original reserve. Only an actual state with an inherited error can be
used in an observation pair. Its interior words have no such role. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapHierarchy
noncomputable section

open HierarchicalEngines HierarchicalReference HierarchicalReturnMap InterpolatedReturnMap
open ReturnMapGeometry ReturnMapChain
open scoped Classical

/-- The smaller unbounded-exponent component spacing divided by 32,
discounted by the number of binary places charged on the way to this
prefix. The ordinary gate supplies the premise at zero discount. -/
def credit (fmt : SampleConversion.Format) (w : ℂ) (d : ℕ) : ℝ :=
  (2:ℝ) ^ (min (SampleConversion.exponent w.re) (SampleConversion.exponent w.im)
    - digits fmt - 5) / 2^d

variable {fmt : SampleConversion.Format} {z w : ℕ → ℂ} {c u v : ℂ}
    {d e i j k n p s : ℕ} {R ν : ℝ}

theorem credit_pos (fmt : SampleConversion.Format) (u : ℂ) (d : ℕ) : 0 < credit fmt u d := by
  unfold credit
  positivity

theorem credit_add (fmt : SampleConversion.Format) (u : ℂ) (d k : ℕ) :
    credit fmt u (d+k) = credit fmt u d / 2^k := by
  rw [credit, credit, pow_add]
  ring

theorem credit_mono (le : d ≤ e) : credit fmt u e ≤ credit fmt u d := by
  unfold credit
  exact div_le_div_of_nonneg_left (by positivity) (by positivity)
    (pow_le_pow_right₀ (by norm_num) le)

/-- Usually the variation is below half the source allowance, so the
new occurrence keeps at least half. No subtraction in the hot loop. -/
theorem half_credit {D : ℝ} (small : D ≤ credit fmt u d / 2) :
    D + credit fmt u (d+1) ≤ credit fmt u d := by
  rw [credit_add, pow_one]
  linarith only [small]

/-- Tight case. The outward variation is a binary64 magnitude in the
last binade below the allowance. The exact gap from 2 of its normalized
mantissa is a positive integer multiple of 2^(-52). The implementation
takes its binary exponent and hence the smallest sufficient discount. -/
theorem tight_credit {D a : ℝ} (shape : D = a * (credit fmt u d / 2))
    (gap : 1 / (2:ℝ)^k ≤ 2-a) (next : 2-a < 2 / (2:ℝ)^k) :
    D + credit fmt u (d+(k+1)) ≤ credit fmt u d ∧
    credit fmt u d < D + credit fmt u (d+k) := by
  have pos := credit_pos fmt u d
  have lo := mul_le_mul_of_nonneg_right gap (div_nonneg pos.le (by norm_num : (0:ℝ) ≤ 2))
  have hi := mul_lt_mul_of_pos_right next (half_pos pos)
  rw [credit_add, credit_add, pow_succ]
  rw [show credit fmt u d / (2^k * 2) = 1 / (2:ℝ)^k * (credit fmt u d / 2) by ring,
    show credit fmt u d / 2^k = 2 / (2:ℝ)^k * (credit fmt u d / 2) by ring]
  constructor <;> linarith only [lo, hi, shape]

theorem tight_limit {a : ℝ} (quantum : 1 / (2:ℝ)^52 ≤ 2-a)
    (next : 2-a < 2 / (2:ℝ)^k) : k+1 ≤ 53 := by
  by_contra! excess
  have pow := pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show 53 ≤ k by omega)
  have bound := div_le_div_of_nonneg_left (by norm_num : (0:ℝ) ≤ 2) (by positivity) pow
  have bad := quantum.trans_lt (next.trans_le bound)
  norm_num at bad

/-- A snapshot covers positions 1 through n. A candidate of length p
needs precisely p-1 positions. Its endpoint is a separate wide value. -/
def Prefix (fmt : SampleConversion.Format) (z w : ℕ → ℂ) (n d : ℕ) : Prop :=
  ∀ i, 1 ≤ i → i ≤ n →
    Reserved fmt (z i).re (credit fmt (w i) d) (w i).re ∧
    Reserved fmt (z i).im (credit fmt (w i) d) (w i).im

theorem Prefix.weaken (ready : Prefix fmt z w n d) (shorter : i ≤ n) (less : d ≤ e) :
    Prefix fmt z w i e := by
  intro j pos hi
  obtain ⟨x,y⟩ := ready j pos (hi.trans shorter)
  have h := credit_mono (fmt := fmt) (u := w j) less
  exact ⟨x.transfer (by simpa using h),y.transfer (by simpa using h)⟩

/-- The same bound suffices to scan the magnitude, including at a
binade change after several copies. The norm operation rounds upward. -/
theorem Prefix.upper (ready : Prefix fmt z w n d) (pos : 1 ≤ i) (hi : i ≤ n)
    {U : ℝ} (nonneg : 0 ≤ U)
    (bound : (|(w i).re| + 2*(2:ℝ)^(SampleConversion.exponent (w i).re-digits fmt))^2 +
      (|(w i).im| + 2*(2:ℝ)^(SampleConversion.exponent (w i).im-digits fmt))^2 ≤ U^2) :
    ‖z i‖ ≤ U := by
  obtain ⟨x,y⟩ := ready i pos hi
  exact ReturnMapCertificates.prefix_upper (credit_pos _ _ _) x y nonneg bound

/-- An ordinary row or an accepted endpoint with a separate reserve.
If the extra check fails, retain the old prefix for all lengths ≤ n+1. -/
theorem Prefix.append (ready : Prefix fmt z w n d)
    (x : Reserved fmt (z (n+1)).re (credit fmt (w (n+1)) d) (w (n+1)).re)
    (y : Reserved fmt (z (n+1)).im (credit fmt (w (n+1)) d) (w (n+1)).im) :
    Prefix fmt z w (n+1) d := by
  intro i pos top
  rcases top.eq_or_lt with rfl | past
  · exact ⟨x,y⟩
  · exact ready i pos (by omega)

/-- The general gate is repeated with the enlarged radius. This is
independent of accepting an endpoint for publication or continuation. -/
theorem Prefix.endpoint {b : Point} (endAt : b.index = n+1) (valid : b.valid z)
    (ready : Prefix fmt z w n d)
    (x : Bounded fmt b.value.re (b.error + credit fmt (w b.index) d) (w b.index).re)
    (y : Bounded fmt b.value.im (b.error + credit fmt (w b.index) d) (w b.index).im) :
    Prefix fmt z w b.index d := by
  have rx : |b.value.re-(z b.index).re| ≤ b.error := by
    simpa using (Complex.abs_re_le_norm _).trans valid
  have ry : |b.value.im-(z b.index).im| ≤ b.error := by
    simpa using (Complex.abs_im_le_norm _).trans valid
  rw [endAt] at rx ry x y ⊢
  exact ready.append (.general rx x) (.general ry y)

/-- Once a length is admitted its discount is immutable. The global
prefix needs only the greatest discount of the source rows it contains.
This is the inductive step even if the source itself used interpolation. -/
theorem Prefix.promote {P : Profile} (prior : Prefix fmt z w s d)
    (snapshot : Prefix fmt z w (p-1) e)
    (copy : ∀ j, 1 ≤ j → j < p → w (s+j) = w j)
    (variation : ∀ j, 1 ≤ j → j < p → ‖z (s+j)-z j‖ ≤ P.variation j)
    (paid : ∀ j, 1 ≤ j → j < p → P.variation j + credit fmt (w j) (e+k) ≤
      credit fmt (w j) e) : Prefix fmt z w (s+(p-1)) (max d (e+k)) := by
  intro i pos hi
  rcases le_or_gt i s with old | fresh
  · exact prior.weaken le_rfl (le_max_left _ _) i pos old
  let j := i-s
  have jp : 1 ≤ j := by unfold j; omega
  have last : j < p := by unfold j; omega
  have diff := variation j jp last
  rw [norm_sub_rev] at diff
  have realShift : |(z j).re-(z (s+j)).re| ≤ P.variation j := by
    simpa using (Complex.abs_re_le_norm _).trans diff
  have imagShift : |(z j).im-(z (s+j)).im| ≤ P.variation j := by
    simpa using (Complex.abs_im_le_norm _).trans diff
  have room : P.variation j + credit fmt (w j) (max d (e+k)) ≤ credit fmt (w j) e :=
    (add_le_add le_rfl (credit_mono (le_max_right _ _))).trans (paid j jp last)
  obtain ⟨x,y⟩ := snapshot j jp (by omega)
  rw [show i = s+j by unfold j; omega, copy j jp last]
  exact ⟨x.transfer ((add_le_add realShift le_rfl).trans room),
    y.transfer ((add_le_add imagShift le_rfl).trans room)⟩

/-- A sibling jump from the same snapshot cannot compound the loss.
Only a copy of a copy requires another charge against this bound. -/
theorem siblings (d e k : ℕ) : max (max d (e+k)) (e+k) = max d (e+k) := by omega

variable {t : FullReference} {choice : Choice} {a b : Point} {es : List Engine}

/-- The reusable part of a length. A scan and two scalar discounts
suffice independently of the number and shape of its child passages.
'paid' is checked against the frozen discount, never the live cursor. -/
structure Snapshot (t : FullReference) (fmt : SampleConversion.Format) (w : ℕ → ℂ)
    (p e k : ℕ) where
  saved : Prefix fmt t.z w (p-1) e
  profile : Profile
  radius : ℝ
  pos : 0 < radius
  scan : Scanned profile t.z radius t.noise p
  paid : ∀ j, 1 ≤ j → j < p → profile.variation j + credit fmt (w j) (e+k) ≤
    credit fmt (w j) e
  safe : ∀ j, 1 ≤ j → j < p → profile.upper j + profile.variation j ≤ 4

variable {snap : Snapshot t fmt w p e k}

/-- Reconstruct a genuine observation pair from two archived states.
Both may be endpoints of earlier interpolation, potentially at different
lengths and arithmetic precisions. The path premise supplies the errors
without assuming a particular source engine for either observation.
'past' prohibits circular use of the proposed endpoint. -/
theorem Snapshot.observation (snap : Snapshot t fmt w p e k) {left right : List Engine}
    {l r : ℕ} {u : ℂ} {ρ : ℝ} (input : Path choice t fmt w a left l)
    (output : Path choice t fmt w b right r)
    (pair : b.index = a.index + p) (past : b.index ≤ s)
    (through : s ≤ t.last) (inside : ‖t.z s‖ ≤ 4)
    (square : ‖u-a.value*a.value‖ ≤ ρ)
    (near : ‖u‖ + (ρ+(2*‖a.value‖+a.error)*a.error) < snap.radius/2) :
    ‖b.value-block t.c.value u p‖ ≤ b.error +
      (snap.profile.slope p * (ρ+(2*‖a.value‖+a.error)*a.error) + snap.profile.floor p) := by
  have valid := (output.valid (past.trans through)).center
  rw [Point.valid, pair] at valid
  exact ReturnMapNodes.observation snap.scan (t.before through inside)
    (show a.index + p ≤ s by omega) (input.valid (by omega)).center square near valid

/-- Input and endpoint checks specific to one use of a snapshot.
There is no premise that the future true trajectory agrees with any
of the copied words or with the proposed high precision endpoint. -/
structure Application (snap : Snapshot t fmt w p e k) (a b : Point) where
  next : b.index = a.index+p
  past : p ≤ a.index
  fits : b.index ≤ t.last
  copy : ∀ j, 1 ≤ j → j < p → w (a.index+j) = w j
  safe : ‖a.value‖ + a.error ≤ 4
  u : ℂ
  rounding : ℝ
  square : ‖u-a.value*a.value‖ ≤ rounding
  small : ‖u‖ + (rounding + (2*‖a.value‖+a.error)*a.error) < snap.radius/2
  nodes : Finset ℂ
  zero : 0 ∈ nodes
  inside : ∀ i ∈ nodes, ‖i‖ ≤ snap.radius/2
  arithmetic : ℝ
  data : Accumulate (fun v => block t.c.value v p) nodes u (nodes.erase 0) b.value arithmetic
  added : ℝ
  analytic : ReturnMapRadius.Allowance snap.profile p snap.radius nodes u arithmetic added
  budget : ℝ
  preserve : added < budget
  total : added + (snap.profile.slope p * (rounding + (2*‖a.value‖+a.error)*a.error) +
    snap.profile.floor p) ≤ b.error
  real : Bounded fmt b.value.re b.error (w b.index).re
  imag : Bounded fmt b.value.im b.error (w b.index).im

/-- Derive the original jump interface with no fresh-margin assumption
on a single copied component. -/
def Application.jump (trial : Application snap a b) :
    Jump fmt t.c.value t.z w t.noise a b p where
  next := trial.next
  past := trial.past
  profile := snap.profile
  R := snap.radius
  positive := snap.pos
  scan := snap.scan
  margin j := credit fmt (w j) e
  room j lo hi := (le_add_of_nonneg_right (credit_pos _ _ _).le).trans (snap.paid j lo hi)
  reserved := by
    intro j lo hi
    rw [trial.copy j lo hi]
    exact snap.saved j lo (by omega)
  t := trial.u
  round := trial.rounding
  square := trial.square
  small := trial.small
  nodes := trial.nodes
  zero := trial.zero
  inside := trial.inside
  arithmetic := trial.arithmetic
  data := trial.data
  added := trial.added
  analytic := trial.analytic
  budget := trial.budget
  preserve := trial.preserve
  total := trial.total
  real := trial.real
  imag := trial.imag

theorem Application.accept (trial : Application snap a b)
    (prior : Path choice t fmt w a es n) : Path choice t fmt w b es (n+p) :=
  .interpolation prior trial.jump ⟨trial.safe,snap.safe⟩

/-- The stop can precede the accepted endpoint. The ordinary iteration
count and the continuation point are unchanged in this case. -/
theorem Application.partial (trial : Application snap a b) (before : i < b.index) :
    Fragment t fmt w a i :=
  .interpolation trial.jump ⟨trial.safe,snap.safe⟩ trial.fits before

/-- Extend the prefix invariant through all interiors. The entry disk
and the finite trace come from the ordinary path, not a replay of the
skipped segment. This snapshot can already feed a new length b.index,
even when a separate endpoint reserve check fails. -/
theorem Application.promote (trial : Application snap a b)
    (prior : Path choice t fmt w a es n) (ready : Prefix fmt t.z w a.index d) :
    Prefix fmt t.z w (b.index-1) (max d (e+k)) := by
  have next := trial.next
  have room := trial.fits
  have pos := snap.scan.positive
  have state := (prior.valid (by omega)).center
  have earlier := t.before (by omega : a.index ≤ t.last) ((from_center state).trans trial.safe)
  have run := trial.jump.extend ⟨trial.safe,snap.safe⟩ t.source earlier room state
  obtain ⟨inside,half,err⟩ := observed_square state trial.square trial.small
  have disks := snap.scan.disks run next.symm.le inside
    (half.trans (by linarith only [snap.pos])) err
  rw [show b.index-1 = a.index+(p-1) by omega]
  exact ready.promote snap.saved trial.copy (fun j lo hi => (disks j lo hi.le).interior) snap.paid

theorem Application.continuePrefix (trial : Application snap a b)
    (prior : Path choice t fmt w a es n) (ready : Prefix fmt t.z w a.index d)
    (x : Bounded fmt b.value.re (b.error+credit fmt (w b.index) (max d (e+k))) (w b.index).re)
    (y : Bounded fmt b.value.im (b.error+credit fmt (w b.index) (max d (e+k))) (w b.index).im) :
    Prefix fmt t.z w b.index (max d (e+k)) := by
  have pos := snap.scan.positive
  have next := trial.next
  exact (trial.promote prior ready).endpoint (by omega)
    ((trial.accept prior).valid trial.fits).center x y

/-- The supplied stop is the existing driver's first decision on this
word stream. The same publication goes through contract and end_to_end
without changing the starting engine or its guard precision. -/
def Application.complete (trial : Application snap a b)
    (prior : Path choice t fmt w a es n) (driver : HybridPublication.Driver)
    (format : driver.format = fmt) (zero : w 0 = 0)
    (inside : (driver.bounded w).entered ≤ b.index)
    (live : (driver.bounded w).reason ≠ .cancelled) : Completed choice where
  t := t
  d := driver
  w := w
  zero := zero
  finalPoint := b
  engines := es
  mapped := n+p
  path := by rw [format]; exact trial.accept prior
  last := trial.fits
  through := inside.trans trial.fits
  fragment := fun i lo hi => by omega
  live := live

/-- A partial block delivers only the interiors before the stop.
In particular it earns no credit for the unissued suffix. -/
def Application.stopped (trial : Application snap a b)
    (prior : Path choice t fmt w a es n) (driver : HybridPublication.Driver)
    (format : driver.format = fmt) (zero : w 0 = 0)
    (inside : (driver.bounded w).entered < b.index)
    (live : (driver.bounded w).reason ≠ .cancelled) : Completed choice where
  t := t
  d := driver
  w := w
  zero := zero
  finalPoint := a
  engines := es
  mapped := n
  path := by rw [format]; exact prior
  last := by have := trial.next; have := trial.fits; omega
  through := inside.le.trans trial.fits
  fragment := by
    intro i _ hi
    rw [format]
    exact trial.partial (hi.trans_lt inside)
  live := live

/-- A rejected proposed length has no effect on the previous cursor,
its smaller candidates, or the endpoint used in the next attempt. The
first accepted length wins. None represents ordinary continuation. -/
def firstFit {α : Type} : List (Option α) → Option α
  | [] => none
  | some x :: _ => some x
  | none :: xs => firstFit xs

theorem firstFit_after_rejections {α : Type} (rejected : List (Option α))
    (no : ∀ attempt ∈ rejected, attempt = none) (remaining : List (Option α)) :
    firstFit (rejected ++ remaining) = firstFit remaining := by
  induction rejected with
  | nil => rfl
  | cons x xs ih =>
    rw [no x (by simp), List.cons_append, firstFit]
    exact ih (fun a ha => no a (by simp [ha]))

/-- A stricter preference can suggest a better-conditioned node set.
Failure to find one must not erase a previously available proposal at
the same length. The output of either search is still just a proposal. -/
theorem preferred_proposal {α : Type} (tight ordinary : Option α) (usable : α → Prop)
    (strict_ok : ∀ a, tight = some a → usable a)
    (normal_ok : ∀ a, ordinary = some a → usable a) :
    (firstFit [tight, ordinary] = none ↔ tight = none ∧ ordinary = none) ∧
    (∀ a, firstFit [tight, ordinary] = some a → usable a) := by
  cases tight <;> cases ordinary <;> simp_all [firstFit]

/-- Denominators depend only on the nodes and target. The numerator
may instead wait for the common product. As long as each slot contains
its own result, computing those denominators in advance and in any
order gives exactly the same ordered fold, even for nonassociative
accumulation and order-sensitive error bounds. -/
theorem prepared_terms {ι D P W S : Type} (indices : List ι)
    (denom ready : ι → D) (product : P) (finish : ι → D → P → W)
    (add : S → W → S) (initial : S) (valid : ∀ i ∈ indices, ready i = denom i) :
    (indices.map (fun i => finish i (ready i) product)).foldl add initial =
    (indices.map (fun i => finish i (denom i) product)).foldl add initial := by
  have terms : indices.map (fun i => finish i (ready i) product) =
      indices.map (fun i => finish i (denom i) product) :=
    List.map_congr_left (fun i hi => by rw [valid i hi])
  rw [terms]

/-- When a product and the independent denominators are both needed,
overlap saves exactly the shorter duration if processors are available.
The actual gain must also pay for starting the jobs and any contention. -/
theorem preparation_overlap (product denominators : ℕ) :
    max product denominators + min product denominators = product + denominators := by omega

/-- A newly saved prefix only depends on shorter lengths. The binary
slot is immutable. Its predecessors therefore occupy strictly lower
slots, even if the run has made billions of applications. -/
theorem slot_discount (e : ℕ → ℕ) (source : ∀ i, e i = 0 ∨
    ∃ j < i, ∃ charge ≤ 53, e i ≤ e j + charge) (i : ℕ) : e i ≤ 53*i := by
  induction i using Nat.strong_induction_on with
  | ind i ih =>
    rcases source i with empty | ⟨j,lt,k,small,paid⟩
    · omega
    · have := ih j lt
      omega

/-- At most one scan per binary slot. Empty and rejected lengths cost
at most the same bound. No constant-time random access memory is
assumed and scanner work is separate from endpoint fitting. -/
theorem scan_work (rows : ℕ → ℕ) (slots : ℕ) (cap : ∀ i < slots, rows i < 2^(i+1)) :
    (∑ i ∈ Finset.range slots, rows i) + 2 ≤ 2^(slots+1) := by
  induction slots with
  | zero => simp
  | succ n ih =>
    have before := ih (fun i hi => cap i (by omega))
    have here := cap n (by omega)
    rw [Finset.sum_range_succ, pow_succ 2 (n+1)]
    omega

theorem linear_scan (rows : ℕ → ℕ) (largest : 2^k ≤ n)
    (cap : ∀ i < k+1, rows i < 2^(i+1)) :
    (∑ i ∈ Finset.range (k+1), rows i) < 4*n := by
  have total := scan_work rows (k+1) cap
  rw [pow_succ 2 (k+1),pow_succ 2 k] at total
  omega

/-- Each length has its own frozen interior. Completed applications
can alternate lengths freely, but each endpoint must be observed only
after applying its interior. These are exact-real proposals. The native
outward operations can regroup rounding without changing a certificate. -/
theorem sparse_forecast (q : Forecast)
    (blocks : List (List (ℝ × ℝ) × (ℝ × ℝ))) :
    (blocks.flatMap (fun b => b.1 ++ [b.2])).foldl Forecast.step q =
      blocks.foldl (fun state b =>
        (state.append (b.1.foldl Forecast.step Forecast.identity)).step b.2) q := by
  induction blocks generalizing q with
  | nil => rfl
  | cons b rest ih =>
    simp only [List.flatMap_cons, List.foldl_append, List.foldl_cons, List.foldl_nil,
      Forecast.reuse, ih]

/-- The magnitude of a component whose mantissa is already at least
one excludes a return below the depth threshold. This test only avoids
a redundant upper norm while copying. It cannot admit a jump. -/
theorem visible_component {e depth : ℤ} {m z : ℝ}
    (unit : 1 ≤ |m|) (high : -depth ≤ e) (upper : |m| * (2:ℝ)^e ≤ z) :
    ¬ z < (2:ℝ)^(-depth) := by
  have bound := zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2) high
  exact not_lt_of_ge (bound.trans ((le_mul_of_one_le_left (by positivity) unit).trans upper))

/-- Credit only the incremental reduction. Shorter jumps that would
have taken place inside a promoted passage must be subtracted. Count
both trajectories' actual extra recurrence work, including lookahead
and any recovery. This is a work comparison, not a wall-clock claim. -/
theorem net_gain {old new : Completed choice}
    (matched : old.publish.stop.entered = new.publish.stop.entered)
    (oldEnd : old.finalPoint.index ≤ old.publish.stop.entered)
    (newEnd : new.finalPoint.index ≤ new.publish.stop.entered)
    {oldWork newWork oldExtra newExtra : ℕ}
    (oldCharge : oldWork = old.engines.length + oldExtra)
    (newCharge : newWork = new.engines.length + newExtra) :
    let oldSkips := old.mapped + (old.publish.stop.entered-old.finalPoint.index)
    let newSkips := new.mapped + (new.publish.stop.entered-new.finalPoint.index)
    newWork < oldWork ↔ oldSkips + newExtra < newSkips + oldExtra := by
  have oldCount := (old.net oldEnd oldCharge).1
  have newCount := (new.net newEnd newCharge).1
  dsimp only
  omega

/-- Link the native exponent subtraction to the real allowance. -/
theorem credit_exponent (fmt : SampleConversion.Format) (u : ℂ) (d : ℕ) :
    credit fmt u d = (2:ℝ) ^ (min (SampleConversion.exponent u.re)
      (SampleConversion.exponent u.im) - digits fmt - 5 - (d:ℤ)) := by
  rw [credit, zpow_sub₀ (by norm_num : (2:ℝ) ≠ 0) _ (d:ℤ), zpow_natCast]

/-- A fast comparison is a new observation against the *current*
trajectory, even if its prediction came from a copy. Both integers
must be normalized at the exponents of the words actually published. -/
theorem Prefix.fast (prior : Prefix fmt z w n d) {x y ex ey : ℝ}
    (rx : |x-(z (n+1)).re| ≤ ex) (ry : |y-(z (n+1)).im| ≤ ey)
    (gx : PrefixWindow fmt x ex (w (n+1)).re)
    (gy : PrefixWindow fmt y ey (w (n+1)).im)
    (qx : SampleConversion.exponent (w (n+1)).re = gx.e)
    (qy : SampleConversion.exponent (w (n+1)).im = gy.e) :
    Prefix fmt z w (n+1) d := by
  have unit (e : ℤ) : (2:ℝ)^(e-digits fmt)/32 = 2^(e-digits fmt-5) := by
    rw [zpow_sub₀ (by norm_num : (2:ℝ) ≠ 0) (e-digits fmt)]
    norm_num
  refine prior.append (.fast rx gx ?_) (.fast ry gy ?_)
  · rw [credit_exponent, qx, qy, unit]
    exact zpow_le_zpow_right₀ (by norm_num) (by omega)
  · rw [credit_exponent, qx, qy, unit]
    exact zpow_le_zpow_right₀ (by norm_num) (by omega)

/-- With the known zero node, noisy observations and a rounded
calculation, bound the endpoint relative to the true continuation.
Each measured ordinate error is weighted separately. Coincident
or ill-conditioned observations cannot be justified by the analytic
remainder alone. -/
theorem measured_endpoint {xs : Finset ℂ} {target proposed truth : ℂ}
    {sample f : ℂ → ℂ} {err : ℂ → ℝ} {rounding analytic inherited : ℝ}
    (observed : ∀ i ∈ xs, ‖sample i-f i‖ ≤ err i)
    (computed : ‖proposed-interpolate xs sample target‖ ≤ rounding)
    (model : ‖f target-interpolate xs f target‖ ≤ analytic)
    (transport : ‖f target-truth‖ ≤ inherited) :
    ‖proposed-truth‖ ≤ rounding + (∑ i ∈ xs, ‖weight xs i target‖ * err i) +
      analytic + inherited := by
  have diff := ReturnMapNodes.data_bound (t := target) observed
  have fit := (norm_add_le _ _).trans (add_le_add computed diff)
  rw [sub_add_sub_cancel] at fit
  rw [norm_sub_rev] at model
  have node := (norm_add_le _ _).trans (add_le_add fit model)
  rw [sub_add_sub_cancel] at node
  have result := (norm_add_le _ _).trans (add_le_add node transport)
  rwa [sub_add_sub_cancel] at result

/-- The native quotient uses a common origin. Each nonzero term
therefore pays for the uncertainty of *both* measured ordinates.
This applies to any set returned by the proposal search. -/
theorem centered_data {xs : Finset ℂ} {target : ℂ} {sample f : ℂ → ℂ}
    {err : ℂ → ℝ} (zero : (0:ℂ) ∈ xs)
    (observed : ∀ i ∈ xs, ‖sample i - f i‖ ≤ err i) :
    ‖interpolate xs sample target - interpolate xs f target‖ ≤
      err 0 + ∑ i ∈ xs.erase 0, ‖weight xs i target‖ * (err i + err 0) := by
  rw [centered_zero zero, centered_zero zero f, add_sub_add_comm, ← Finset.sum_sub_distrib]
  refine (norm_add_le _ _).trans (add_le_add (observed _ zero)
    ((norm_sum_le _ _).trans (Finset.sum_le_sum fun i hi => ?_)))
  rw [← mul_sub, norm_mul, sub_sub_sub_comm]
  exact mul_le_mul_of_nonneg_left ((norm_sub_le _ _).trans
    (add_le_add (observed i (Finset.mem_of_mem_erase hi)) (observed _ zero))) (norm_nonneg _)

/-- The proposal estimates one maximum: remainder, zero observation
and each weighted ordinate separately. For k nonzero nodes the exact
analog of that maximum pays at most 2(k+1) copies. Reserving
size(k)+2 places covers this and an equal arithmetic allowance.
The machine logarithms are estimates. The outward evaluation must
independently check the whole bill including the actual rounding. -/
theorem proposal_room {xs : Finset ℂ} {target : ℂ}
    {err : ℂ → ℝ} {analytic peak rounding limit : ℝ}
    (count : (xs.erase 0).card = k)
    (nn : 0 ≤ peak) (tail : analytic ≤ peak) (base : err 0 ≤ peak)
    (data : ∀ i ∈ xs.erase 0, ‖weight xs i target‖ * max (err i) (err 0) ≤ peak)
    (round : rounding ≤ 2 * ((k:ℝ)+1) * peak)
    (room : (2:ℝ)^(k.size+2) * peak < limit) :
    rounding + analytic + (err 0 +
      ∑ i ∈ xs.erase 0, ‖weight xs i target‖ * (err i + err 0)) < limit := by
  have total : (∑ i ∈ xs.erase 0, ‖weight xs i target‖ * (err i + err 0)) ≤
      (k:ℝ) * (2 * peak) := by
    rw [← count, ← nsmul_eq_mul, ← Finset.sum_const]
    refine Finset.sum_le_sum fun i hi => ?_
    have one := (mul_le_mul_of_nonneg_left (le_max_left (err i) (err 0))
      (norm_nonneg (weight xs i target))).trans (data i hi)
    have two := (mul_le_mul_of_nonneg_left (le_max_right (err i) (err 0))
      (norm_nonneg (weight xs i target))).trans (data i hi)
    rw [mul_add, two_mul]
    exact add_le_add one two
  have bound : (k:ℝ) + 1 ≤ (2:ℝ)^k.size := by
    exact_mod_cast Nat.succ_le_of_lt (Nat.lt_size_self k)
  rw [pow_add] at room
  linarith only [round, tail, base, total, mul_le_mul_of_nonneg_right bound nn, room]

/-- Adding a node j multiplies the weight at x by ‖t-j‖/‖x-j‖.
In an outward excursion no later node satisfying the separation below
can undo an overspend at x. Only the exact data charge is monotone.
Neither the analytic remainder nor the signed interpolation error is. -/
theorem outward_extension {xs ys : Finset ℂ} {x t : ℂ}
    (extendsSet : xs ⊆ ys) (member : x ∈ xs)
    (outward : ∀ j ∈ ys, j ∉ xs → ‖x‖ + 2 * ‖j‖ ≤ ‖t‖) :
    ‖weight xs x t‖ ≤ ‖weight ys x t‖ := by
  rw [ReturnMapNodes.weight_norm, ReturnMapNodes.weight_norm]
  refine Finset.prod_le_prod_of_subset_of_one_le₀ (Finset.erase_subset_erase x extendsSet)
    (fun _ _ => by positivity) ?_
  intro j hj fresh
  obtain ⟨ne,mem⟩ := Finset.mem_erase.mp hj
  have old : j ∉ xs := fun h => fresh (Finset.mem_erase.mpr ⟨ne,h⟩)
  have pos : 0 < ‖x-j‖ := norm_pos_iff.mpr (sub_ne_zero.mpr (fun eq => old (eq ▸ member)))
  rw [one_le_div pos]
  linarith only [outward j mem old, norm_sub_le x j, norm_sub_norm_le t j]

/-- A larger order never reduces the padding in the proposal screen.
With the indicated geometry, a prefix whose weighted data charge at
one node is too large cannot pass that screen by adding more nodes.
A second ordering may therefore try a different subset earlier. -/
theorem prefix_obstruction {xs ys : Finset ℂ} {x t : ℂ}
    (extendsSet : xs ⊆ ys) (member : x ∈ xs)
    (outward : ∀ j ∈ ys, j ∉ xs → ‖x‖ + 2 * ‖j‖ ≤ ‖t‖)
    {err budget : ℝ} {a b : ℕ} (nn : 0 ≤ err) (pad : a ≤ b)
    (over : budget ≤ (2:ℝ)^a * (‖weight xs x t‖ * err)) :
    budget ≤ (2:ℝ)^b * (‖weight ys x t‖ * err) := by
  exact over.trans (mul_le_mul (pow_le_pow_right₀ (by norm_num) pad)
    (mul_le_mul_of_nonneg_right (outward_extension extendsSet member outward) nn)
    (by positivity) (by positivity))

/-- Spending b fewer bits of a child's conditioning allowance permits
up to 2^b further amplification of its *new* error in a larger fit.
Previously inherited uncertainty still participates in centered_data.
A tighter proposal does not turn the estimates into certificates. -/
theorem training_reserve {extra saved : ℕ} (within : saved ≤ extra)
    {initial amplification loss : ℝ} (scale : 0 ≤ initial) (nn : 0 ≤ amplification)
    (amp : amplification ≤ (2:ℝ)^saved)
    (child : loss ≤ initial * (2:ℝ)^(extra-saved)) :
    amplification * loss ≤ initial * (2:ℝ)^extra := by
  refine ((mul_le_mul_of_nonneg_left child nn).trans
    (mul_le_mul_of_nonneg_right amp (by positivity))).trans_eq ?_
  rw [mul_left_comm, ← pow_add, Nat.add_sub_of_le within]

/-- Why protect the first traversal? In an outward excursion starting
from the smallest nonzero node, even a well separated first observation
can be strongly amplified. The zero factor is exact. For all other
factors the numerator is at least half the target magnitude and the
gap is at most twice the corresponding node magnitude. Arrival order
alone does not imply the hypotheses or rank nodes by accuracy. -/
theorem early_weight {xs : Finset ℂ} {x t : ℂ} (zero : (0:ℂ) ∈ xs)
    (node : x ∈ xs.erase 0)
    (smallest : ∀ j ∈ xs.erase 0, ‖x‖ ≤ ‖j‖)
    (outward : ∀ j ∈ xs, 2 * ‖j‖ ≤ ‖t‖) :
    (‖t‖ / ‖x‖) * ∏ j ∈ (xs.erase x).erase 0, ‖t‖ / (4 * ‖j‖) ≤
      ‖weight xs x t‖ := by
  have nz := (Finset.mem_erase.mp node).1
  have origin : (0:ℂ) ∈ xs.erase x := Finset.mem_erase.mpr ⟨Ne.symm nz,zero⟩
  rw [ReturnMapNodes.weight_norm, ← Finset.mul_prod_erase _ _ origin, sub_zero, sub_zero]
  refine mul_le_mul_of_nonneg_left
    (Finset.prod_le_prod₀ (fun j _ => by positivity) ?_) (by positivity)
  intro j hj
  obtain ⟨nonzero,other⟩ := Finset.mem_erase.mp hj
  obtain ⟨diff,mem⟩ := Finset.mem_erase.mp other
  have sep := norm_pos_iff.mpr (sub_ne_zero.mpr (Ne.symm diff))
  have near := smallest j (Finset.mem_erase.mpr ⟨nonzero,mem⟩)
  have lo : ‖t‖ ≤ 2 * ‖t-j‖ := by
    have tri := norm_sub_norm_le t j
    linarith only [tri, outward j mem]
  have hi : ‖x-j‖ ≤ 2 * ‖j‖ := by
    linarith only [near,norm_sub_le x j]
  have pos := norm_pos_iff.mpr nonzero
  rw [div_le_div_iff₀ (by positivity) sep]
  exact (mul_le_mul lo hi sep.le (by positivity)).trans_eq (by ring)

/-- A lower bound for the worst weight in *any* proposed subset with
at least three nonzero observations. All but one input lag the target by
the stronger factor h. Even if the exceptional input is the smallest,
a second small node remains. Use it twice, once to control the minimum
and once in the product. A third node costs at least l/4. -/
theorem separated_weight {xs : Finset ℂ} {t exceptional : ℂ} {h l : ℝ}
    (zero : (0:ℂ) ∈ xs) (count : 3 ≤ (xs.erase 0).card)
    (wide : 4 ≤ l) (strong : l ≤ h)
    (far : ∀ j ∈ xs, l * ‖j‖ ≤ ‖t‖)
    (farther : ∀ j ∈ xs, j ≠ exceptional → h * ‖j‖ ≤ ‖t‖) :
    ∃ x ∈ xs.erase 0, h * ((h/4) * (l/4)) ≤ ‖weight xs x t‖ := by
  obtain ⟨x, hx, least⟩ := (xs.erase 0).exists_min_image (fun j => ‖j‖)
    (Finset.card_pos.mp (by omega))
  have others : 2 ≤ ((xs.erase x).erase 0).card := by
    rw [Finset.erase_right_comm, Finset.card_erase_of_mem hx]
    omega
  have more : 0 < (((xs.erase x).erase 0).erase exceptional).card :=
    lt_of_lt_of_le (by omega : 0 < ((xs.erase x).erase 0).card - 1)
      Finset.pred_card_le_card_erase
  obtain ⟨y, hy⟩ := Finset.card_pos.mp more
  obtain ⟨ordinary, mem⟩ := Finset.mem_erase.mp hy
  have outward (j) (hj : j ∈ xs) : 2 * ‖j‖ ≤ ‖t‖ :=
    (mul_le_mul_of_nonneg_right (by linarith : 2 ≤ l) (norm_nonneg _)).trans (far _ hj)
  have scale : 0 ≤ h := by linarith
  have y0 := norm_pos_iff.mpr (Finset.mem_erase.mp mem).1
  have ym := Finset.mem_of_mem_erase (Finset.mem_of_mem_erase mem)
  have xy := least y (Finset.mem_erase.mpr ⟨(Finset.mem_erase.mp mem).1,ym⟩)
  have small := farther y ym ordinary
  have xbound : h ≤ ‖t‖ / ‖x‖ :=
    (le_div_iff₀ (norm_pos_iff.mpr (Finset.mem_erase.mp hx).1)).mpr
      ((mul_le_mul_of_nonneg_left xy scale).trans small)
  have ybound : h/4 ≤ ‖t‖ / (4 * ‖y‖) := by
    rw [le_div_iff₀ (by positivity)]
    exact le_trans (by apply le_of_eq; ring) small
  have lo : 1 ≤ l/4 := by linarith
  have rest : l/4 ≤ ∏ j ∈ ((xs.erase x).erase 0).erase y, ‖t‖ / (4 * ‖j‖) := by
    have left : (((xs.erase x).erase 0).erase y).card ≠ 0 := by
      rw [Finset.card_erase_of_mem mem]
      omega
    refine (le_self_pow₀ lo left).trans ?_
    rw [← Finset.prod_const]
    refine Finset.prod_le_prod₀ (fun _ _ => zero_le_one.trans lo) ?_
    intro j hj
    obtain ⟨nz, jx⟩ := Finset.mem_erase.mp (Finset.mem_of_mem_erase hj)
    have pos := norm_pos_iff.mpr nz
    rw [le_div_iff₀ (by positivity)]
    exact le_trans (by apply le_of_eq; ring) (far j (Finset.mem_of_mem_erase jx))
  refine ⟨x, hx, le_trans ?_ (early_weight zero hx least outward)⟩
  rw [← Finset.mul_prod_erase _ _ mem]
  exact mul_le_mul xbound (mul_le_mul ybound rest (zero_le_one.trans lo) (by positivity))
    (mul_nonneg (by positivity) (zero_le_one.trans lo)) (by positivity)

/-- An order-independent obstruction for a given bank of observations.
The selector models a centered fit by the largest individual data charge
and a separate analytic allowance. When few factors cannot reduce the
latter enough and more would amplify the base uncertainty too much,
even an exhaustive search of this bank fails this sufficient test.
Neither the actual error nor alternative representations are bounded
from below by this result. -/
theorem proposal_obstruction {xs : Finset ℂ} {t exceptional : ℂ}
    {h l R V B r : ℝ} {err : ℂ → ℝ}
    (zero : (0:ℂ) ∈ xs) (wide : 4 ≤ l) (strong : l ≤ h)
    (far : ∀ j ∈ xs, l * ‖j‖ ≤ ‖t‖)
    (farther : ∀ j ∈ xs, j ≠ exceptional → h * ‖j‖ ≤ ‖t‖)
    (radius : 0 < R) (variation : 0 ≤ V) (base : 0 ≤ err 0)
    (small : 0 ≤ r) (unit : r ≤ 1) (ratio : r * R ≤ ‖t‖)
    (few : B ≤ V * r^3) (many : B ≤ h * ((h/4) * (l/4)) * err 0) :
    B ≤ V * (∏ j ∈ xs, 2 * ‖t-j‖ / R) ∨
    ∃ x ∈ xs.erase 0, B ≤ ‖weight xs x t‖ * max (err x) (err 0) := by
  by_cases count : 3 ≤ (xs.erase 0).card
  · obtain ⟨x,hx,amp⟩ := separated_weight zero count wide strong far farther
    exact Or.inr ⟨x,hx,many.trans (mul_le_mul amp (le_max_right _ _) base (norm_nonneg _))⟩
  have card : xs.card ≤ 3 := by
    have eq := Finset.card_erase_add_one zero
    omega
  refine Or.inl (few.trans (mul_le_mul_of_nonneg_left
    ((pow_le_pow_of_le_one small unit card).trans ?_) variation))
  rw [← Finset.prod_const]
  refine Finset.prod_le_prod₀ (fun _ _ => small) ?_
  intro j hj
  rw [le_div_iff₀ radius]
  have half := (mul_le_mul_of_nonneg_right (by linarith : 2 ≤ l) (norm_nonneg j)).trans (far j hj)
  linarith only [ratio, half, norm_sub_norm_le t j]

/-- An application may withhold a looser child proposal to protect the
first measurement of a longer return. Charge its entire length when it
is declined, even if a shorter map immediately replaces it. Only
interiors already issued before the parent's frozen end pay for this.
The account is shared by all parents and cannot spend the same row twice. -/
def withhold (earned spent length : ℕ) : Bool := decide (length ≤ earned - spent)

theorem within_prefix {earned spent length : ℕ} (pos : 0 < length) :
    withhold earned spent length = true ↔ spent + length ≤ earned := by
  simp only [withhold, decide_eq_true_eq]
  omega

/-- A declining proposal consumes a new interval of earned positions.
Both the interval and its endpoint fit under the same machine counter
whenever the previously published count does. -/
theorem disjoint_charge {earned spent length limit : ℕ} (pos : 0 < length)
    (allow : withhold earned spent length = true) (published : earned ≤ limit) :
    spent < spent + length ∧ spent + length ≤ earned ∧ spent + length ≤ limit ∧
    ∀ i, i < spent → ¬ (spent ≤ i ∧ i < spent + length) := by
  have le := (within_prefix pos).mp allow
  refine ⟨by omega,le,le.trans published,?_⟩
  intro i h
  omega

/-- At any point a list of declined lengths is bounded by the total
number of issued interiors. The individual snapshots need not be
monotone, so this covers interleaving several open parents. -/
theorem charged_prefix (events : List (ℕ × ℕ)) {issued start : ℕ} (base : start ≤ issued)
    (eligible : ∀ before e after, events = before ++ e :: after →
      e.1 ≤ issued ∧ 0 < e.2 ∧
      withhold e.1 (start + (before.map Prod.snd).sum) e.2 = true) :
    start + (events.map Prod.snd).sum ≤ issued := by
  induction events generalizing start with
  | nil => simpa
  | cons head tail ih =>
    obtain ⟨bound,pos,h⟩ := eligible [] head tail rfl
    simp only [List.map_nil, List.sum_nil, Nat.add_zero] at h
    have ok := ((within_prefix pos).mp h).trans bound
    rw [List.map_cons, List.sum_cons, ← Nat.add_assoc]
    apply ih ok
    intro before e after he
    have ready := eligible (head :: before) e after (by simp [he])
    simpa only [List.map_cons,List.sum_cons,Nat.add_assoc] using ready

/-- A single interval [s,s+p) per length cannot subject an unbounded
sequence of passages to the stricter child proposal. Count positions
with multiplicity across slots so overlap cannot invalidate the bound.
The cost of replacing one missed jump still depends on the engine. -/
theorem protected_span (length starts : ℕ → ℕ) (largest : 2^k ≤ n)
    (cap : ∀ i < k+1, length i < 2^(i+1)) :
    (∑ i ∈ Finset.range (k+1), ((starts i + length i) - starts i)) < 4*n := by
  simpa only [Nat.add_sub_cancel_left] using linear_scan length largest cap

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapHierarchy
