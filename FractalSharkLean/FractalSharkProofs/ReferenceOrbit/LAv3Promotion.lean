module

public import FractalSharkProofs.ReferenceOrbit.LAv3Adaptive
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open LAv2Handoff
namespace Promotion

/-- Three low bits for length. The high bits encode an upward power of
two in units of 2^-30. Zero length always requests the original row. -/
def pack (len : ℕ) (threshold : ℤ) : UInt8 :=
  let code := (threshold-1).toNat.log2+1
  if 0 < len ∧ len ≤ 7 ∧ (2:ℤ)^353 < threshold ∧ threshold ≤ 2^385 then
    (8*(code-354) + len).toUInt8
  else 0

def span (b : UInt8) := b.toNat % 8
def bound (b : UInt8) : ℤ := 2^(354+b.toNat/8)

theorem decoded {len : ℕ} {t : ℤ} (h : span (pack len t) ≠ 0) :
    span (pack len t) = len ∧ t ≤ bound (pack len t) := by
  unfold pack at *
  split at h
  · rename_i ok
    rw [ite_eq_left ok]
    let n := (t-1).toNat
    have hn : n ≠ 0 := by unfold n; omega
    have lo : 353 ≤ n.log2 := Nat.le_log2 hn |>.mpr (by unfold n; omega)
    have hi : n.log2 < 385 := Nat.log2_lt hn |>.mpr (by unfold n; omega)
    have upper : n < 2^(n.log2+1) := Nat.lt_log2_self
    let k := n.log2+1-354
    have byte : (8*k+len).toUInt8.toNat = 8*k+len := by
      change (8*k+len) % 256 = 8*k+len
      unfold k
      omega
    change (8*k+len).toUInt8.toNat % 8 = len ∧ t ≤ (2:ℤ)^(354+(8*k+len).toUInt8.toNat/8)
    rw [byte,show 354+(8*k+len)/8 = n.log2+1 by unfold k; omega]
    constructor
    · omega
    · have hc : (n:ℤ) < (2:ℤ)^(n.log2+1) := by exact_mod_cast upper
      have ht : (n:ℤ) = t-1 := by unfold n; omega
      omega
  · exact False.elim (h rfl)

theorem disabled (len : ℕ) (t : ℤ)
    (bad : len = 0 ∨ 7 < len ∨ t ≤ 2^353 ∨ 2^385 < t) :
    span (pack len t) = 0 := by
  unfold pack
  split
  · omega
  · rfl

theorem footprint {fine total bytes : ℕ} (h : fine ≤ total) (w : 20 ≤ bytes) :
    100*fine ≤ 5*(total*bytes) := by
  have := Nat.mul_le_mul_left total w
  omega

/-- After a rejection, the raw stop is exactly the next parent cut.
The terminal cut has no sibling and can only trigger a reset. -/
theorem schedule {p : ScalarRebase.Prefix} {t : Table p} (g : LAv2Table.Generated t)
    {l j : ℕ} {r : Row} (pos : 0 < l) (top : l ≤ t.levels)
    (valid : j < (g.layout l).count) (hr : t.row l j = some r) :
    (g.layout l).cut j + r.length = (g.layout l).cut (j+1) := by
  obtain ⟨row,h,hl,_⟩ := g.rows l j pos top valid
  have eq := Option.some.inj (h.symm.trans hr)
  subst row
  rw [hl,Nat.add_sub_of_le ((g.layout l).adjacent _ valid).le]

theorem due {last : ℕ} (fine : LAv2Table.Partition last) {slot sibling stop : ℕ}
    (hs : slot < fine.count) (hj : sibling < fine.count) (align : fine.cut sibling = stop) :
    fine.cut slot = stop ↔ slot = sibling := by
  rw [← align]
  constructor
  · intro eq
    rcases lt_trichotomy slot sibling with h|h|h
    · exact False.elim ((fine.strict h hj.le).ne eq)
    · exact h
    · exact False.elim ((fine.strict h hs.le).ne eq.symm)
  · exact congrArg fine.cut

/-- Equivalence with the actual sibling lookup. A reset cancels the
event even at an exact cut. A terminal cut cannot match a readable
child and does not require looking up the sentinel as a row. -/
theorem sibling_event {p : ScalarRebase.Prefix} {t : Table p} (g : LAv2Table.Generated t)
    {l j child : ℕ} {r : Row} (pos : 0 < l) (top : l ≤ t.levels)
    (valid : j < (g.layout l).count) (hr : t.row l j = some r)
    (readable : child < (g.layout (l-1)).count) (reset : Bool) :
    (reset = false ∧ (g.layout (l-1)).cut child = (g.layout l).cut j + r.length) ↔
    (reset = false ∧ j+1 < (g.layout l).count ∧
      ∃ sibling, t.row l (j+1) = some sibling ∧ child = sibling.nextStageIndex) := by
  rw [schedule g pos top valid hr]
  by_cases next : j+1 < (g.layout l).count
  · obtain ⟨sib,hs,_,hslot,align⟩ := g.rows l (j+1) pos top next
    rw [due _ readable hslot align]
    simp [next,hs]
  · have term : j+1 = (g.layout l).count := by omega
    have early := (g.layout (l-1)).before_last readable
    rw [term,(g.layout l).terminal]
    simp [early.ne]

/-- Preparation is a function of the unchanged raw state, including
its native rounding. No equivalence with scalar CUDA arithmetic is used. -/
theorem reuse {p : ScalarRebase.Prefix} (t : Table p)
    (s u : Location t) (same : u.state = s.state) :
    t.prepared u.state = t.prepared s.state := congrArg t.prepared same

/-- A pending event is replaced on descent and discarded on reset.
Strictly increasing cuts prevent skipping the event inside a child. -/
theorem no_crossing {last : ℕ} (fine : LAv2Table.Partition last) {i j : ℕ}
    (hj : j ≤ fine.count) (before : fine.cut i < fine.cut j) (hi : i < fine.count) :
    fine.cut (i+1) ≤ fine.cut j := by
  rcases lt_trichotomy (i+1) j with h|h|h
  · exact (fine.strict h hj).le
  · exact le_of_eq (congrArg fine.cut h)
  · have hji : j < i := by
      by_contra hn
      have : j = i := by omega
      subst j
      exact lt_irrefl _ before
    exact False.elim ((fine.strict hji hi.le).not_ge before.le)

def stateAfter {A E : Type} (next : A → E × A) : ℕ → A → A
  | 0, x => x
  | n+1, x => stateAfter next n (next x).2

/-- Deterministic transition comparison, including rejected attempts.
Both machines retain their own auxiliary state. -/
theorem same_trace {A B E : Type} (left : A → E × A) (right : B → E × B)
    (rel : A → B → Prop)
    (sim : ∀ x y, rel x y → (left x).1 = (right y).1 ∧ rel (left x).2 (right y).2)
    (n : ℕ) (x : A) (y : B) (init : rel x y) :
    (left (stateAfter left n x)).1 = (right (stateAfter right n y)).1 := by
  induction n generalizing x y with
  | zero => exact (sim x y init).1
  | succ n ih => exact ih _ _ (sim x y init).2


/-- A single event is scoped to its immediate child. On reset or a
terminal sibling the only valid continuation is the ordinary path.
Fusing a rejected promotion still executes the rejection continuation,
which schedules the following sibling. -/
inductive Decision where
  | ordinary | descend | jump
  deriving DecidableEq

structure Visit (last : ℕ) where
  fine : LAv2Table.Partition last
  slot : ℕ
  sibling : ℕ
  stop : ℕ
  live : Bool
  gate : Bool
  rejectEarly : Bool
  valid : live = true → slot < fine.count ∧ sibling < fine.count ∧ fine.cut sibling = stop
  conservative : rejectEarly = true → gate = false

variable {last : ℕ}

def Visit.reference (v : Visit last) : Decision :=
  if v.live && v.slot == v.sibling then
    if v.gate then .jump else .descend
  else .ordinary

def Visit.scheduled (v : Visit last) : Decision :=
  if v.live && v.fine.cut v.slot == v.stop then
    if v.rejectEarly then .descend else if v.gate then .jump else .descend
  else .ordinary

theorem Visit.agrees (v : Visit last) : v.reference = v.scheduled := by
  by_cases h : v.live = true
  · obtain ⟨hi,hj,ha⟩ := v.valid h
    simp only [reference,scheduled,h,Bool.true_and,beq_iff_eq,due v.fine hi hj ha]
    by_cases reject : v.rejectEarly = true
    · simp [reject,v.conservative reject]
    · simp [reject]
  · simp [reference,scheduled,show v.live = false by simp_all]

/-- State can include the cursor, the pending sibling and the proof
budget. The common continuation performs reset, overwrite on descent,
or commit. Events include arbitrary observed arithmetic data. -/
theorem scheduled_trace {S E : Type} (visit : S → Visit last)
    (resume : S → Decision → E × S) (n : ℕ) (s : S) :
    let original := fun x => resume x (visit x).reference
    let fast := fun x => resume x (visit x).scheduled
    (original (stateAfter original n s)).1 = (fast (stateAfter fast n s)).1 := by
  intro original fast
  refine same_trace original fast Eq ?_ n s s rfl
  intro x y he
  subst y
  simp [original,fast,Visit.agrees]

/-- Saved preparation and metadata work must exceed added tests. -/
theorem break_even (common loads preps tests setup : ℕ) :
    common+tests+setup < common+loads+preps ↔ tests+setup < loads+preps := by omega

theorem profitable (attempts hits prepare load test setup : ℕ)
    (subset : hits ≤ attempts) :
    (attempts-hits)*(prepare+load) + attempts*test + setup < attempts*(prepare+load) ↔
    attempts*test + setup < hits*(prepare+load) := by
  have h := congrArg (fun n => n*(prepare+load)) (Nat.sub_add_cancel subset)
  rw [Nat.add_mul] at h
  omega

noncomputable section
open Complex

theorem identity (z d : ℂ) :
    normSq (prepare z d) = normSq d * (2*normSq (z+d)+2*normSq z-normSq d) := by
  simp [prepare,Complex.normSq_apply]
  ring

/-- D and S refer to the true squared delta and reconstructed magnitude.
The nonnegative clamp accommodates cancellation and subnormal inputs. -/
theorem lower (z d : ℂ) {dl du sl : ℝ} (hd : dl ≤ normSq d)
    (hu : normSq d ≤ du) (hs : sl ≤ normSq (z+d)) :
    dl * max 0 (2*sl-du) ≤ normSq (prepare z d) := by
  rw [identity]
  refine mul_le_mul hd (max_le ?_ ?_) (le_max_left _ _) (normSq_nonneg _)
  · have h := normSq_nonneg (2*z+d)
    simp [Complex.normSq_apply] at h ⊢
    linarith
  · linarith [normSq_nonneg z]

theorem reject (z d : ℂ) {v T eta : ℝ} (hv : chebyshev (prepare z d) ≤ v+eta)
    (test : 2*(T+eta)^2 ≤ normSq (prepare z d)) : T ≤ v := by
  by_contra! bad
  have hr : |(prepare z d).re| < T+eta :=
    lt_of_le_of_lt (le_max_left _ |(prepare z d).im|) (by unfold chebyshev at hv; linarith)
  have hi : |(prepare z d).im| < T+eta :=
    lt_of_le_of_lt (le_max_right |(prepare z d).re| _) (by unfold chebyshev at hv; linarith)
  rw [Complex.normSq_apply] at test
  have ar := pow_lt_pow_left₀ hr (abs_nonneg _) (by decide : (2:ℕ) ≠ 0)
  have ai := pow_lt_pow_left₀ hi (abs_nonneg _) (by decide : (2:ℕ) ≠ 0)
  rw [sq_abs] at ar ai
  nlinarith


theorem exact_gate (z d : ℂ) {T v eta : ℝ} (order : normSq d ≤ normSq (z+d))
    (error : chebyshev (prepare z d) ≤ v+eta)
    (test : 2*(T+eta)^2 ≤ normSq d * normSq (z+d)) : T ≤ v := by
  apply reject z d error
  rw [identity]
  exact test.trans (mul_le_mul_of_nonneg_left (by linarith [normSq_nonneg z]) (normSq_nonneg d))

theorem rounded_gate (z d : ℂ) {T v grid D S : ℝ}
    (dl : 1023*D ≤ 1024*normSq d) (du : 1024*normSq d ≤ 1025*D)
    (sl : 1023*S ≤ 1024*normSq (z+d))
    (error : 1023*chebyshev (prepare z d) ≤ 1024*v+4*grid)
    (test : 2*(1024*(1024*T+4*grid))^2 ≤
      1023^2*(1023*D*max 0 (2*1023*S-1025*D))) : T ≤ v := by
  by_contra! bad
  have low := lower z d (dl := 1023*D/1024) (du := 1025*D/1024)
    (sl := 1023*S/1024) (by linarith) (by linarith) (by linarith)
  have hx : max 0 (2*(1023*S/1024)-1025*D/1024) =
      max 0 (2*1023*S-1025*D)/1024 := by
    rcases le_total 0 (2*1023*S-1025*D) with h|h
    · rw [max_eq_right (by linarith : 0 ≤ 2*(1023*S/1024)-1025*D/1024),max_eq_right h]; ring
    · rw [max_eq_left (by linarith : 2*(1023*S/1024)-1025*D/1024 ≤ 0),max_eq_left h]; ring
  rw [hx] at low
  apply (not_le.mpr bad)
  apply reject z d (eta := (T+4*grid)/1023) (by linarith)
  linear_combination low + (1 / (1024^2 * 1023^2)) * test

set_option exponentiation.threshold 2048 in
theorem bin_product {i j k : ℕ} (h : 2*k+768+6 ≤ i+j) :
    (64:ℝ)*((2:ℝ)^k / 2^384)^2 ≤ ((2:ℝ)^i / 2^768) * ((2:ℝ)^j / 2^768) := by
  have pow := pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) h
  rw [pow_add,pow_add,mul_comm 2 k,pow_mul,pow_add] at pow
  rw [div_pow,← mul_div_assoc,div_mul_div_comm]
  rw [← pow_mul (2:ℝ) 384 2,show 384*2 = 768 by decide]
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  calc
    _ = (2^k : ℝ)^2 * 2^768 * 2^6 * 2^768 := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right pow (by positivity)

/-- Leading-bit comparison. The two input bins are lower bounds,
the threshold bin an upper bound. Six spare bits buy a factor of 64. -/
theorem exponent (z d : ℂ) {D S a b T U v : ℝ}
    (ha : 0 ≤ a) (had : a ≤ D) (hb : b ≤ S) (order : D ≤ S)
    (dl : 3/4*D ≤ normSq d) (du : normSq d ≤ 5/4*D)
    (sl : 3/4*S ≤ normSq (z+d)) (ht : T ≤ U) (_pos : 0 < U)
    (error : chebyshev (prepare z d) ≤ 2*v+U/8)
    (bits : 64*U^2 ≤ a*b) : T ≤ v := by
  have hD := ha.trans had
  have prod := bits.trans (mul_le_mul_of_nonneg_left hb ha |>.trans
    (mul_le_mul_of_nonneg_right had (hD.trans order)))
  have h := lower z d dl du sl
  have m : S/4 ≤ max 0 (2*(3/4*S)-5/4*D) :=
    le_trans (by linarith : S/4 ≤ 2*(3/4*S)-5/4*D) (le_max_right _ _)
  have big := (mul_le_mul_of_nonneg_left m (by linarith : 0 ≤ 3/4*D)).trans h
  by_cases lt : v < U
  · exact ht.trans (reject z d (eta := U+U/8) (by linarith) (by nlinarith [sq_nonneg U]))
  · exact ht.trans (le_of_not_gt lt)

end
end Promotion
end FractalSharkProofs.ReferenceOrbit.LAv3
