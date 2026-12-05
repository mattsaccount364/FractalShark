module

public import FractalSharkProofs.DirectPrecision.ReturnMap
public import FractalSharkProofs.DirectPrecision.Sweep
import Mathlib.Tactic.Positivity

/-! Viewport-wide return certificates and tile-local trapping tests. -/

@[expose] public section

namespace FractalSharkProofs.DirectPrecision.ReturnMap

open ReferenceOrbit PrecisionEstimate

/-- Euclidean upper bound on the distance from a rational anchor to the rectangle. -/
def _root_.FractalSharkProofs.DirectPrecision.Region.distance (b : Region) (g : Grid) (anchor : Parameter) : ℚ :=
  g.normUp ⟨(b.x.sub (.point anchor.x)).magnitude, (b.y.sub (.point anchor.y)).magnitude⟩

theorem _root_.FractalSharkProofs.DirectPrecision.Region.distance_bound {b : Region} {c : Parameter}
    (hc : b.Contains c) (g : Grid)
    (anchor : Parameter) : ‖c.value - anchor.value‖ ≤ (b.distance g anchor : ℝ) := by
  let corners : Parameter :=
    ⟨(b.x.sub (.point anchor.x)).magnitude, (b.y.sub (.point anchor.y)).magnitude⟩
  have hx := Interval.abs_le_magnitude (Interval.sub_contains hc.1 (Interval.point_contains anchor.x))
  have hy := Interval.abs_le_magnitude (Interval.sub_contains hc.2 (Interval.point_contains anchor.y))
  have hx' : |(sub c anchor).value.re| ≤ (corners.x : ℝ) := by
    simpa [corners, sub, Parameter.value] using hx
  have hy' : |(sub c anchor).value.im| ≤ (corners.y : ℝ) := by
    simpa [corners, sub, Parameter.value] using hy
  have hsq : ‖(sub c anchor).value‖ ^ 2 ≤ ‖corners.value‖ ^ 2 := by
    rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq]
    simp only [Complex.normSq_apply, Parameter.value]
    have Hx := pow_le_pow_left₀ (abs_nonneg _) hx' 2
    have Hy := pow_le_pow_left₀ (abs_nonneg _) hy' 2
    rw [sq_abs] at Hx Hy
    simpa only [Parameter.value, pow_two] using add_le_add Hx Hy
  rw [← value_sub]
  exact (le_of_pow_le_pow_left₀ (by decide : (2 : ℕ) ≠ 0) (norm_nonneg _) hsq).trans
    (g.normUp_bound corners)

def _root_.FractalSharkProofs.DirectPrecision.Region.mid (b : Region) : Parameter :=
  ⟨(b.x.lo + b.x.hi) / 2, (b.y.lo + b.y.hi) / 2⟩

/-- Keep cancellation at the tile midpoint when the return nearly vanishes.
    Bounding the two summands separately would miss a small off-center bulb. -/
def Trail.tileTerm (t : Trail) (b : Region) : ℚ :=
  t.grid.normUp (add t.last.q (mul t.last.b (sub b.mid t.anchor))) +
    t.last.bNorm * b.distance t.grid b.mid

theorem Trail.tileTerm_sound (t : Trail) {b : Region} {c : Parameter} (hc : b.Contains c) :
    ‖t.last.q.value + t.last.b.value * (c.value - t.anchor.value)‖ ≤ (t.tileTerm b : ℝ) := by
  have ht := t.grid.normUp_bound (add t.last.q (mul t.last.b (sub b.mid t.anchor)))
  have hdist := b.distance_bound hc t.grid b.mid
  have hp := mul_le_mul t.last.b_bound hdist (norm_nonneg _) ((norm_nonneg _).trans t.last.b_bound)
  rw [← Complex.norm_mul] at hp
  simp only [value_add, value_mul, value_sub] at ht
  have heq : t.last.q.value + t.last.b.value * (c.value - t.anchor.value) =
      (t.last.q.value + t.last.b.value * (b.mid.value - t.anchor.value)) +
        t.last.b.value * (c.value - b.mid.value) := by ring
  rw [heq]
  push_cast [Trail.tileTerm]
  exact (norm_add_le _ _).trans (add_le_add ht hp)

def Trail.trapRadius (t : Trail) : ℚ := 1 / (2 * t.last.aNorm)

def Trail.traps (t : Trail) (error : ℚ) (b : Region) : Bool :=
  let r := t.trapRadius
  decide (0 ≤ r ∧ r ≤ 16 ∧ t.tileTerm b + t.last.aNorm * r ^ 2 + error ≤ r)

theorem Trail.traps_sound (t : Trail) {shell b : Region} {c : Parameter} (hc : b.Contains c)
    (hcShell : shell.Contains c) {eta error : ℚ} {z : ℕ → Option ℂ}
    (step : Step z c.value eta) (hzero : z 0 = some 0)
    (checked : t.check t.trapRadius (shell.distance t.grid t.anchor) eta = some error)
    (htrap : t.traps error b = true) (cap : ℕ) : outcome z cap = some cap := by
  have ht := of_decide_eq_true htrap
  let r := t.trapRadius
  have hr : (0 : ℝ) ≤ r := by exact_mod_cast ht.1
  have hR : (r : ℝ) ≤ radius := by unfold radius; exact_mod_cast ht.2.1
  let offset := c.value - t.anchor.value
  have hd : ‖offset‖ ≤ (shell.distance t.grid t.anchor : ℝ) := shell.distance_bound hcShell _ _
  have hs : Step z (t.anchor.value + offset) eta := by
    simpa only [offset, add_sub_cancel] using step
  have closed (n : ℕ) (initial : ℂ) (hi : z n = some initial) (hinit : ‖initial‖ ≤ (r : ℝ)) :
      (∀ i, 0 < i → i < t.length → Good (z (n + i))) ∧
      ∃ v, z (n + t.length) = some v ∧ ‖v‖ ≤ (r : ℝ) := by
    obtain ⟨hprefix, v, hv, he, _⟩ := t.check_sound checked hi (hinit.trans hR) hinit hd hs
    refine ⟨hprefix, v, hv, ?_⟩
    have ha := mul_le_mul t.last.a_bound (pow_le_pow_left₀ (norm_nonneg _) hinit 2)
      (by positivity) ((norm_nonneg _).trans t.last.a_bound)
    rw [← Complex.norm_pow, ← Complex.norm_mul] at ha
    have hterm := t.tileTerm_sound hc
    have hnorm : ‖t.last.model initial offset‖ ≤
        ‖t.last.q.value + t.last.b.value * offset‖ + ‖t.last.a.value * initial ^ 2‖ := by
      unfold Phase.model
      rw [add_right_comm]
      exact norm_add_le _ _
    have ht' : (t.tileTerm b : ℝ) + (t.last.aNorm : ℝ) * (r : ℝ) ^ 2 + error ≤ (r : ℝ) := by
      exact_mod_cast ht.2.2
    have hd' := (abs_le.mp (abs_norm_sub_norm_le v (t.last.model initial offset))).2
    linarith only [hnorm, hterm, ha, ht', he, hd']
  have returns (k : ℕ) : ∃ v, z (k * t.length) = some v ∧ ‖v‖ ≤ (r : ℝ) := by
    induction k with
    | zero => exact ⟨0, by simpa using hzero, by simpa using hr⟩
    | succ k ih =>
      obtain ⟨v, hv, hvr⟩ := ih
      simpa only [Nat.succ_mul] using (closed _ v hv hvr).2
  apply outcome_of_good
  intro n _
  obtain ⟨v, hv, hvr⟩ := returns ((n + 1) / t.length)
  have hp : 0 < t.length := Nat.zero_lt_succ _
  have hmod : (n + 1) % t.length < t.length := Nat.mod_lt _ hp
  have heq := Nat.div_add_mod (n + 1) t.length
  rw [Nat.mul_comm t.length] at heq
  by_cases h0 : (n + 1) % t.length = 0
  · rw [h0, Nat.add_zero] at heq
    rw [← heq]
    exact ⟨v, hv, hvr.trans hR⟩
  · rw [← heq]
    exact (closed _ v hv hvr).1 _ (Nat.pos_of_ne_zero h0) hmod

/-- Replay the same finite certificate at larger input radii. Fuel counts
    passes through the witness and never comes from the render's cap. -/
def Trail.safeAdvances (t : Trail) (d eta : ℚ) : ℕ → ℚ → ℕ
  | 0, _ => 0
  | fuel + 1, r =>
    match t.check r d eta with
    | none => 0
    | some error => t.length + t.safeAdvances d eta fuel (t.endRadius r d error)

theorem Trail.safeAdvances_sound (t : Trail) {d eta : ℚ} {z : ℕ → Option ℂ} {offset : ℂ}
    (step : Step z (t.anchor.value + offset) eta) (hd : ‖offset‖ ≤ (d : ℝ))
    (fuel : ℕ) {r : ℚ} {n : ℕ} {initial : ℂ} (hstart : z n = some initial)
    (hsafe : ‖initial‖ ≤ radius) (hr : ‖initial‖ ≤ (r : ℝ)) :
    ∀ i ≤ t.safeAdvances d eta fuel r, Good (z (n + i)) := by
  induction fuel generalizing r n initial with
  | zero =>
    intro i hi
    have : i = 0 := by simpa [Trail.safeAdvances] using hi
    simpa [this] using (show Good (z n) from ⟨initial, hstart, hsafe⟩)
  | succ fuel ih =>
    intro i hi
    cases hc : t.check r d eta with
    | none =>
      have : i = 0 := by simpa [Trail.safeAdvances, hc] using hi
      simpa [this] using (show Good (z n) from ⟨initial, hstart, hsafe⟩)
    | some e =>
      obtain ⟨prefixGood, v, hv, he, hs⟩ := t.check_sound hc hstart hsafe hr hd step
      by_cases hz : i = 0
      · simpa [hz] using (show Good (z n) from ⟨initial, hstart, hsafe⟩)
      · by_cases hp : i < t.length
        · exact prefixGood i (Nat.pos_of_ne_zero hz) hp
        · have htail : i - t.length ≤ t.safeAdvances d eta fuel (t.endRadius r d e) := by
            simp only [Trail.safeAdvances, hc] at hi
            omega
          have hindex : n + t.length + (i - t.length) = n + i := by omega
          simpa only [hindex] using ih hv hs (t.endRadius_sound hr hd he) _ htail

theorem prefix_lo {z : ℕ → Option ℂ} {cap known : ℕ}
    (h : ∀ n ≤ known, Good (z n)) : min cap known ≤ (outcome z cap).getD (cap + 1) := by
  classical
  unfold outcome
  split
  · rename_i bad
    have hs := Nat.find_spec bad
    have hb : known ≤ Nat.find bad := by
      by_contra! hn
      exact hs.2 (h _ (by omega))
    cases he : z (Nat.find bad + 1) <;> simp_all
  · simp

theorem count_some {z : ℕ → Option ℂ} {c : ℂ} {eta : ℚ}
    (step : Step z c eta) (hzero : z 0 = some 0) (cap : ℕ) :
    ∃ n, outcome z cap = some n :=
  Option.isSome_iff_exists.mp (no_overflow z cap ⟨0, hzero, by norm_num [radius]⟩
    (fun j ⟨w, hw, hs⟩ => by obtain ⟨v, hv, _⟩ := step j w hw hs; simp [hv]))

/-- Once the original orbit reaches radius three, a parameter plus step error
    of at most two forces growth by a factor of two until bailout. -/
theorem radial_deadline {z : ℕ → Option ℂ} {c w : ℂ} {eta : ℚ} {n : ℕ}
    (step : Step z c eta) (hsize : ‖c‖ + eta ≤ 2) (hn : 0 < n)
    (hw : z n = some w) (hr : 3 ≤ ‖w‖) :
    ∃ j < n + 3, ¬ Good (z (j + 1)) := by
  by_contra! h
  have grow (j : ℕ) (u : ℂ) (hu : z (n+j) = some u) (ha : 3 ≤ ‖u‖) (hj : j < 3) :
      ∃ v, z (n+j+1) = some v ∧ 2 * ‖u‖ ≤ ‖v‖ := by
    have hs : ‖u‖ ≤ radius := by
      cases hidx : n+j with
      | zero => omega
      | succ k =>
        obtain ⟨v, hv, hvr⟩ := h k (by omega)
        rw [hidx] at hu
        simpa [Option.some.inj (hu.symm.trans hv)] using hvr
    obtain ⟨v, hv, he⟩ := step (n+j) u hu hs
    refine ⟨v, hv, ?_⟩
    have ha' : 2 * ‖u‖ + 2 ≤ ‖u‖ ^ 2 := by nlinarith only [ha, mul_nonneg (sub_nonneg.mpr ha) (norm_nonneg u)]
    have hs' := norm_sub_le (u ^ 2 + c) c
    rw [add_sub_cancel_right, Complex.norm_pow] at hs'
    have hs'' := norm_add_le v ((u ^ 2 + c) - v)
    rw [show v + (u ^ 2 + c - v) = u ^ 2 + c by ring, norm_sub_rev] at hs''
    linarith only [ha', hs', hs'', hsize, he]
  obtain ⟨v, hv, hvr⟩ := grow 0 w (by simpa using hw) hr (by decide)
  obtain ⟨x, hx, hxr⟩ := grow 1 v (by simpa using hv) (by linarith) (by decide)
  obtain ⟨y, hy, hyr⟩ := grow 2 x (by simpa using hx) (by linarith) (by decide)
  obtain ⟨q, hq, hqr⟩ := h (n+2) (by omega)
  have he : y = q := Option.some.inj (hy.symm.trans hq)
  rw [← he] at hqr
  norm_num [radius] at hqr
  linarith

theorem Step.weaken {z : ℕ → Option ℂ} {c : ℂ} {eta larger : ℚ}
    (h : Step z c eta) (hη : eta ≤ larger) : Step z c larger := by
  intro j w hw hs
  obtain ⟨v, hv, he⟩ := h j w hw hs
  exact ⟨v, hv, he.trans (by exact_mod_cast hη)⟩

theorem exact_step (c : Parameter) (eta : ℚ) (he : 0 ≤ eta) :
    Step (fun i => some (orbit c.value i)) c.value eta := by
  intro i w hw _
  have heq := Option.some.inj hw
  refine ⟨_, rfl, ?_⟩
  rw [orbit, heq, sub_self, norm_zero]
  exact_mod_cast he

structure Assessment where
  trail : Trail
  shell : Region
  eta : ℚ
  known : ℕ
  trapError : Option ℚ
  deadline : Option ℕ
  valid : ∀ c : Parameter, shell.Contains c → ∀ z : ℕ → Option ℂ,
    z 0 = some 0 → Step z c.value eta →
    (∀ n ≤ known, Good (z n)) ∧
    (∀ b, b.Contains c → ∀ error, trapError = some error → trail.traps error b = true →
      ∀ cap, outcome z cap = some cap) ∧
    (∀ hi, deadline = some hi → ∃ j ≤ hi, ¬ Good (z (j + 1)))

def assess (trail : Trail) (shell : Region) (eta : ℚ) (passes : ℕ)
    (checkTrap checkEscape : Bool) : Assessment := by
  let d := shell.distance trail.grid trail.anchor
  let known := trail.safeAdvances d eta passes 0
  let trapError := if checkTrap then trail.check trail.trapRadius d eta else none
  let deadline := if checkEscape && shell.magnitude + eta ≤ 2 then
    (trail.check 0 d eta true).map (fun _ => trail.length + 2) else none
  refine ⟨trail, shell, eta, known, trapError, deadline, ?_⟩
  intro c hc z hz step
  let offset := c.value - trail.anchor.value
  have hd : ‖offset‖ ≤ (d : ℝ) := shell.distance_bound hc _ _
  have hs : Step z (trail.anchor.value + offset) eta := by
    simpa only [offset, add_sub_cancel] using step
  refine ⟨?_, ?_, ?_⟩
  · intro n hn
    simpa using trail.safeAdvances_sound hs hd passes hz (by norm_num [radius])
      (by norm_num : ‖(0 : ℂ)‖ ≤ ((0 : ℚ) : ℝ)) n hn
  · intro b hb error he htrap cap
    have he' : trail.check trail.trapRadius d eta = some error := by
      dsimp [trapError] at he
      split at he
      · exact he
      · contradiction
    exact trail.traps_sound hb hc step hz he' htrap cap
  · intro hi hhi
    dsimp [deadline] at hhi
    split at hhi
    · rename_i he
      cases hcheck : trail.check 0 d eta true with
      | none => simp [hcheck] at hhi
      | some error =>
        have he' : shell.magnitude + eta ≤ 2 := by simp at he; exact he.2
        have hm : ‖c.value‖ ≤ (shell.magnitude : ℝ) := by
          apply (Complex.norm_le_abs_re_add_abs_im _).trans
          change norm1 c.value ≤ _
          rw [← Parameter.magnitude_eq]
          exact_mod_cast shell.magnitude_le hc
        have hsum : ‖c.value‖ + (eta : ℝ) ≤ 2 := by
          have H : (shell.magnitude : ℝ) + eta ≤ 2 := by exact_mod_cast he'
          linarith only [H, hm]
        have ⟨_, w, hw, _, hwr⟩ := trail.check_sound hcheck hz (by norm_num [radius])
          (by norm_num : ‖(0 : ℂ)‖ ≤ ((0 : ℚ) : ℝ)) hd hs
        obtain ⟨j, hj, hbad⟩ := radial_deadline (n := trail.length) (w := w) step hsum
          (Nat.zero_lt_succ _) (by simpa using hw) (by simpa using hwr)
        simp [hcheck] at hhi
        exact ⟨j, by omega, hbad⟩
    · contradiction

def Assessment.range (a : Assessment) (b : Region) (cap : ℕ) : CountRange :=
  if a.trapError.any (fun error => a.trail.traps error b) then ⟨cap, cap, .periodicTrap⟩
  else if let some hi := a.deadline then ⟨min cap a.known, min cap hi, .checkedEscape⟩
  else ⟨min cap a.known, cap, if 0 < a.known then .safePrefix else .mixed⟩

theorem Assessment.range_sound (a : Assessment) (b : Region) {c : Parameter}
    (hShell : a.shell.Contains c) (hb : b.Contains c) {z : ℕ → Option ℂ}
    (hz : z 0 = some 0) (step : Step z c.value a.eta) (cap : ℕ) :
    (a.range b cap).Covers cap (outcome z cap) := by
  obtain ⟨hp, ht, he⟩ := a.valid c hShell z hz step
  unfold Assessment.range
  split
  · rename_i h
    cases hh : a.trapError with
    | none => simp [hh] at h
    | some error =>
      rw [ht b hb error hh (by simpa [hh] using h) cap]
      exact ⟨le_rfl, le_rfl⟩
  · have hlo := prefix_lo (cap := cap) hp
    obtain ⟨n, hn⟩ := count_some step hz cap
    have hcap := count_le_cap hn
    split
    · rename_i hi hh
      obtain ⟨j, hj, hjBad⟩ := he hi hh
      have hhi : n ≤ hi := by
        by_cases hjc : j < cap
        · exact (count_le_of_bad hjc hjBad hn).trans hj
        · omega
      rw [hn] at hlo ⊢
      exact ⟨hlo, le_min hcap hhi⟩
    · rw [hn] at hlo ⊢
      exact ⟨hlo, hcap⟩

def tighten (base fresh : CountRange) : CountRange :=
  ⟨max base.lo fresh.lo, min base.hi fresh.hi,
    if base.lo < fresh.lo ∨ fresh.hi < base.hi then fresh.reason else base.reason⟩

theorem tighten_sound {base fresh : CountRange} {cap : ℕ} {value : Option ℕ}
    (hb : base.Covers cap value) (hf : fresh.Covers cap value) : (tighten base fresh).Covers cap value :=
  ⟨max_le hb.1 hf.1, le_min hb.2 hf.2⟩

inductive CandidateKind where
  | nearReturn | exterior
  deriving DecidableEq

structure Search where
  used : ℕ
  candidate : Option (ℕ × CandidateKind)

/-- Candidate discovery uses one viewport center. Only the checked phase
    enclosures can change a count bound. -/
def search (g : Grid) (anchor : Parameter) : ℕ → ℕ → Parameter → Search
  | 0, index, _ => ⟨index, none⟩
  | fuel + 1, index, q =>
    let next := g.quantize (add (mul q q) anchor)
    let n := index + 1
    let size := normSq next
    if size ≤ 1 / (2 : ℚ)^64 then ⟨n, some (n, .nearReturn)⟩
    else if 16 ≤ size then ⟨n, some (n, .exterior)⟩
    else search g anchor fuel n next

def approximateZero (t : Trail) : Parameter :=
  let a := t.last.b
  let d := normSq a
  let q := t.last.q
  let p := mul q ⟨a.x, -a.y⟩
  sub t.anchor ⟨p.x / d, p.y / d⟩

abbrev ShellAssessment (shell : Region) := {a : Assessment // a.shell = shell}

def exactRange {shell : Region} (a : Option (ShellAssessment shell)) (b : Region) (cap : ℕ) : CountRange :=
  let base := exactBounds b cap
  match a with
  | none => base
  | some a => if 0 ≤ a.val.eta then tighten base (a.val.range b cap) else base

def roundedRange {shell : Region} (a : Option (ShellAssessment shell)) (f : Format) (b : Region)
    (cap : ℕ) : CountRange :=
  let base := roundedBounds f b cap
  match a, roundedResidual f shell with
  | some a, some eta => if eta ≤ a.val.eta then tighten base (a.val.range b cap) else base
  | _, _ => base

theorem exactRange_sound {shell b : Region} (a : Option (ShellAssessment shell)) {c : Parameter}
    (hs : shell.Contains c) (hb : b.Contains c) (cap : ℕ) :
    (exactRange a b cap).Covers cap (outcome (fun j => some (orbit c.value j)) cap) := by
  have base := exactBounds_sound b hb cap
  cases a with
  | none => simpa only [exactRange] using base
  | some a =>
    simp only [exactRange]
    split
    · rename_i he
      exact tighten_sound base (a.val.range_sound b (by rwa [a.property]) hb (by simp [orbit]) (exact_step c _ he) cap)
    · exact base

theorem roundedRange_sound {shell b : Region} (a : Option (ShellAssessment shell)) (f : Format)
    {c : Parameter} (hs : shell.Contains c) (hb : b.Contains c) (cap : ℕ) :
    (roundedRange a f b cap).Covers cap (outcome (rounded f c) cap) := by
  have base := roundedBounds_sound f b hb cap
  cases a with
  | none => simpa only [roundedRange] using base
  | some a =>
    cases hres : roundedResidual f shell with
    | none => simpa only [roundedRange, hres] using base
    | some eta =>
      simp only [roundedRange, hres]
      split
      · rename_i he
        obtain ⟨hz, step⟩ := roundedResidual_sound f shell hs hres
        exact tighten_sound base (a.val.range_sound b (by rwa [a.property]) hb hz (Step.weaken step he) cap)
      · exact base

structure Evidence (shell : Region) where
  assessments : List (ShellAssessment shell) := []
  escapeTrail : Option Trail := none
  returnLength : ℕ := 0
  work : ℕ := 0
  exhausted : Bool := false

def Evidence.exact {shell : Region} (e : Evidence shell) : Option (ShellAssessment shell) := e.assessments.head?

def Evidence.forFormat {shell : Region} (e : Evidence shell) (f : Format) : Option (ShellAssessment shell) := do
  let eta ← roundedResidual f shell
  e.assessments.find? (fun a => eta ≤ a.val.eta)

def _root_.FractalSharkProofs.DirectPrecision.Screen.grid (s : Screen) : Grid :=
  ⟨max 256 (min 16384 (128 + (-Int.log 2 s.pitch).toNat))⟩

def residuals (g : Grid) (shell : Region) (formats : List Format) : List ℚ :=
  (g.slack :: formats.filterMap (fun f => (roundedResidual f shell).map
    (fun eta => max g.slack (g.up eta)))).eraseDups.mergeSort

/-- Charge complete passes before starting them. The input trail may be a
    prefix of the shared reference rather than a separately generated orbit. -/
def assessCandidate (shell : Region) (etas : List ℚ) (budget initial : ℕ)
    (t : Trail) (kind : CandidateKind) : Evidence shell := Id.run do
  let n := t.length
  let mut work := initial
  -- A common dyadic residual lets the exact model and fine formats share
  -- passes. Coarser formats can use additional passes within the same budget.
  let mut assessments := []
  let mut length := 0
  let mut exhausted := false
  for eta in etas do
    let slots := (budget - work) / n
    if slots = 0 then
      exhausted := true
      break
    let special := 2 ≤ slots
    let passes := min (if kind = .nearReturn then 5 else 1) (slots - if special then 1 else 0)
    let a := assess t shell eta passes (special && kind == .nearReturn) (special && kind == .exterior)
    work := work + n * (passes + if special then 1 else 0)
    if kind = .nearReturn && (0 < a.known || a.trapError.isSome) then
      length := n
    assessments := (⟨a, rfl⟩ : ShellAssessment shell) :: assessments
  let escapeTrail := if kind = .exterior then some t else none
  return ⟨assessments.reverse, escapeTrail, length, work, exhausted⟩

def buildEvidence (shell : Region) (screen : Screen) (formats : List Format) (budget : ℕ) : Evidence shell := Id.run do
  if budget = 0 then return {}
  let g := screen.grid
  let anchor := g.quantize screen.center
  let found := search g anchor (min 65536 (budget / 2)) 0 ⟨0, 0⟩
  let some (n, kind) := found.candidate | return { work := found.used, exhausted := true }
  if n = 0 || budget - found.used < n then return { work := found.used, exhausted := true }
  return assessCandidate shell (residuals g shell formats) budget (found.used + n)
    (Trail.prepare g anchor (n - 1)) kind

/-- With a candidate at the original escape radius, a smaller parameter
    rectangle can make a shared path decisive after the root check failed.
    This only rechecks the stored enclosure and charges each phase pass. -/
def buildTileEscape (trail : Trail) (tile : Region) (formats : List Format) (budget : ℕ) : Evidence tile := Id.run do
  let n := trail.length
  if budget < n then return { exhausted := true }
  let mut assessments := []
  let mut work := 0
  let mut exhausted := false
  for eta in residuals trail.grid tile formats do
    if budget - work < n then
      exhausted := true
      break
    let a := assess trail tile eta 0 false true
    work := work + n
    assessments := (⟨a, rfl⟩ : ShellAssessment tile) :: assessments
  return { assessments := assessments.reverse, work, exhausted }

def focusPixel (screen : Screen) (p : Parameter) : ℤ × ℤ :=
  (⌊(p.x - screen.center.x) / screen.pitch + screen.width / 2⌋,
   ⌊(p.y - screen.center.y) / screen.pitch + screen.height / 2⌋)

def Evidence.priority {shell : Region} (e : Evidence shell) (screen : Screen) : Tile → Tile → Ordering :=
  match e.exact with
  | none => fun _ _ => .eq
  | some a =>
    if let some error := a.val.trapError then
      let (x, y) := focusPixel screen (approximateZero a.val.trail)
      if 0 ≤ x && 0 ≤ y then
        let prefer (t : Tile) := decide (t.Contains x.toNat y.toNat) && !a.val.trail.traps error (t.region screen)
        fun l r => if prefer l then .lt else if prefer r then .gt else .eq
      else fun _ _ => .eq
    else fun _ _ => .eq

def Evidence.noteExhausted {shell : Region} (e : Evidence shell) (b : CountRange) : CountRange :=
  if e.exhausted && b.reason == .mixed then {b with reason := .searchBudget} else b

theorem Evidence.noteExhausted_sound {shell : Region} (e : Evidence shell) {b : CountRange}
    {cap : ℕ} {observed : Option ℕ} (h : b.Covers cap observed) :
    (e.noteExhausted b).Covers cap observed := by
  unfold Evidence.noteExhausted
  split <;> exact h

def Evidence.exactCount {shell b : Region} (e : Evidence shell) (tileCheck : Evidence b) (cap : ℕ) : CountRange :=
  e.noteExhausted (tileCheck.noteExhausted (tighten (exactRange e.exact b cap) (exactRange tileCheck.exact b cap)))

def Evidence.roundedCount {shell b : Region} (e : Evidence shell) (tileCheck : Evidence b)
    (f : Format) (cap : ℕ) : CountRange :=
  e.noteExhausted (tileCheck.noteExhausted (tighten (roundedRange (e.forFormat f) f b cap)
    (roundedRange (tileCheck.forFormat f) f b cap)))

theorem Evidence.loss_sound {shell b : Region} (e : Evidence shell) (tileCheck : Evidence b)
    (f : Format) (cap : ℕ) {c : Parameter} (hs : shell.Contains c) (hb : b.Contains c) :
    let bounds := lossBounds cap (e.exactCount tileCheck cap) (e.roundedCount tileCheck f cap)
    bounds.lo ≤ pixelLoss f cap c ∧ pixelLoss f cap c ≤ bounds.hi := by
  apply countRanges_loss_sound f cap
  · exact e.noteExhausted_sound (tileCheck.noteExhausted_sound (tighten_sound
      (exactRange_sound e.exact hs hb cap) (exactRange_sound tileCheck.exact hb hb cap)))
  · exact e.noteExhausted_sound (tileCheck.noteExhausted_sound (tighten_sound
      (roundedRange_sound (e.forFormat f) f hs hb cap) (roundedRange_sound (tileCheck.forFormat f) f hb hb cap)))

def Screen.root (s : Screen) : Tile := ⟨0, 0, s.width, s.height⟩

theorem periodic_screen_summary_sound (screen : Screen) (f : Format) (cap budget : ℕ)
    (e : Evidence (Screen.root screen |>.region screen))
    (tileCheck : (tile : Tile) → Evidence (tile.region screen))
    (hz : 0 < screen.zoom) (hw : 0 < screen.width) (hh : 0 < screen.height) :
    let tiles := partitionWith (e.priority screen) (Screen.root screen) budget
    let bounds : List WeightedLoss := tiles.map fun tile =>
      let checked := tileCheck tile
      ⟨tile.weight, lossBounds cap (e.exactCount checked cap) (e.roundedCount checked f cap)⟩
    let actual := tiles.map fun tile => tile.pixels.map fun xy => pixelLoss f cap (screen.pixel xy.1 xy.2)
    let s := summarize bounds
    (tiles.flatMap Tile.pixels).Perm (Screen.root screen).pixels ∧
    s.pixels = screen.width * screen.height ∧
    s.meanLo ≤ mean (unitValues actual.flatten) ∧ mean (unitValues actual.flatten) ≤ s.meanHi ∧
    s.medianLo ≤ median (unitValues actual.flatten) ∧ median (unitValues actual.flatten) ≤ s.medianHi := by
  refine screen_summary_with f cap budget screen (e.priority screen) _ ?_ hw hh
  intro tile htile x y hp
  have hpitch : 0 ≤ screen.pitch := by
    unfold Screen.pitch Screen.spanY
    exact div_nonneg (div_nonneg (by norm_num) hz.le) (by positivity)
  exact e.loss_sound (tileCheck tile) f cap
    ((Screen.root screen).region_contains screen (partitionWith_contains htile hp) hpitch)
    (tile.region_contains screen hp hpitch)

end FractalSharkProofs.DirectPrecision.ReturnMap
