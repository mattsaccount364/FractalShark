module

public import FractalSharkProofs.DirectPrecision.ReferenceCoverage

/-! A one-orbit estimate for direct iteration. The amplification budget covers
the repeated cast error as well as scalar arithmetic at every update. -/

@[expose] public section

namespace FractalSharkProofs.DirectPrecision.OrbitAmplification

open ReferenceOrbit PrecisionEstimate ReturnMap

/-- With δ = 2⁻¹⁰ the certified disk reserves 5δ for the error in
the next squared iterate and the local residual. -/
def allowance (growth : ℕ) : ℚ := pow2 (-(growth : ℤ) - 10)
def width (growth : ℕ) : ℕ := growth + 24

theorem allowance_pos (growth : ℕ) : 0 < allowance growth := pow2_pos _

theorem allowance_le (growth : ℕ) : allowance growth ≤ 1 / 1024 := by
  have h : pow2 (-(growth : ℤ) - 10) ≤ pow2 (-10) :=
    zpow_le_zpow_right₀ (by norm_num : (1 : ℚ) ≤ 2) (by omega)
  exact h.trans (by norm_num [pow2])

def insideDisk (b : Region) : Bool :=
  decide (b.x.magnitude ^ 2 + b.y.magnitude ^ 2 < (2 - 5 / 1024 : ℚ)^2)

theorem norm_of_insideDisk {b : Region} {c : Parameter} (hc : b.Contains c)
    (h : insideDisk b = true) : ‖c.value‖ < 2 - 5/1024 := by
  have hx := Interval.abs_le_magnitude hc.1
  have hy := Interval.abs_le_magnitude hc.2
  have hx' := pow_le_pow_left₀ (abs_nonneg _) hx 2
  have hy' := pow_le_pow_left₀ (abs_nonneg _) hy 2
  rw [sq_abs] at hx' hy'
  have hd : (b.x.magnitude : ℝ)^2 + (b.y.magnitude : ℝ)^2 < (2 - 5/1024)^2 := by
    have hs := (Rat.cast_lt (K := ℝ)).mpr (of_decide_eq_true h :
      b.x.magnitude ^ 2 + b.y.magnitude ^ 2 < (2 - 5 / 1024 : ℚ)^2)
    push_cast at hs
    exact hs
  have hsq := Complex.normSq_eq_norm_sq c.value
  rw [Complex.normSq_apply, ← pow_two, ← pow_two] at hsq
  nlinarith only [hx', hy', hd, hsq, norm_nonneg c.value]

/-- The first power of two meeting a uniform half-spacing bound. This
spatial recommendation continues to hold when more mantissa bits are used. -/
def spacingFactor (e : ℕ) (b : Region) : ℚ :=
  pow2 (max (Format.emin ⟨e,4⟩) (Int.log 2 (max b.x.magnitude b.y.magnitude)))

def quarterPixelWidth (e : ℕ) (b : Region) (pitch : ℚ) : ℕ :=
  max 4 (Int.clog 2 (4 * spacingFactor e b / pitch)).toNat

theorem quarter_round {e p : ℕ} {b : Region} {pitch x : ℚ}
    (hd : 0 < pitch) (h : |x| ≤ max b.x.magnitude b.y.magnitude)
    (hp : quarterPixelWidth e b pitch ≤ p) :
    |(Format.round ⟨e,p⟩ x) - x| ≤ pitch/4 := by
  let f : Format := ⟨e,p⟩
  by_cases hz : x = 0
  · subst x
    simpa [Format.round] using (show 0 ≤ pitch/4 by positivity)
  have hlog := Int.log_mono_right (abs_pos.mpr hz) h (b := 2)
  have hprice : 0 < 4 * spacingFactor e b / pitch := by
    unfold spacingFactor
    exact div_pos (mul_pos (by norm_num) (pow2_pos _)) hd
  have hbits : Int.clog 2 (4 * spacingFactor e b / pitch) ≤ p := by
    have hh : Int.clog 2 (4 * spacingFactor e b / pitch) ≤
        ↑(Int.clog 2 (4 * spacingFactor e b / pitch)).toNat := Int.self_le_toNat _
    apply hh.trans
    exact_mod_cast (le_trans (le_max_right _ _) hp :
      (Int.clog 2 (4 * spacingFactor e b / pitch)).toNat ≤ p)
  have hprice' : 4 * spacingFactor e b / pitch ≤ pow2 (p : ℤ) :=
    (Int.le_zpow_iff_clog_le (by norm_num) hprice).mpr hbits
  have hprice'' : 4 * spacingFactor e b ≤ pow2 (p : ℤ) * pitch :=
    (div_le_iff₀ hd).mp hprice'
  have hspacing : f.spacing x / 2 ≤ spacingFactor e b * f.unit := by
    have hh : max f.emin (Int.log 2 |x|) - p ≤
        max f.emin (Int.log 2 (max b.x.magnitude b.y.magnitude)) - p := by omega
    have hpow := zpow_le_zpow_right₀ (by norm_num : (1 : ℚ) ≤ 2) hh
    change pow2 (max f.emin (Int.log 2 |x|) - p) ≤
      pow2 (max f.emin (Int.log 2 (max b.x.magnitude b.y.magnitude)) - p) at hpow
    have hs : f.spacing x / 2 = pow2 (max f.emin (Int.log 2 |x|) - p) := by
      change pow2 (max f.emin (Int.log 2 |x|) - (p : ℤ) + 1) / 2 = _
      rw [pow2_add]
      norm_num [pow2]
    rw [hs]
    simpa only [sub_eq_add_neg, pow2_add, spacingFactor, Format.unit, f, Format.emin,
      Format.emax] using hpow
  have hquarter : spacingFactor e b * f.unit ≤ pitch / 4 := by
    change spacingFactor e b * pow2 (-(p : ℤ)) ≤ pitch/4
    have hp' := mul_le_mul_of_nonneg_right hprice'' (pow2_pos (-(p : ℤ))).le
    have hprod : pow2 (p : ℤ) * pow2 (-(p : ℤ)) = 1 := by
      rw [← pow2_add, add_neg_cancel]
      norm_num [pow2]
    rw [mul_right_comm (pow2 (p : ℤ)), hprod, one_mul] at hp'
    nlinarith only [hp']
  change |f.round x - x| ≤ _
  rw [Format.round, ite_eq_right hz]
  exact (nearestGrid_error x (pow2_pos _)).trans (hspacing.trans hquarter)

/-- A bounded parameter disk fits the scalar model with exponent widths of
at least five. The power-of-two residual coefficient is independent of the cap. -/
theorem format_residual {b : Region} (hb : insideDisk b = true)
    {e p growth : ℕ} (he : 5 ≤ e) (hp : width growth ≤ p) :
    ∃ eta, roundedResidual ⟨e,p⟩ b = some eta ∧ eta ≤ allowance growth := by
  let f : Format := ⟨e,p⟩
  let m := b.magnitude
  let u := f.unit
  let v := pow2 f.emin
  have hx : 0 ≤ b.x.magnitude := by unfold Interval.magnitude; positivity
  have hy : 0 ≤ b.y.magnitude := by unfold Interval.magnitude; positivity
  have hs : b.x.magnitude ^ 2 + b.y.magnitude ^ 2 < (2 - 5 / 1024 : ℚ)^2 := of_decide_eq_true hb
  have hm : 0 ≤ m := add_nonneg hx hy
  have hm4 : m ≤ 4 := by
    change b.x.magnitude + b.y.magnitude ≤ 4
    nlinarith only [hx, hy, hs, sq_nonneg (b.x.magnitude - 2),
      sq_nonneg (b.y.magnitude - 2)]
  have hex : (16 : ℕ) ≤ 2 ^ (e - 1) :=
    Nat.pow_le_pow_right (show 0 < (2 : ℕ) by decide) (show 4 ≤ e - 1 by omega)
  have hmax : 15 ≤ f.emax := by
    have hx' : (16 : ℤ) ≤ (2 ^ (e - 1) : ℕ) := by exact_mod_cast hex
    change 15 ≤ (↑(2 ^ (e - 1) : ℕ) : ℤ) - 1
    omega
  have hv : v ≤ 1 := by
    change pow2 (1 - f.emax) ≤ 1
    simpa [pow2] using
      (zpow_le_zpow_right₀ (by norm_num : (1 : ℚ) ≤ 2) (show 1 - f.emax ≤ 0 by omega) :
        (2 : ℚ) ^ (1 - f.emax) ≤ (2 : ℚ) ^ (0 : ℤ))
  have hu : 0 < u := pow2_pos _
  have hp4 : 4 ≤ p := by unfold width at hp; omega
  have hu16 : u ≤ 1 / 16 := by
    have H : pow2 (-(p : ℤ)) ≤ pow2 (-4) :=
      zpow_le_zpow_right₀ (by norm_num : (1 : ℚ) ≤ 2) (by omega)
    exact H.trans (by norm_num [pow2])
  have hlarge : (2048 : ℚ) ≤ f.largest := by
    have hpow : (32768 : ℚ) ≤ pow2 f.emax := by
      calc
        (32768 : ℚ) = pow2 15 := by norm_num [pow2]
        _ ≤ pow2 f.emax := zpow_le_zpow_right₀ (by norm_num) hmax
    change 2048 ≤ (2 - 2 * u) * pow2 f.emax
    exact (show (2048 : ℚ) ≤ 1 * 32768 by norm_num).trans
      (mul_le_mul (by linarith) hpow (by norm_num) (by linarith))
  let m' := m + 2 * f.error m
  let op := operandCap m'
  have hv0 : 0 ≤ v := (pow2_pos _).le
  have erm : f.error m ≤ 5 * u := mul_le_mul_of_nonneg_right (by linarith) hu.le
  have erm0 : 0 ≤ f.error m := f.error_nonneg hm
  have hop : 1024 ≤ op := by dsimp [op, m', operandCap]; linarith
  have hop' : op ≤ 1034 := by dsimp [op, m', operandCap]; linarith
  have ero : f.error op ≤ 1035 * u := mul_le_mul_of_nonneg_right (by linarith) hu.le
  have ehalf : f.error op ≤ op / 8 := by linarith
  have fits : m + f.error m ≤ f.largest ∧ f.stepFits m' :=
    ⟨by linarith, ehalf, by linarith⟩
  have hres : 2 * f.error m + f.stepError m' ≤ pow2 (14 - (p : ℤ)) := by
    rw [sub_eq_add_neg, pow2_add 14 (-(p : ℤ))]
    change 2 * f.error m + 8 * f.error op ≤ pow2 14 * u
    norm_num [pow2] at ⊢
    linarith
  have hpow : pow2 (14 - (p : ℤ)) ≤ allowance growth := by
    unfold width at hp
    apply zpow_le_zpow_right₀ (by norm_num : (1 : ℚ) ≤ 2)
    omega
  refine ⟨_, ?_, hres.trans hpow⟩
  change (if m + f.error m ≤ f.largest ∧ f.stepFits m' then
    some (2 * f.error m + f.stepError m') else none) = _
  rw [ite_eq_left fits]

/-- Cap exhaustion and a witnessed exact escape both end the prefix needed
for a comparison. The count convention excludes the escaping update. -/
def Covers (c : ℂ) (cap horizon : ℕ) : Prop :=
  cap ≤ horizon ∨ (0 < horizon ∧ radius ≤ ‖orbit c horizon‖)

def Close (c : ℂ) (w : ℕ → Option ℂ) (horizon : ℕ) (d : ℝ) : Prop :=
  ∀ n ≤ horizon, (∀ j < n, Good (w j)) →
    ∃ v, w n = some v ∧ ‖v - orbit c n‖ ≤ d

private theorem state_at_count {w : ℕ → Option ℂ} {cap count : ℕ}
    (h : outcome w cap = some count) :
    (∀ j < count, Good (w (j + 1))) ∧
      (count < cap → ∃ v, w (count + 1) = some v ∧ radius ≤ ‖v‖) := by
  classical
  unfold outcome at h
  split at h
  · rename_i hex
    cases hs : w (Nat.find hex + 1) with
    | none => simp [hs] at h
    | some v =>
      have he : Nat.find hex = count := by simpa [hs] using h
      have hcap := (Nat.find_spec hex).1
      constructor
      · intro j hj
        exact Classical.not_not.mp (Nat.find_min hex (he ▸ hj) ∘ fun hb => ⟨by omega, hb⟩)
      · intro _
        have hbad := (Nat.find_spec hex).2
        rw [hs] at hbad
        exact ⟨v, he ▸ hs, le_of_not_gt (fun hv => hbad ⟨v, rfl, hv⟩)⟩
  · rename_i hn
    cases h
    exact ⟨fun j hj => Classical.not_not.mp (fun hb => hn ⟨j,hj,hb⟩), fun hb => by omega⟩

private theorem close_escape_next {c u v : ℂ} {eta : ℚ} {w : ℕ → Option ℂ} {j : ℕ}
    (step : Step w c eta) (hc : ‖c‖ < 2 - 5/1024) (he : (eta : ℝ) ≤ 1/1024)
    (hu : radius ≤ ‖u‖) (hv : w j = some v) (hvr : ‖v‖ < radius)
    (hd : ‖v - u‖ ≤ 1/1024) : ¬ Good (w (j + 1)) := by
  obtain ⟨q,hq,hres⟩ := step j v hv hvr
  have hr := norm_sub_rev v u
  have hvLower : 2 - 1/1024 ≤ ‖v‖ := by
    have ht := norm_add_le (u - v) v
    rw [sub_add_cancel] at ht
    rw [← hr] at ht
    change 2 ≤ ‖u‖ at hu
    linarith
  have ht := norm_sub_le (v^2 + c) c
  rw [add_sub_cancel_right, Complex.norm_pow] at ht
  have hh := norm_add_le (v^2 + c - q) q
  rw [sub_add_cancel, norm_sub_rev] at hh
  have hb : radius ≤ ‖q‖ := by
    nlinarith only [ht, hh, hres, hc, he, hvLower, sq_nonneg (‖v‖ - (2 - 1/1024)),
      show radius = 2 from rfl]
  rw [hq]
  simpa [Good] using hb.not_gt

theorem escape_within_one {c : ℂ} {w : ℕ → Option ℂ} {cap horizon : ℕ} {eta : ℚ}
    (hc : ‖c‖ < 2 - 5/1024) (heta : eta ≤ 1/1024) (initial : w 0 = some 0) (step : Step w c eta)
    (cover : Covers c cap horizon) (close : Close c w horizon (1/1024)) :
    ∃ a b, outcome (fun n => some (orbit c n)) cap = some a ∧ outcome w cap = some b ∧
      a ≤ b + 1 ∧ b ≤ a + 1 := by
  let z := fun n => some (orbit c n)
  have hzero : z 0 = some 0 := by simp [z, orbit]
  have exactStep : Step z c 0 := by
    intro j v hv _
    have eq : orbit c j = v := Option.some.inj hv
    exact ⟨orbit c (j + 1), rfl, by rw [orbit,eq,sub_self]; simp⟩
  obtain ⟨a,ha⟩ := count_some exactStep hzero cap
  obtain ⟨b,hb⟩ := count_some step initial cap
  have hca := count_le_cap ha
  have hcb := count_le_cap hb
  have has := state_at_count ha
  have hbs := state_at_count hb
  have hs : min a b + 1 ≤ horizon ∨ a = cap ∧ b = cap := by
    rcases cover with h | ⟨positive, bad⟩
    · omega
    · have hbad : ¬ Good (z ((horizon - 1) + 1)) := by
        rw [show horizon - 1 + 1 = horizon by omega]
        simpa [Good, z] using bad.not_gt
      by_cases h : horizon ≤ cap
      · have hh := count_le_of_bad (by omega : horizon - 1 < cap) hbad ha
        omega
      · omega
  refine ⟨a,b,ha,hb,?_,?_⟩
  · by_contra! h
    have hh : b + 1 ≤ horizon := by omega
    have hl : ∀ j < b + 1, Good (w j) := by
      intro j hj
      cases j with
      | zero => exact ⟨0,initial, by norm_num [radius]⟩
      | succ j => exact hbs.1 j (by omega)
    obtain ⟨u,hu,hur⟩ := hbs.2 (by omega)
    obtain ⟨v,hv,hd⟩ := close (b+1) hh hl
    have hv' : v = u := Option.some.inj (hv.symm.trans hu)
    have hgood := has.1 b (by omega)
    have hnorm : ‖orbit c (b+1)‖ < radius := by simpa [Good,z] using hgood
    have hbad := close_escape_next exactStep hc (by norm_num) hur
      (rfl : z (b+1) = some (orbit c (b+1))) hnorm
      (by rwa [hv', norm_sub_rev] at hd)
    have hle := count_le_of_bad (by omega : b + 1 < cap) hbad ha
    omega
  · by_contra! h
    have hh : a + 1 ≤ horizon := by omega
    have hl : ∀ j < a + 1, Good (w j) := by
      intro j hj
      cases j with
      | zero => exact ⟨0,initial, by norm_num [radius]⟩
      | succ j => exact hbs.1 j (by omega)
    obtain ⟨u,hu,hur⟩ := has.2 (by omega)
    have hu' : orbit c (a+1) = u := Option.some.inj hu
    obtain ⟨v,hv,hd⟩ := close (a+1) hh hl
    obtain ⟨v',hv',hvr⟩ := hbs.1 a (by omega)
    have hnorm : ‖v‖ < radius := (Option.some.inj (hv'.symm.trans hv)) ▸ hvr
    have he : (eta : ℝ) ≤ ((1 / 1024 : ℚ) : ℝ) := by exact_mod_cast heta
    norm_num at he
    have hbad := close_escape_next step hc he hur hv hnorm (hu' ▸ hd)
    have hle := count_le_of_bad (by omega : a + 1 < cap) hbad hb
    omega

private theorem square_difference {u v : ℂ} {m d : ℝ}
    (h : ‖u - v‖ ≤ d) (hm : ‖v‖ ≤ m) :
    ‖u^2 - v^2‖ ≤ (2 * m + d) * d := by
  have hsum := norm_add_le (u-v) (v+v)
  rw [show u-v+(v+v) = u+v by ring] at hsum
  have hv := norm_add_le v v
  rw [show u^2 - v^2 = (u+v)*(u-v) by ring, Complex.norm_mul]
  exact mul_le_mul (by linarith) h (norm_nonneg _) (by linarith [norm_nonneg (u+v)])

private theorem perturb_step {u v a b c : ℂ} {m d eta : ℝ}
    (h : ‖u-v‖ ≤ d) (hm : ‖v‖ ≤ m)
    (ha : a = u^2+c) (hb : ‖b - (v^2+c)‖ ≤ eta) :
    ‖b-a‖ ≤ (2*m+d)*d + eta := by
  have ht := norm_add_le (b - (v^2+c)) ((v^2+c)-a)
  rw [sub_add_sub_cancel] at ht
  rw [ha, add_sub_add_right_eq_sub, norm_sub_rev (v^2) (u^2)] at ht
  rw [ha]
  linarith only [ht, hb, square_difference h hm]

def nextRadius (g : Grid) (eta m d : ℚ) : ℚ := g.up ((2*m+d)*d+eta)

private theorem scaled_step {g : Grid} {c u v w : ℂ} {m d budget eta : ℚ} {scale : ℝ}
    (hu : ‖u - v‖ ≤ scale * d) (hm : ‖v‖ ≤ m)
    (hw : ‖w - (u^2+c)‖ ≤ eta) (hn : 0 ≤ d) (hs : 0 ≤ scale) (hs' : scale ≤ 1)
    (hη : (eta : ℝ) ≤ scale * budget) :
    ‖w-(v^2+c)‖ ≤ scale * (nextRadius g budget m d : ℚ) := by
  have ht := norm_add_le (w - (u^2+c)) ((u^2+c) - (v^2+c))
  rw [sub_add_sub_cancel, add_sub_add_right_eq_sub] at ht
  have hmul : (2 * (m : ℝ) + scale * d) * (scale * d) ≤ (2*m+d)*(scale*d) :=
    mul_le_mul_of_nonneg_right
      (by linarith only [mul_le_of_le_one_left (by exact_mod_cast hn : (0 : ℝ) ≤ d) hs'])
      (by positivity)
  have hround : ((2 * (m : ℝ) + d) * d + budget) ≤ (nextRadius g budget m d : ℚ) := by
    exact_mod_cast g.le_up ((2*m+d)*d+budget)
  have hscaled := mul_le_mul_of_nonneg_left hround hs
  have hf : scale * ((2 * (m : ℝ) + d) * d + budget) = (2*m+d)*(scale*d)+scale*budget := by ring
  rw [hf] at hscaled
  linarith only [ht, square_difference hu hm, hw, hη, hmul, hscaled]

/-- The stored magnitudes start at iterate zero and end just before the
last update. The final state is used to decide whether the prefix is long enough. -/
structure Profile (c : Parameter) where
  magnitudes : Array ℚ
  upper : ∀ i (hi : i < magnitudes.size), ‖orbit c.value i‖ ≤ (magnitudes[i] : ℚ)

def Profile.push {c : Parameter} (p : Profile c) (m : ℚ)
    (h : ‖orbit c.value p.magnitudes.size‖ ≤ m) : Profile c where
  magnitudes := p.magnitudes.push m
  upper i hi := by
    by_cases hj : i < p.magnitudes.size
    · rw [Array.getElem_push_lt hj]
      exact p.upper i hj
    · have he : i = p.magnitudes.size := by simp at hi; omega
      subst i
      simpa using h

inductive EndReason where
  | escaped | cap | referenceUncertain
  deriving DecidableEq, Repr

structure Trace (c : Parameter) (cap : ℕ) where
  profile : Profile c
  finish : EndReason
  covers : finish ≠ .referenceUncertain → Covers c.value cap profile.magnitudes.size

theorem proven_escape {r : Parameter} {z : ℂ} {d : ℚ}
    (h : ‖r.value-z‖ ≤ d) (hb : (2+d)^2 ≤ normSq r) : radius ≤ ‖z‖ := by
  have hnon : 0 ≤ (d : ℝ) := (norm_nonneg _).trans h
  have hs : (2+(d : ℝ))^2 ≤ ‖r.value‖^2 := by
    rw [← normSq_eq]
    exact_mod_cast hb
  have hlt := (sq_le_sq₀ (by positivity : (0 : ℝ) ≤ 2+d) (norm_nonneg _)).mp hs
  have ht := norm_add_le (r.value-z) z
  rw [sub_add_cancel] at ht
  linarith [show radius = 2 from rfl]

/-- Work is linear in the number of updates and the loop stores only an
outward-rounded magnitude per update. The constant parameter is quantized once. -/
def collect (g : Grid) (c anchor : Parameter) (cap : ℕ)
    (anchorError : ‖anchor.value-c.value‖ ≤ (g.slack : ℚ)) (fuel : ℕ)
    (p : Profile c) (q : Parameter) (d : ℚ)
    (enclosed : ‖q.value-orbit c.value p.magnitudes.size‖ ≤ d)
    (remaining : p.magnitudes.size + fuel = cap) : Trace c cap :=
  match fuel with
  | 0 => ⟨p, .cap, fun _ => Or.inl (by omega)⟩
  | fuel+1 =>
    -- Retain small multipliers at near-critical returns. Rounding each
    -- magnitude to a coarse absolute grid can hide those contractions.
    let compact : Grid := ⟨min 256 g.fractionBits⟩
    let m := compact.normUp q
    let profile := p.push (compact.up (m + d)) (by
      have ht := norm_add_le (orbit c.value p.magnitudes.size - q.value) q.value
      rw [sub_add_cancel, norm_sub_rev] at ht
      have hm : (m : ℝ) + d ≤ (compact.up (m + d) : ℚ) := by exact_mod_cast compact.le_up (m+d)
      linarith only [ht, enclosed, compact.normUp_bound q, hm])
    let next := g.quantize (add (mul q q) anchor)
    let error := nextRadius g (2*g.slack) m d
    have nextEnclosed : ‖next.value-orbit c.value profile.magnitudes.size‖ ≤ error := by
      have hj : profile.magnitudes.size = p.magnitudes.size + 1 := by
        simp [profile, Profile.push]
      have hl := g.quantize_error (add (mul q q) anchor)
      rw [norm_sub_rev] at hl
      simp only [value_add, value_mul, ← pow_two] at hl
      have hlocal : ‖next.value-(q.value^2+c.value)‖ ≤ ((2*g.slack : ℚ) : ℝ) := by
        have ht := norm_add_le (next.value-(q.value^2+anchor.value))
          ((q.value^2+anchor.value)-(q.value^2+c.value))
        rw [sub_add_sub_cancel, add_sub_add_left_eq_sub] at ht
        push_cast
        linarith only [ht, hl, anchorError]
      have hh := perturb_step
        (show ‖orbit c.value p.magnitudes.size - q.value‖ ≤ (d : ℝ) by rwa [norm_sub_rev])
        (compact.normUp_bound q) (show orbit c.value (p.magnitudes.size+1) =
          orbit c.value p.magnitudes.size ^ 2 + c.value from rfl)
        hlocal
      rw [hj]
      apply hh.trans
      exact_mod_cast g.le_up ((2*m+d)*d+2*g.slack)
    if 1/16 < error then ⟨profile, .referenceUncertain, fun h => False.elim (h rfl)⟩
    else if h : (2+error)^2 ≤ normSq next then
      ⟨profile, .escaped, fun _ => Or.inr
        ⟨by simp [profile, Profile.push], proven_escape nextEnclosed h⟩⟩
    else collect g c anchor cap anchorError fuel profile next error nextEnclosed (by
      simp [profile, Profile.push]
      omega)

def trace (g : Grid) (c : Parameter) (cap : ℕ) : Trace c cap :=
  collect g c (g.quantize c) cap (by rw [norm_sub_rev]; exact g.quantize_error c) cap
    ⟨#[], by simp⟩ ⟨0,0⟩ 0 (by simp [Parameter.value, orbit, Complex.ext_iff]) (by simp)

/-- Early exit keeps a failed trial from constructing very large radii.
The initial, intermediate, and final states all satisfy the same budget. -/
def passes (g : Grid) (budget : ℚ) : List ℚ → ℚ → Bool
  | [], d => decide (d ≤ 1/1024)
  | m :: ms, d => if d ≤ 1/1024 then passes g budget ms (nextRadius g budget m d) else false

private theorem passes_current {g : Grid} {budget d : ℚ} {ms : List ℚ}
    (h : passes g budget ms d = true) : d ≤ 1/1024 := by
  cases ms <;> simp [passes] at h
  · simpa using h
  · simpa using h.1

private theorem passes_mono {g : Grid} {a b : ℚ} (hab : a ≤ b)
    {ms : List ℚ} (hm : ∀ m ∈ ms, 0 ≤ m) {u v : ℚ} (hu : 0 ≤ u) (ha : 0 ≤ a)
    (hd : u ≤ v) (hp : passes g b ms v = true) : passes g a ms u = true := by
  induction ms generalizing u v with
  | nil => simpa [passes] using hd.trans (passes_current hp)
  | cons m ms ih =>
    have hd' := hd.trans (passes_current hp)
    rw [passes, ite_eq_left hd']
    have hm' := hm m (by simp)
    have next_le : nextRadius g a m u ≤ nextRadius g b m v := by
      unfold nextRadius Grid.up
      refine div_le_div_of_nonneg_right ?_ g.scale_pos.le
      exact_mod_cast Int.ceil_mono (mul_le_mul_of_nonneg_right
        (add_le_add (mul_le_mul (by linarith) hd hu (by linarith)) hab) g.scale_pos.le)
    refine ih (fun x hx => hm x (by simp [hx])) ?_ next_le ?_
    · exact (add_nonneg (mul_nonneg (by linarith : 0 ≤ 2*m+u) hu) ha).trans (g.le_up _)
    · simpa only [passes, ite_eq_left (passes_current hp)] using hp

private theorem passes_prefix (g : Grid) (c : ℂ) (w : ℕ → Option ℂ) (ms : List ℚ)
    {budget eta : ℚ} (ha : 0 ≤ budget) (step : Step w c eta) {scale : ℝ}
    (hs : 0 ≤ scale) (hs' : scale ≤ 1) (hη : (eta : ℝ) ≤ scale * budget)
    {j k : ℕ} {v : ℂ} {d : ℚ} (hv : w j = some v) (he : ‖v-orbit c j‖ ≤ scale*d)
    (hd : 0 ≤ d) (hp : passes g budget ms d = true)
    (hm : ∀ i (hi : i < ms.length), ‖orbit c (j+i)‖ ≤ (ms[i] : ℚ))
    (hl : ∀ i < k, Good (w (j+i))) (hk : k ≤ ms.length) :
    ∃ v', w (j+k) = some v' ∧ ‖v'-orbit c (j+k)‖ ≤ scale * (1/1024) := by
  induction ms generalizing j k v d with
  | nil =>
    have : k = 0 := by simp at hk; omega
    subst k
    have h := passes_current hp
    have hh : (d : ℝ) ≤ ((1 / 1024 : ℚ) : ℝ) := by exact_mod_cast h
    norm_num at hh
    exact ⟨v, by simpa only [Nat.add_zero] using hv,
      by simpa only [Nat.add_zero] using he.trans (mul_le_mul_of_nonneg_left hh hs)⟩
  | cons m ms ih =>
    have hd' := passes_current hp
    cases k with
    | zero =>
      refine ⟨v, by simpa using hv, ?_⟩
      have hh : (d : ℝ) ≤ ((1/1024 : ℚ) : ℝ) := by exact_mod_cast hd'
      simpa using he.trans (mul_le_mul_of_nonneg_left hh hs)
    | succ k =>
      have hgood : ‖v‖ < radius := by simpa [hv, Good] using hl 0 (by omega)
      obtain ⟨next, hnext, hres⟩ := step j v hv hgood
      have hnorm : ‖orbit c j‖ ≤ (m : ℝ) := by
        have hh := hm 0 (by simp)
        change ‖orbit c (j+0)‖ ≤ (m : ℝ) at hh
        simpa only [Nat.add_zero] using hh
      have hnextError : ‖next-orbit c (j+1)‖ ≤ scale*(nextRadius g budget m d : ℚ) := by
        rw [orbit]
        exact scaled_step he hnorm hres hd hs hs' hη
      have hm0 : 0 ≤ m := by exact_mod_cast (norm_nonneg _).trans hnorm
      have he0 := (add_nonneg (mul_nonneg (by linarith : 0 ≤ 2*m+d) hd) ha).trans
        (g.le_up ((2*m+d)*d+budget))
      have hp' : passes g budget ms (nextRadius g budget m d) = true := by
        simpa only [passes, ite_eq_left hd'] using hp
      have hmk (i : ℕ) (hi : i < ms.length) : ‖orbit c (j+1+i)‖ ≤ (ms[i] : ℚ) := by
        have hh := hm (i+1) (by simpa using hi)
        change ‖orbit c (j+(i+1))‖ ≤ (ms[i] : ℚ) at hh
        simpa only [show j+(i+1) = j+1+i by omega] using hh
      have hlk (i : ℕ) (hi : i < k) : Good (w (j+1+i)) := by
        simpa only [show j+(i+1) = j+1+i by omega] using hl (i+1) (by omega)
      simpa only [show j+1+k = j+(k+1) by omega] using
        ih hnext hnextError he0 hp' hmk hlk (by simpa using hk)

theorem Profile.close_of_passes {c : Parameter} (profile : Profile c) (g : Grid) {growth : ℕ}
    (hp : passes g (allowance growth) profile.magnitudes.toList 0 = true)
    {w : ℕ → Option ℂ} {eta : ℚ} (he : 0 ≤ eta) (hle : eta ≤ allowance growth)
    (step : Step w c.value eta) (initial : w 0 = some 0) :
    Close c.value w profile.magnitudes.size ((eta / allowance growth : ℚ) * (1/1024 : ℝ)) := by
  let ratio : ℚ := eta / allowance growth
  have hpos := allowance_pos growth
  have hs : (0 : ℝ) ≤ ratio := by exact_mod_cast div_nonneg he hpos.le
  have hs' : (ratio : ℝ) ≤ 1 := by exact_mod_cast (div_le_one hpos).mpr hle
  have hη : (eta : ℝ) ≤ (ratio : ℝ) * (allowance growth : ℝ) := by
    exact_mod_cast (le_of_eq (div_mul_cancel₀ eta hpos.ne').symm)
  intro n hn hl
  have hm (i : ℕ) (hi : i < profile.magnitudes.toList.length) :
      ‖orbit c.value (0+i)‖ ≤ (profile.magnitudes.toList[i] : ℚ) := by
    simpa using profile.upper i (by simpa using hi)
  simpa [ratio] using passes_prefix g c.value w profile.magnitudes.toList (allowance_pos growth).le
    step hs hs' hη initial (by simp [orbit]) (by norm_num : (0 : ℚ) ≤ 0)
    hp hm (by simpa using hl) (by simpa using hn)

/-- The hypothesis supplied by a manual estimate. The bound applies up
through the first attempted bailout, even to a state on the last update. -/
def Amplification (c : ℂ) (cap growth : ℕ) : Prop :=
  ∃ horizon, Covers c cap horizon ∧ ∀ (w : ℕ → Option ℂ) (eta : ℚ),
    0 ≤ eta → eta ≤ allowance growth → w 0 = some 0 → Step w c eta →
    Close c w horizon ((eta / allowance growth : ℚ) * (1/1024 : ℝ))

theorem assumed_count {b : Region} {c : Parameter} {cap e p growth : ℕ}
    (hb : insideDisk b = true) (hc : b.Contains c) (he : 5 ≤ e) (hp : width growth ≤ p)
    (h : Amplification c.value cap growth) :
    ∃ a k, outcome (fun n => some (orbit c.value n)) cap = some a ∧
      outcome (rounded ⟨e,p⟩ c) cap = some k ∧ a ≤ k + 1 ∧ k ≤ a + 1 := by
  obtain ⟨eta, hr, hη⟩ := format_residual hb he hp
  obtain ⟨hz, step⟩ := roundedResidual_sound ⟨e,p⟩ b hc hr
  have hn : 0 ≤ eta := by
    obtain ⟨w, _, hw⟩ := step 0 0 hz (by norm_num [radius])
    exact_mod_cast (norm_nonneg _).trans hw
  obtain ⟨horizon, cover, close⟩ := h
  apply escape_within_one (norm_of_insideDisk hc hb) (hη.trans (allowance_le growth)) hz step cover
  intro n ht hl
  obtain ⟨v, hv, hd⟩ := close _ eta hn hη hz step n ht hl
  have hrat : ((eta / allowance growth : ℚ) : ℝ) ≤ 1 := by
    exact_mod_cast (div_le_one (allowance_pos growth)).mpr hη
  exact ⟨v, hv, hd.trans (by linarith)⟩

/-- Fixed-width dyadic radii round upward. Leave 32 fractional bits below
the tested residual so replay rounding remains small at the search limit. -/
def calibrate {c : Parameter} {cap : ℕ} (g : Grid) (t : Trace c cap) : Option ℕ :=
  if t.finish == .referenceUncertain then none else
  let ms := t.profile.magnitudes.toList
  let test := fun bits => passes g (allowance bits) ms 0
  let limit := g.fractionBits - 42
  if test limit then
    let bits := bisectWidth (limit.log2 + 1) test 0 limit
    if test bits then some bits else none
  else none

theorem calibrate_sound {c : Parameter} {cap growth : ℕ} {g : Grid} {t : Trace c cap}
    (h : calibrate g t = some growth) : t.finish ≠ .referenceUncertain ∧
      passes g (allowance growth) t.profile.magnitudes.toList 0 = true := by
  unfold calibrate at h
  split at h
  · contradiction
  · rename_i hfinish
    dsimp only at h
    split at h
    · split at h
      · rename_i hpass
        cases h
        exact ⟨by simpa using hfinish, hpass⟩
      · contradiction
    · contradiction

theorem calibrate_amplification {c : Parameter} {cap growth : ℕ} {g : Grid} {t : Trace c cap}
    (h : calibrate g t = some growth) : Amplification c.value cap growth := by
  obtain ⟨finish, check⟩ := calibrate_sound h
  exact ⟨_, t.covers finish, fun _ _ hη hl hz step => t.profile.close_of_passes g check hη hl step hz⟩

theorem calibrated_count {b : Region} {c : Parameter} {cap e p growth : ℕ}
    {g : Grid} {t : Trace c cap} (hb : insideDisk b = true) (hc : b.Contains c)
    (he : 5 ≤ e) (hp : width growth ≤ p) (h : calibrate g t = some growth) :
    ∃ a k, outcome (fun n => some (orbit c.value n)) cap = some a ∧
      outcome (rounded ⟨e,p⟩ c) cap = some k ∧ a ≤ k + 1 ∧ k ≤ a + 1 :=
  assumed_count hb hc he hp (calibrate_amplification h)

private theorem bisect_first (test : ℕ → Bool)
    (mono : ∀ i j, i ≤ j → test i = true → test j = true)
    (fuel lo hi : ℕ) (ord : lo ≤ hi) (span : hi - lo < 2^fuel)
    (highest : test hi = true) (lowest : ∀ i < lo, test i ≠ true) :
    ∀ i < bisectWidth fuel test lo hi, test i ≠ true := by
  induction fuel generalizing lo hi with
  | zero =>
    have h : hi = lo := by simp only [pow_zero] at span; omega
    subst hi
    exact lowest
  | succ fuel ih =>
    by_cases h : lo < hi
    · simp only [bisectWidth, ite_eq_left h]
      rw [pow_succ] at span
      let mid := (lo+hi)/2
      have hmid : lo ≤ mid ∧ mid < hi := by dsimp [mid]; omega
      by_cases hm : test mid = true
      · change ∀ i < (if test mid then bisectWidth fuel test lo mid
          else bisectWidth fuel test (mid+1) hi), test i ≠ true
        rw [ite_eq_left hm]
        exact ih lo mid hmid.1 (by dsimp [mid]; omega) hm lowest
      · change ∀ i < (if test mid then bisectWidth fuel test lo mid
          else bisectWidth fuel test (mid+1) hi), test i ≠ true
        rw [ite_eq_right hm]
        exact ih (mid+1) hi (by omega) (by dsimp [mid]; omega) highest
          (fun i hi hp => hm (mono i mid (by omega) hp))
    · have he : hi = lo := by omega
      subst hi
      simpa [bisectWidth] using lowest

theorem calibrate_minimum {c : Parameter} {cap growth : ℕ} {g : Grid} {t : Trace c cap}
    (h : calibrate g t = some growth) : ∀ i < growth,
      passes g (allowance i) t.profile.magnitudes.toList 0 ≠ true := by
  let ms := t.profile.magnitudes.toList
  let test := fun bits => passes g (allowance bits) ms 0
  let limit := g.fractionBits - 42
  have hnn : ∀ m ∈ ms, 0 ≤ m := by
    intro m hm
    obtain ⟨i, hi, he⟩ := List.mem_iff_getElem.mp hm
    subst m
    have h' : (0 : ℝ) ≤ (t.profile.magnitudes[i]'(by simpa [ms] using hi) : ℚ) :=
      (norm_nonneg _).trans (t.profile.upper i _)
    have h'' : (0 : ℝ) ≤ (ms[i] : ℚ) := by simpa [ms] using h'
    exact_mod_cast h''
  have mono (i j : ℕ) (hle : i ≤ j) (ht : test i = true) : test j = true := by
    have hle' : allowance j ≤ allowance i := zpow_le_zpow_right₀ (by norm_num : (1 : ℚ) ≤ 2)
      (show -(j : ℤ)-10 ≤ -(i : ℤ)-10 by omega)
    exact passes_mono (g := g) (u := 0) (v := 0) hle' hnn le_rfl (allowance_pos j).le le_rfl ht
  have hf := (calibrate_sound h).1
  simp only [calibrate, beq_iff_eq, ite_eq_right hf] at h
  change (if test limit then
    if test (bisectWidth (limit.log2+1) test 0 limit) then
      some (bisectWidth (limit.log2+1) test 0 limit) else none else none) = some growth at h
  split at h
  · rename_i hh
    split at h
    · cases h
      exact bisect_first test mono _ 0 limit (Nat.zero_le _) (by simpa using Nat.lt_log2_self (n := limit))
        hh (by simp)
    · contradiction
  · contradiction

end FractalSharkProofs.DirectPrecision.OrbitAmplification
