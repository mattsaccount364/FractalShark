module

public import FractalSharkProofs.DirectPrecision.PeriodicSweep
import Mathlib.Tactic.Positivity

/-! One shared reference supplies analytic bounds for a rectangle. A tile
    certificate stores a count and an allowance for local arithmetic error. -/

@[expose] public section

namespace FractalSharkProofs.DirectPrecision.ReturnMap

open ReferenceOrbit PrecisionEstimate

private theorem zeroValue : (⟨0, 0⟩ : Parameter).value = 0 := by
  apply Complex.ext <;> norm_num [Parameter.value]

private theorem oneValue : (⟨1, 0⟩ : Parameter).value = 1 := by
  apply Complex.ext <;> norm_num [Parameter.value]

def referenceStop (p : Phase) : Bool := decide (256 < normSq p.q ∨ normSq p.q = 0)

def referenceTail (g : Grid) (anchor : Parameter) : ℕ → Phase → List Phase
  | 0, _ => []
  | fuel + 1, p =>
    if referenceStop p then [] else
      let next := p.next g anchor
      next :: referenceTail g anchor fuel next

def referenceTailRev (g : Grid) (anchor : Parameter) : ℕ → Phase → List Phase → List Phase
  | 0, _, acc => acc.reverse
  | fuel + 1, p, acc =>
    if referenceStop p then acc.reverse else
      let next := p.next g anchor
      referenceTailRev g anchor fuel next (next :: acc)

theorem referenceTailRev_eq (g : Grid) (anchor : Parameter) (fuel : ℕ) (p : Phase) (acc : List Phase) :
    referenceTailRev g anchor fuel p acc = acc.reverse ++ referenceTail g anchor fuel p := by
  induction fuel generalizing p acc with
  | zero => simp [referenceTailRev, referenceTail]
  | succ fuel ih => by_cases h : referenceStop p <;> simp [referenceTailRev, referenceTail, h, ih, List.append_assoc]

def referenceTailCompiled (g : Grid) (anchor : Parameter) (fuel : ℕ) (p : Phase) : List Phase :=
  referenceTailRev g anchor fuel p []

@[csimp] theorem referenceTail_eq_compiled : @referenceTail = @referenceTailCompiled := by
  funext g anchor fuel p
  simp [referenceTailCompiled, referenceTailRev_eq]

theorem referenceTail_follows (g : Grid) (anchor : Parameter) (fuel : ℕ) (p : Phase) :
    Follows g anchor p (referenceTail g anchor fuel p) := by
  induction fuel generalizing p with
  | zero => exact .nil p
  | succ fuel ih =>
    simp only [referenceTail]
    split
    · exact .nil p
    · exact .cons p (ih _)

def Trail.reference (g : Grid) (anchor : Parameter) (extra : ℕ) : Trail :=
  let first := Phase.first g anchor
  let rest := referenceTail g anchor extra first
  ⟨g, anchor, first, rest, final first rest, rfl, referenceTail_follows g anchor extra first, rfl⟩

theorem Follows.take {g : Grid} {anchor : Parameter} {p : Phase} {ps : List Phase}
    (path : Follows g anchor p ps) (n : ℕ) : Follows g anchor p (ps.take n) := by
  induction path generalizing n with
  | nil p => simpa only [List.take_nil] using (Follows.nil (g := g) (anchor := anchor) p)
  | cons p h ih =>
    cases n with
    | zero => exact .nil p
    | succ n => exact .cons p (ih n)

def Trail.prefix (t : Trail) (extra : ℕ) : Trail :=
  let rest := t.rest.take extra
  ⟨t.grid, t.anchor, t.first, rest, final t.first rest, t.first_eq, t.follows.take extra, rfl⟩

def Trail.nearReturn (t : Trail) : Option Trail :=
  ((t.first :: t.rest).findIdx? (fun p => normSq p.q ≤ 1 / (2 : ℚ)^64)).map t.prefix

def Grid.normLow (g : Grid) (z : Parameter) : ℚ := g.normUp z - g.slack

theorem Grid.normLow_bound (g : Grid) (z : Parameter) : (g.normLow z : ℝ) ≤ ‖z.value‖ := by
  let x := normSq z * g.scale ^ 2
  let n := ⌈x⌉.toNat
  have hx : 0 ≤ x := by unfold x normSq; positivity
  have hn : (n : ℝ) ≤ (x : ℝ) + 1 := by
    have hceil : 0 ≤ ⌈x⌉ := Int.ceil_nonneg hx
    have h : (n : ℚ) < x + 1 := by
      dsimp [n]
      rw [← Int.cast_natCast, Int.toNat_of_nonneg hceil]
      exact Int.ceil_lt_add_one x
    exact_mod_cast h.le
  have hsq : ((n.sqrt : ℕ) : ℝ) ^ 2 ≤ (‖z.value‖ * (g.scale : ℝ)) ^ 2 + 1 := by
    have hs : ((n.sqrt : ℕ) : ℝ) ^ 2 ≤ n := by exact_mod_cast (show n.sqrt ^ 2 ≤ n by simpa [pow_two] using n.sqrt_le)
    have H := hs.trans hn
    dsimp [x] at H
    push_cast at H
    rw [normSq_eq] at H
    simpa only [mul_pow] using H
  have hp : (0 : ℝ) < g.scale := by exact_mod_cast g.scale_pos
  have hprod : 0 ≤ ‖z.value‖ * (g.scale : ℝ) := mul_nonneg (norm_nonneg _) hp.le
  have hs : (n.sqrt : ℝ) ≤ ‖z.value‖ * (g.scale : ℝ) + 1 := by
    apply le_of_pow_le_pow_left₀ (by decide : (2 : ℕ) ≠ 0) (by linarith)
    nlinarith only [hsq, hprod]
  unfold Grid.normLow Grid.normUp Grid.slack
  push_cast
  rw [← sub_div, div_le_iff₀ hp]
  change (n.sqrt : ℝ) + 1 - 2 ≤ ‖z.value‖ * (g.scale : ℝ)
  linarith only [hs]

/-- Offsets retain the cancellation at a tile's midpoint instead of measuring
    the entire tile from the nominal phase state. -/
structure TileOffset (b : Region) (t : Trail) where
  mid : Parameter
  radius : ℚ
  distance : ℚ
  distance_nonneg : 0 ≤ distance
  centered : ∀ c, b.Contains c → ‖c.value - (t.anchor.value + mid.value)‖ ≤ (radius : ℝ)
  within : ∀ c, b.Contains c → ‖c.value - t.anchor.value‖ ≤ (distance : ℝ)

def TileOffset.ofRegion (b : Region) (t : Trail) : TileOffset b t := by
  refine ⟨sub b.mid t.anchor, b.distance t.grid b.mid, b.distance t.grid t.anchor, ?_, ?_, ?_⟩
  · unfold Region.distance Grid.normUp
    exact div_nonneg (by positivity) t.grid.scale_pos.le
  · intro c hc
    simpa only [value_sub, add_sub_cancel] using b.distance_bound hc t.grid b.mid
  · intro c hc
    exact b.distance_bound hc t.grid t.anchor

def Phase.centerBand (p : Phase) (g : Grid) (mid : Parameter) (rad error : ℚ) : ℚ × ℚ :=
  let cen := add p.q (mul p.b mid)
  let upper := g.normUp cen
  let pad := p.bNorm * rad + error
  (upper - g.slack - pad, upper + pad)

theorem Phase.centerBand_sound (p : Phase) (g : Grid) {mid : Parameter} {rad error extra : ℚ}
    {offset w : ℂ} (hd : ‖offset - mid.value‖ ≤ (rad : ℝ))
    (he : ‖w - p.model 0 offset‖ ≤ (error : ℝ) + extra) :
    ((p.centerBand g mid rad error).1 : ℝ) - extra ≤ ‖w‖ ∧
      ‖w‖ ≤ ((p.centerBand g mid rad error).2 : ℝ) + extra := by
  let cen := add p.q (mul p.b mid)
  have eq : w - cen.value = (w - p.model 0 offset) + p.b.value * (offset - mid.value) := by
    dsimp only [cen, Phase.model]
    simp only [value_add, value_mul]
    ring
  have hm := mul_le_mul p.b_bound hd (norm_nonneg _) ((norm_nonneg _).trans p.b_bound)
  rw [← Complex.norm_mul] at hm
  have hdist := norm_add_le (w - p.model 0 offset) (p.b.value * (offset - mid.value))
  rw [← eq] at hdist
  have harr := abs_le.mp (abs_norm_sub_norm_le w cen.value)
  have hlo := g.normLow_bound cen
  have hhi := g.normUp_bound cen
  change ((g.normUp cen - g.slack - (p.bNorm * rad + error) : ℚ) : ℝ) - extra ≤ ‖w‖ ∧
    ‖w‖ ≤ ((g.normUp cen + (p.bNorm * rad + error) : ℚ) : ℝ) + extra
  unfold Grid.normLow at hlo
  push_cast at hlo ⊢
  constructor <;> linarith only [hm, hdist, he, harr.1, harr.2, hlo, hhi]

/-- Reuse the stored reference norm well inside the bailout disk. Only a
    nearby comparison needs the tighter norm at the tile midpoint. -/
def Phase.guardBand (p : Phase) (g : Grid) (mid : Parameter) (rad d error : ℚ) : ℚ × ℚ :=
  let upper := p.qNorm + p.deviation 0 d error
  if upper < 2 then (0, upper) else p.centerBand g mid rad error

theorem Phase.guardBand_sound (p : Phase) (g : Grid) {mid : Parameter} {rad d error extra : ℚ}
    {offset w : ℂ} (hd : ‖offset‖ ≤ (d : ℝ)) (hm : ‖offset - mid.value‖ ≤ (rad : ℝ))
    (hx : 0 ≤ extra) (he : ‖w - p.model 0 offset‖ ≤ (error : ℝ) + extra) :
    ((p.guardBand g mid rad d error).1 : ℝ) - extra ≤ ‖w‖ ∧
      ‖w‖ ≤ ((p.guardBand g mid rad d error).2 : ℝ) + extra := by
  unfold Phase.guardBand
  dsimp only
  split
  · have h := p.norm_deviation (by simp : ‖(0 : ℂ)‖ ^ 2 ≤ ((0 : ℚ) : ℝ)) hd
      (show ‖w - p.model 0 offset‖ ≤ ((error + extra : ℚ) : ℝ) by exact_mod_cast he)
    have ht := (abs_le.mp (abs_norm_sub_norm_le w p.q.value)).2
    have hn : (0 : ℝ) ≤ extra := by exact_mod_cast hx
    simp only [Phase.deviation, mul_zero, zero_add] at h ⊢
    push_cast at h ⊢
    constructor <;> linarith only [h, ht, p.q_bound, hn, norm_nonneg w]
  · exact p.centerBand_sound g hm he

structure MarginState where
  error : ℚ := 0
  gain : ℚ := 1
  allowance : ℚ := 1

def MarginState.quadraticCap (state : MarginState) (p : Phase) (d : ℚ) : ℚ :=
  min 1 (p.qNorm + p.bNorm * d + state.error) / 65536

def MarginState.advance (state : MarginState) (p : Phase) (g : Grid) (d guard : ℚ) : MarginState :=
  let k := state.quadraticCap p d
  let slope := 2 * (p.qNorm + p.bNorm * d + state.error) + k
  ⟨p.nextError g 0 d 0 state.error, (⌈slope * state.gain + 1⌉ : ℚ),
    min (min state.allowance (guard / state.gain)) (k / state.gain)⟩

theorem MarginState.advance_sound (state : MarginState) (p : Phase) (g : Grid) (anchor : Parameter)
    {d guard eta : ℚ} {w v offset : ℂ} (hd : ‖offset‖ ≤ (d : ℝ))
    (heta : 0 ≤ eta) (hg : 0 < state.gain)
    (limit : eta ≤ (state.advance p g d guard).allowance)
    (hw : ‖w - p.model 0 offset‖ ≤ ((state.error + state.gain * eta : ℚ) : ℝ))
    (hv : ‖v - (w ^ 2 + (anchor.value + offset))‖ ≤ (eta : ℝ)) :
    ‖v - (p.next g anchor).model 0 offset‖ ≤
      (((state.advance p g d guard).error + (state.advance p g d guard).gain * eta : ℚ) : ℝ) := by
  let k := state.quadraticCap p d
  have hcap : state.gain * eta ≤ k := by
    have hb : eta ≤ k / state.gain := limit.trans (min_le_right _ _)
    simpa only [mul_comm] using (le_div_iff₀ hg).mp hb
  have hcap' : (state.gain : ℝ) * eta ≤ (k : ℝ) := by exact_mod_cast hcap
  have hround := p.enclose_step_raw g anchor (s := 0) (by simp : ‖(0 : ℂ)‖ ^ 2 ≤ ((0 : ℚ) : ℝ)) hd hw hv
  let base : ℚ := 2 * p.qNorm * state.error + p.deviation 0 d state.error ^ 2 + g.slack * (1 + d)
  have hUp : base ≤ p.nextError g 0 d 0 state.error := by
    simpa only [Phase.nextError, add_zero] using g.le_up base
  have hE : (base : ℝ) ≤ (p.nextError g 0 d 0 state.error : ℝ) := by
    exact_mod_cast hUp
  have hK : ((2 * (p.qNorm + p.bNorm * d + state.error) + k) * state.gain + 1 : ℚ) ≤
      (state.advance p g d guard).gain := Int.le_ceil _
  have hK' : ((2 * ((p.qNorm : ℝ) + p.bNorm * d + state.error) + k) * state.gain + 1) * eta ≤
      ((state.advance p g d guard).gain : ℝ) * eta := by
    have H : ((2 * (p.qNorm + p.bNorm * d + state.error) + k) * state.gain + 1 : ℚ) * eta ≤
        (state.advance p g d guard).gain * eta := mul_le_mul_of_nonneg_right hK heta
    exact_mod_cast H
  have hn : 0 ≤ (state.gain : ℝ) * eta := by exact_mod_cast mul_nonneg hg.le heta
  have hquad := mul_le_mul_of_nonneg_left hcap' hn
  change ‖v - (p.next g anchor).model 0 offset‖ ≤
    ((p.nextError g 0 d 0 state.error + (state.advance p g d guard).gain * eta : ℚ) : ℝ)
  simp only [base, Phase.deviation, mul_zero, zero_add, Rat.cast_add, Rat.cast_mul, Rat.cast_pow, Rat.cast_zero,
    Rat.cast_one, Rat.cast_ofNat] at hround hE ⊢
  nlinarith only [hround, hE, hK', hquad]

theorem MarginState.advance_positive (state : MarginState) (p : Phase) (g : Grid) {d guard : ℚ}
    (hg : 0 < state.gain) (he : 0 ≤ state.error) (hd : 0 ≤ d) :
    0 < (state.advance p g d guard).gain ∧ 0 ≤ (state.advance p g d guard).error := by
  have hq : 0 ≤ p.qNorm := by exact_mod_cast (norm_nonneg _).trans p.q_bound
  have hb : 0 ≤ p.bNorm := by exact_mod_cast (norm_nonneg _).trans p.b_bound
  have hu : 0 ≤ p.qNorm + p.bNorm * d + state.error := by positivity
  have hk : 0 ≤ state.quadraticCap p d := div_nonneg (le_min (by norm_num) hu) (by norm_num)
  constructor
  · have hc : 2 * (p.qNorm + p.bNorm * d + state.error) + state.quadraticCap p d ≥ 0 := by positivity
    exact (by positivity : 0 < (2 * (p.qNorm + p.bNorm * d + state.error) + state.quadraticCap p d) * state.gain + 1).trans_le
      (Int.le_ceil _)
  · unfold MarginState.advance Phase.nextError
    dsimp only
    have hs := g.slack_pos.le
    exact (by positivity : 0 ≤ 2 * p.qNorm * state.error + p.deviation 0 d state.error ^ 2 + 0 +
      g.slack * (1 + 0 + d)).trans (g.le_up _)

structure MarginCount where
  count : ℕ
  eta : ℚ
  deriving Inhabited

inductive MarginEnd where
  | escape | cap | spatial | referenceEnd | work | unused
  deriving DecidableEq, Repr, Inhabited

structure MarginResult where
  checked : Option MarginCount := none
  visited : ℕ := 0
  finish : MarginEnd := .unused

/-- `error` encloses spatial variation left over by the affine model. `gain`
    multiplies any uniform local arithmetic error above that spatial bound.
    Stop at the first unresolved comparison or exhausted witness. -/
def checkMargins (g : Grid) (mid : Parameter) (rad d : ℚ) (cap : ℕ)
    (p : Phase) (state : MarginState) (index : ℕ) : List Phase → ℕ → MarginResult
  | _, 0 => ⟨none, index - 1, .work⟩
  | rest, fuel + 1 =>
    let band := p.guardBand g mid rad d state.error
    if 2 ≤ band.1 then
      ⟨some ⟨index - 1, min state.allowance ((band.1 - 2) / (2 * state.gain))⟩, index, .escape⟩
    else if band.2 < 2 then
      let guard := (2 - band.2) / 2
      if cap ≤ index then
        ⟨some ⟨cap, min state.allowance (guard / state.gain)⟩, index, .cap⟩
      else match rest with
        | [] => ⟨none, index, .referenceEnd⟩
        | q :: ps => checkMargins g mid rad d cap q (state.advance p g d guard) (index + 1) ps fuel
    else ⟨none, index, .spatial⟩
termination_by _ fuel => fuel

theorem checkMargins_allowance (g : Grid) (mid : Parameter) (rad d : ℚ) (cap : ℕ)
    (p : Phase) (state : MarginState) (index : ℕ) (ps : List Phase) (fuel : ℕ)
    {out : MarginCount} (h : (checkMargins g mid rad d cap p state index ps fuel).checked = some out) :
    out.eta ≤ state.allowance := by
  induction fuel generalizing p state index ps with
  | zero => simp [checkMargins] at h
  | succ fuel ih =>
    simp only [checkMargins] at h
    split at h
    · cases h; exact min_le_left _ _
    · split at h
      · split at h
        · cases h; exact min_le_left _ _
        · cases ps with
          | nil => contradiction
          | cons p ps => exact (ih _ _ _ _ h).trans ((min_le_left _ _).trans (min_le_left _ _))
      · contradiction

theorem outcome_of_first_bad {z : ℕ → Option ℂ} {cap index : ℕ} {w : ℂ}
    (hi : 0 < index) (hc : index ≤ cap) (prior : ∀ j < index, Good (z j))
    (hw : z index = some w) (hbad : radius ≤ ‖w‖) : outcome z cap = some (index - 1) := by
  classical
  have hb : ¬ Good (z (index - 1 + 1)) := by
    rw [show index - 1 + 1 = index by omega, hw]
    simpa [Good] using hbad
  have hex : ∃ j, j < cap ∧ ¬Good (z (j + 1)) := ⟨index - 1, by omega, hb⟩
  have hle := Nat.find_min' hex ⟨by omega, hb⟩
  have he : Nat.find hex = index - 1 := by
    by_contra hn
    exact (Nat.find_spec hex).2 (prior _ (by omega))
  rw [outcome, dite_eq_left hex, he, show index - 1 + 1 = index by omega, hw]
  rfl

theorem checkMargins_sound {g : Grid} {anchor : Parameter} {p : Phase} {ps : List Phase}
    (path : Follows g anchor p ps) {mid : Parameter} {rad d : ℚ} {cap index fuel : ℕ}
    {state : MarginState} {out : MarginCount}
    (checked : (checkMargins g mid rad d cap p state index ps fuel).checked = some out)
    {z : ℕ → Option ℂ} {offset w : ℂ} {eta : ℚ}
    (hd : ‖offset‖ ≤ (d : ℝ)) (hm : ‖offset - mid.value‖ ≤ (rad : ℝ))
    (hη : 0 ≤ eta) (heta : eta ≤ out.eta) (hgain : 0 < state.gain) (herror : 0 ≤ state.error)
    (hi : 0 < index) (hcap : index ≤ cap) (prior : ∀ j < index, Good (z j))
    (step : Step z (anchor.value + offset) eta) (hw : z index = some w)
    (he : ‖w - p.model 0 offset‖ ≤ ((state.error + state.gain * eta : ℚ) : ℝ)) :
    outcome z cap = some out.count := by
  induction fuel generalizing p ps index w state with
  | zero => simp [checkMargins] at checked
  | succ fuel ih =>
    have bands := p.guardBand_sound g hd hm (mul_nonneg hgain.le hη) (by exact_mod_cast he :
      ‖w - p.model 0 offset‖ ≤ (state.error : ℝ) + ((state.gain * eta : ℚ) : ℝ))
    simp only [checkMargins] at checked
    split at checked
    · rename_i h
      cases checked
      have ht : 2 * state.gain * eta ≤ (p.guardBand g mid rad d state.error).1 - 2 := by
        simpa only [mul_comm, mul_left_comm] using
          (le_div_iff₀ (show 0 < 2 * state.gain by positivity)).mp (heta.trans (min_le_right _ _))
      have ht' : 2 * (state.gain : ℝ) * eta ≤ ((p.guardBand g mid rad d state.error).1 : ℝ) - 2 := by
        exact_mod_cast ht
      have hpos' : 2 ≤ ((p.guardBand g mid rad d state.error).1 : ℝ) := by exact_mod_cast h
      apply outcome_of_first_bad hi hcap prior hw
      push_cast at bands
      unfold radius
      linarith only [ht', bands.1, hpos']
    · split at checked
      · rename_i hinside
        have hi' : ((p.guardBand g mid rad d state.error).2 : ℝ) < 2 := by exact_mod_cast hinside
        let guard := (2 - (p.guardBand g mid rad d state.error).2) / 2
        have safe (h : eta ≤ guard / state.gain) : ‖w‖ < radius := by
          have ht' : (state.gain : ℝ) * eta ≤ (guard : ℝ) := by
            exact_mod_cast (show state.gain * eta ≤ guard by
              simpa only [mul_comm] using (le_div_iff₀ hgain).mp h)
          dsimp [guard] at ht'
          push_cast at bands ht'
          unfold radius
          linarith only [ht', bands.2, hi']
        split at checked
        · rename_i hend
          cases checked
          apply outcome_of_good
          intro j hj
          by_cases hx : j + 1 < index
          · exact prior _ hx
          · rw [show j + 1 = index by omega]
            exact ⟨w, hw, safe (heta.trans (min_le_right _ _))⟩
        · rename_i hc
          cases path with
          | nil p => contradiction
          | cons p path =>
            have hlim := heta.trans (checkMargins_allowance _ _ _ _ _ _ _ _ _ _ checked)
            have hguard : eta ≤ guard / state.gain := (hlim.trans (min_le_left _ _)).trans (min_le_right _ _)
            have hsafe := safe hguard
            obtain ⟨v, hv, hvE⟩ := step index w hw hsafe
            have hv' := state.advance_sound p g anchor hd hη hgain hlim he hvE
            have hd' : 0 ≤ d := by exact_mod_cast (norm_nonneg _).trans hd
            obtain ⟨hg', he'⟩ := state.advance_positive p g hgain herror (guard := guard) hd'
            apply ih path checked hg' he' (by omega) (by omega) ?_ hv hv'
            intro j hj
            by_cases hl : j < index
            · exact prior _ hl
            · have : j = index := by omega
              exact ⟨w, by simpa only [this] using hw, hsafe⟩
      · contradiction

def Trail.margins (t : Trail) (b : Region) (cap fuel : ℕ) : MarginResult :=
  let offset := TileOffset.ofRegion b t
  if 0 < cap then checkMargins t.grid offset.mid offset.radius offset.distance cap t.first {} 1 t.rest fuel
  else ⟨some ⟨0, 1⟩, 0, .cap⟩

theorem Trail.margins_sound (t : Trail) {b : Region} {c : Parameter} (hc : b.Contains c)
    {cap fuel : ℕ} {out : MarginCount} (h : (t.margins b cap fuel).checked = some out)
    {z : ℕ → Option ℂ} (hz : z 0 = some 0) {eta : ℚ} (hη : 0 ≤ eta) (hallow : eta ≤ out.eta)
    (step : Step z c.value eta) : outcome z cap = some out.count := by
  unfold Trail.margins at h
  dsimp only at h
  split at h
  · rename_i hcap
    let tileOffset := TileOffset.ofRegion b t
    let offset := c.value - t.anchor.value
    have hd := tileOffset.within c hc
    have hm : ‖offset - tileOffset.mid.value‖ ≤ (tileOffset.radius : ℝ) := by
      simpa only [offset, sub_sub] using tileOffset.centered c hc
    have hs : Step z (t.anchor.value + offset) eta := by simpa only [offset, add_sub_cancel] using step
    obtain ⟨w, hw, hw'⟩ := hs 0 0 hz (by norm_num [radius])
    have he : ‖w - t.first.model 0 offset‖ ≤ ((0 + 1 * eta : ℚ) : ℝ) := by
      rw [t.first_eq]
      simpa [Phase.first, Phase.create, Phase.model, oneValue] using hw'
    apply checkMargins_sound t.follows h hd hm hη hallow (by norm_num) (by norm_num)
      (by decide : 0 < 1) hcap ?_ hs hw he
    intro i hi
    have : i = 0 := by omega
    exact ⟨0, by simpa only [this] using hz, by norm_num [radius]⟩
  · rename_i hcap
    cases h
    have hc' : cap = 0 := by omega
    simp [hc', outcome]

/-- The witness is independent of the requested format. Its residual bound
    includes the coordinate cast when applied to the rounded orbit. -/
structure Agreement (shell b : Region) (cap : ℕ) where
  count : ℕ
  eta : ℚ
  nonneg : 0 ≤ eta
  sound : ∀ c, shell.Contains c → b.Contains c → ∀ z : ℕ → Option ℂ,
    z 0 = some 0 → Step z c.value eta → outcome z cap = some count

def Agreement.fromMargins {shell b : Region} (t : Trail) (cap fuel : ℕ) :
    MarginResult × Option (Agreement shell b cap) :=
  let result := t.margins b cap fuel
  (result, match h : result.checked with
    | none => none
    | some m => if he : 0 ≤ m.eta then
        some ⟨m.count, m.eta, he, fun _ _ hb _ hz step => t.margins_sound hb h hz he le_rfl step⟩
      else none)

def Agreement.fromAssessment {shell : Region} (a : ShellAssessment shell) (b : Region) (cap : ℕ) :
    Option (Agreement shell b cap) := by
  let r := a.val.range b cap
  exact if h : r.lo = r.hi ∧ 0 ≤ a.val.eta then some ⟨r.lo, a.val.eta, h.2, by
    intro c hs hb z hz step
    obtain ⟨n, hn⟩ := count_some step hz cap
    have hr := a.val.range_sound b (by rwa [a.property]) hb hz step cap
    change r.Covers cap _ at hr
    rw [hn] at hr
    have he : n = r.lo := le_antisymm (hr.2.trans h.1.ge) hr.1
    rw [← he, hn]⟩ else none

def Evidence.agreement {shell : Region} (e : Evidence shell) (b : Region) (cap : ℕ) : Option (Agreement shell b cap) :=
  e.assessments.reverse.findSome? (fun a => Agreement.fromAssessment a b cap)

theorem norm1_le_twice (w : ℂ) : norm1 w ≤ 2 * ‖w‖ := by
  have h := add_le_add (Complex.abs_re_le_norm w) (Complex.abs_im_le_norm w)
  unfold norm1
  linarith only [h]

/-- The elementary cusp estimate also gives a uniform allowance for any
    arithmetic model. It can report precision coverage without a reference. -/
def cuspAgreement (shell b : Region) (cap : ℕ) : Option (Agreement shell b cap) := by
  let limit : ℚ := (1 / (4 * (cap : ℚ)^2) - b.cuspDistance) / 2
  by_cases h : 0 < cap ∧ 0 ≤ limit
  · refine some ⟨cap, limit, h.2, ?_⟩
    intro c _ hb z hz step
    let d : ℝ := b.cuspDistance + 2 * (limit : ℝ)
    have hd : 0 ≤ d := by
      have h₁ : (0 : ℝ) ≤ b.cuspDistance := (norm1_nonneg _).trans (b.cuspDistance_le hb)
      have h₂ : (0 : ℝ) ≤ limit := by exact_mod_cast h.2
      dsimp [d]
      linarith only [h₁, h₂]
    have hp : (0 : ℝ) < cap := by exact_mod_cast h.1
    have hcap : 4 * (cap : ℝ)^2 * d ≤ 1 := by
      have hd' : d = 1 / (4 * (cap : ℝ)^2) := by
        dsimp [d, limit]
        push_cast
        ring
      rw [hd']
      field_simp
      exact le_rfl
    apply cusp_certificate z cap hd hcap hz
    intro j w hw hsize
    have hsafe : ‖w‖ < radius := (Complex.norm_le_abs_re_add_abs_im _).trans_lt (hsize.trans_lt (by norm_num [radius]))
    obtain ⟨v, hv, he⟩ := step j w hw hsafe
    refine ⟨v, hv, ?_⟩
    have ht := norm1_sub_triangle v (w ^ 2 + c.value) (w ^ 2 + cusp)
    rw [add_sub_add_left_eq_sub] at ht
    dsimp [d]
    linarith only [ht, b.cuspDistance_le hb, norm1_le_twice (v - (w ^ 2 + c.value)), he]
  · exact none

def betterAgreement {shell b : Region} {cap : ℕ} (a c : Option (Agreement shell b cap)) :
    Option (Agreement shell b cap) :=
  match a, c with
  | some x, some y => if x.eta ≤ y.eta then c else a
  | none, _ => c
  | _, none => a

def Agreement.exactBounds {shell b : Region} {cap : ℕ} (a : Option (Agreement shell b cap))
    (base : CountRange) : CountRange :=
  if let some c := a then tighten base ⟨c.count, c.count, .referenceMargin⟩ else base

def Agreement.roundedBounds {shell b : Region} {cap : ℕ} (a : Option (Agreement shell b cap))
    (eta : Option ℚ) (base : CountRange) : CountRange :=
  match a, eta with
  | some c, some e => if e ≤ c.eta then tighten base ⟨c.count, c.count, .referenceMargin⟩ else base
  | _, _ => base

theorem Agreement.exactBounds_sound {shell b : Region} {cap : ℕ} (a : Option (Agreement shell b cap))
    {c : Parameter} (hs : shell.Contains c) (hb : b.Contains c) {base : CountRange}
    (hbase : base.Covers cap (outcome (fun n => some (orbit c.value n)) cap)) :
    (Agreement.exactBounds a base).Covers cap (outcome (fun n => some (orbit c.value n)) cap) := by
  cases a with
  | none => exact hbase
  | some a =>
    apply tighten_sound hbase
    rw [a.sound c hs hb _ (by simp [orbit]) (exact_step c a.eta a.nonneg)]
    exact ⟨le_rfl, le_rfl⟩

theorem Agreement.roundedBounds_sound {shell b : Region} {cap : ℕ} (a : Option (Agreement shell b cap))
    (f : Format) {c : Parameter} (hs : shell.Contains c) (hb : b.Contains c) {base : CountRange}
    (hbase : base.Covers cap (outcome (rounded f c) cap)) :
    (Agreement.roundedBounds a (roundedResidual f shell) base).Covers cap (outcome (rounded f c) cap) := by
  cases a with
  | none => exact hbase
  | some a =>
    cases he : roundedResidual f shell with
    | none => simpa only [Agreement.roundedBounds, he] using hbase
    | some e =>
      simp only [Agreement.roundedBounds]
      split
      · rename_i h
        obtain ⟨hz, step⟩ := roundedResidual_sound f shell hs he
        apply tighten_sound hbase
        rw [a.sound c hs hb _ hz (Step.weaken step h)]
        exact ⟨le_rfl, le_rfl⟩
      · exact hbase

theorem Agreement.rounded_eq_exact {shell b : Region} {cap : ℕ} (a : Agreement shell b cap)
    (f : Format) {c : Parameter} (hs : shell.Contains c) (hb : b.Contains c) {eta : ℚ}
    (h : roundedResidual f shell = some eta) (he : eta ≤ a.eta) :
    outcome (rounded f c) cap = outcome (fun n => some (orbit c.value n)) cap := by
  obtain ⟨hz, hs'⟩ := roundedResidual_sound f shell hs h
  rw [a.sound c hs hb _ hz (Step.weaken hs' he),
    a.sound c hs hb _ (by simp [orbit]) (exact_step c a.eta a.nonneg)]

set_option maxHeartbeats 600000 in
/-- A successful range check stays valid as the mantissa increases at fixed
    exponent width. The uniform operand cap is affine in the rounding unit. -/
theorem roundedResidual_monotone (b : Region) {e p q : ℕ} (hpq : p ≤ q) {eta : ℚ}
    (h : roundedResidual ⟨e, p⟩ b = some eta) :
    ∃ smaller, roundedResidual ⟨e, q⟩ b = some smaller ∧ smaller ≤ eta := by
  let f : Format := ⟨e, p⟩
  let g : Format := ⟨e, q⟩
  let v := pow2 f.emin
  let m := b.magnitude
  have hm : 0 ≤ m := by unfold m Region.magnitude Interval.magnitude; positivity
  have hv : 0 < v := pow2_pos _
  have hf : 0 < f.unit := pow2_pos _
  have hg : 0 < g.unit := pow2_pos _
  have hu : g.unit ≤ f.unit := by
    apply zpow_le_zpow_right₀ (by norm_num : (1 : ℚ) ≤ 2)
    have H : (p : ℤ) ≤ q := by exact_mod_cast hpq
    change - (q : ℤ) ≤ - (p : ℤ)
    omega
  have err {x y : ℚ} (hx : 0 ≤ x) (hxy : x ≤ y) : g.error x ≤ f.error y := by
    change (x + v) * g.unit ≤ (y + v) * f.unit
    exact mul_le_mul (add_le_add hxy le_rfl) hu hg.le (by linarith only [hx, hxy, hv])
  have hmax : f.largest ≤ g.largest := by
    change (2 - 2 * f.unit) * pow2 f.emax ≤ (2 - 2 * g.unit) * pow2 f.emax
    exact mul_le_mul_of_nonneg_right (by linarith) (pow2_pos _).le
  let M := m + 2 * f.error m
  let N := m + 2 * g.error m
  let F := operandCap M
  let G := operandCap N
  have hM : 0 ≤ M := by unfold M; linarith only [hm, f.error_nonneg hm]
  have hN : 0 ≤ N := by unfold N; linarith only [hm, g.error_nonneg hm]
  have hMN : N ≤ M := by unfold N M; linarith only [err hm le_rfl]
  have hGF : G ≤ F := by unfold G F operandCap; linarith only [hMN]
  have hGp : 0 < G := by unfold G operandCap; positivity
  have hFp : 0 < F := hGp.trans_le hGF
  have hErr := err hGp.le hGF
  -- G·u_f ≥ F·u_g because the terms quadratic in the rounding units cancel.
  have hscale : F * g.unit ≤ G * f.unit := by
    have he : 0 ≤ (1024 + 2 * m) * (f.unit - g.unit) := mul_nonneg (by positivity) (sub_nonneg.mpr hu)
    change (1024 + 2 * (m + 2 * ((m + v) * f.unit))) * g.unit ≤
      (1024 + 2 * (m + 2 * ((m + v) * g.unit))) * f.unit
    nlinarith only [he]
  have hfit : m + f.error m ≤ f.largest ∧ f.stepFits M := by
    have H : (if m + f.error m ≤ f.largest ∧ f.stepFits M then some (2 * f.error m + f.stepError M)
      else none) = some eta := h
    by_contra hn
    simp [hn] at H
  have hsmall : g.error G ≤ G / 8 := by
    apply (mul_le_mul_iff_right₀ hFp).mp
    have hh : F * ((G + v) * g.unit) ≤ G * ((F + v) * f.unit) := by
      have HA := mul_le_mul_of_nonneg_left hu (show 0 ≤ F * G by positivity)
      have HB := mul_le_mul_of_nonneg_left hscale hv.le
      nlinarith only [HA, HB]
    have hs : (F + v) * f.unit ≤ F / 8 := hfit.2.1
    have hsg := mul_le_mul_of_nonneg_left hs hGp.le
    change F * ((G + v) * g.unit) ≤ F * (G / 8)
    nlinarith only [hh, hsg]
  have hfit' : m + g.error m ≤ g.largest ∧ g.stepFits N := by
    refine ⟨(add_le_add le_rfl (err hm le_rfl)).trans ?_, hsmall, ?_⟩
    · exact (by linarith only [hfit.1, hmax])
    · exact (add_le_add hGF hErr).trans (hfit.2.2.trans hmax)
  have hEta : eta = 2 * f.error m + f.stepError M := by
    have H : roundedResidual f b = some eta := h
    unfold roundedResidual at H
    change (if m + f.error m ≤ f.largest ∧ f.stepFits M then some (2 * f.error m + f.stepError M)
      else none) = some eta at H
    rw [ite_eq_left hfit] at H
    exact (Option.some.inj H).symm
  refine ⟨2 * g.error m + g.stepError N, ?_, ?_⟩
  · change (if m + g.error m ≤ g.largest ∧ g.stepFits N then some (2 * g.error m + g.stepError N)
      else none) = some (2 * g.error m + g.stepError N)
    rw [ite_eq_left hfit']
  · rw [hEta]
    change 2 * g.error m + 8 * g.error G ≤ 2 * f.error m + 8 * f.error F
    linarith only [hErr, err hm le_rfl]

def coveredPixels (tiles : List (ℕ × Option ℚ)) (eta : ℚ) : ℕ :=
  (tiles.map fun (weight, allowed) => if allowed.any (fun limit => eta ≤ limit) then weight else 0).sum

theorem coveredPixels_mono (tiles : List (ℕ × Option ℚ)) {smaller larger : ℚ} (h : smaller ≤ larger) :
    coveredPixels tiles larger ≤ coveredPixels tiles smaller := by
  induction tiles with
  | nil => exact le_rfl
  | cons tile tiles ih =>
    obtain ⟨weight, allowed⟩ := tile
    cases allowed with
    | none => simpa [coveredPixels] using ih
    | some limit =>
      by_cases hl : larger ≤ limit
      · simpa [coveredPixels, hl, h.trans hl] using add_le_add_left ih weight
      · simp [coveredPixels, hl] at ih ⊢
        split <;> omega

def sufficient (shell : Region) (tiles : List (ℕ × Option ℚ)) (exp pixels bits : ℕ) : Bool :=
  (roundedResidual ⟨exp, bits⟩ shell).any (fun eta => pixels ≤ coveredPixels tiles eta)

theorem sufficient_monotone (shell : Region) (tiles : List (ℕ × Option ℚ)) (exp pixels : ℕ)
    {p q : ℕ} (hpq : p ≤ q) (h : sufficient shell tiles exp pixels p = true) :
    sufficient shell tiles exp pixels q = true := by
  unfold sufficient at h ⊢
  cases hres : roundedResidual ⟨exp, p⟩ shell with
  | none => simp [hres] at h
  | some eta =>
    obtain ⟨smaller, hsmall, hle⟩ := roundedResidual_monotone shell hpq hres
    have hn : pixels ≤ coveredPixels tiles eta := by simpa [hres] using h
    simpa [hsmall] using hn.trans (coveredPixels_mono tiles hle)

def bisectWidth (passes : ℕ) (test : ℕ → Bool) (lo hi : ℕ) : ℕ :=
  match passes with
  | 0 => hi
  | fuel + 1 =>
    if lo < hi then
      let mid := (lo + hi) / 2
      if test mid then bisectWidth fuel test lo mid else bisectWidth fuel test (mid + 1) hi
    else hi

def requiredWidth (shell : Region) (tiles : List (ℕ × Option ℚ)) (exp pixels : ℕ) : Option ℕ :=
  let test := sufficient shell tiles exp pixels
  if test 16384 then
    let p := bisectWidth 15 test 3 16384
    if test p then some p else none
  else none

theorem requiredWidth_sound {shell : Region} {tiles : List (ℕ × Option ℚ)} {exp pixels p q : ℕ}
    (h : requiredWidth shell tiles exp pixels = some p) (hpq : p ≤ q) :
    sufficient shell tiles exp pixels q = true := by
  unfold requiredWidth at h
  dsimp only at h
  split at h
  · split at h
    · rename_i hs
      cases h
      exact sufficient_monotone shell tiles exp pixels hpq hs
    · contradiction
  · contradiction

noncomputable def pixelAgrees (f : Format) (cap : ℕ) (s : Screen) (xy : ℕ × ℕ) : Bool :=
  let c := s.pixel xy.1 xy.2
  decide (outcome (rounded f c) cap = outcome (fun n => some (orbit c.value n)) cap)

/-- Agreement mass counts each proved pixel once. The remaining pixels may
    also agree, so the computed mass is a lower bound on actual agreement. -/
theorem viewport_coverage_sound (screen : Screen) (cap budget : ℕ) (f : Format)
    (priority : Tile → Tile → Ordering) (hz : 0 < screen.zoom)
    (certificate : (tile : Tile) → Option (Agreement ((Screen.root screen).region screen) (tile.region screen) cap))
    {eta : ℚ} (hres : roundedResidual f ((Screen.root screen).region screen) = some eta) :
    let root := Screen.root screen
    let tiles := partitionWith priority root budget
    coveredPixels (tiles.map fun tile => (tile.weight, (certificate tile).map (·.eta))) eta ≤
      root.pixels.countP (pixelAgrees f cap screen) := by
  dsimp only
  let root := Screen.root screen
  let tiles := partitionWith priority root budget
  let good := pixelAgrees f cap screen
  have hperm := partitionWith_pixels_perm priority root budget
  rw [← hperm.countP_eq good]
  rw [List.countP_flatMap]
  change coveredPixels (tiles.map fun tile => (tile.weight, (certificate tile).map (·.eta))) eta ≤
    (tiles.map fun tile => tile.pixels.countP good).sum
  have hpitch : 0 ≤ screen.pitch := by
    unfold Screen.pitch Screen.spanY
    exact div_nonneg (div_nonneg (by norm_num) hz.le) (by positivity)
  have one (tile : Tile) (ht : tile ∈ tiles) :
      (if (certificate tile).any (fun a => eta ≤ a.eta) then tile.weight else 0) ≤ tile.pixels.countP good := by
    split
    · rename_i h
      cases hc : certificate tile with
      | none => simp [hc] at h
      | some a =>
        have ha : eta ≤ a.eta := by simpa [hc] using h
        have he : tile.pixels.countP good = tile.pixels.length := by
          apply List.countP_eq_length.mpr
          intro xy hxy
          have hp := Tile.mem_pixels.mp hxy
          have ht' := root.region_contains screen (partitionWith_contains ht hp) hpitch
          have hu := tile.region_contains screen hp hpitch
          exact decide_eq_true (a.rounded_eq_exact f ht' hu hres ha)
        rw [he, Tile.pixels_length]
    · exact Nat.zero_le _
  have Hall (ts : List Tile) (sub : ∀ t ∈ ts, t ∈ tiles) :
      coveredPixels (ts.map fun tile => (tile.weight, (certificate tile).map (·.eta))) eta ≤
        (ts.map fun tile => tile.pixels.countP good).sum := by
    induction ts with
    | nil => exact le_rfl
    | cons t ts ih =>
      have hl := one t (sub t (by simp))
      have hr := ih fun t' ht' => sub t' (List.mem_cons_of_mem _ ht')
      simpa [coveredPixels, Option.any_map, Function.comp_def] using add_le_add hl hr
  exact Hall tiles fun _ h => h

theorem viewport_requiredWidth_sound (screen : Screen) (cap budget exp pixels : ℕ)
    (priority : Tile → Tile → Ordering) (hz : 0 < screen.zoom)
    (certificate : (tile : Tile) → Option (Agreement ((Screen.root screen).region screen) (tile.region screen) cap))
    {p q : ℕ} (hpq : p ≤ q)
    (h : requiredWidth ((Screen.root screen).region screen)
      ((partitionWith priority (Screen.root screen) budget).map fun tile =>
        (tile.weight, (certificate tile).map (·.eta))) exp pixels = some p) :
    pixels ≤ (Screen.root screen).pixels.countP (pixelAgrees ⟨exp, q⟩ cap screen) := by
  have hs := requiredWidth_sound h hpq
  unfold sufficient at hs
  cases hr : roundedResidual ⟨exp, q⟩ ((Screen.root screen).region screen) with
  | none => simp [hr] at hs
  | some eta =>
    have hn : pixels ≤ coveredPixels ((partitionWith priority (Screen.root screen) budget).map fun t =>
        (t.weight, (certificate t).map (·.eta))) eta := by simpa [hr] using hs
    exact hn.trans (viewport_coverage_sound screen cap budget ⟨exp, q⟩ priority hz certificate hr)

end FractalSharkProofs.DirectPrecision.ReturnMap
