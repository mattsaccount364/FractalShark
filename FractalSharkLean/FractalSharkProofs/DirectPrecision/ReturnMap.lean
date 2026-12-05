module

public import FractalSharkProofs.DirectPrecision.Certificates
import Mathlib.Data.Nat.Sqrt
import Mathlib.Tactic.Positivity

/-! A checked enclosure for short blocks of the direct iteration. The shared
    phase data retain the dependence on the starting state and the parameter. -/

@[expose] public section

namespace FractalSharkProofs.DirectPrecision.ReturnMap

open ReferenceOrbit PrecisionEstimate

def add (a b : Parameter) : Parameter := ⟨a.x + b.x, a.y + b.y⟩
def sub (a b : Parameter) : Parameter := ⟨a.x - b.x, a.y - b.y⟩
def mul (a b : Parameter) : Parameter := ⟨a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x⟩
def two (a : Parameter) : Parameter := ⟨2 * a.x, 2 * a.y⟩
def normSq (a : Parameter) : ℚ := a.x ^ 2 + a.y ^ 2

@[simp] theorem value_add (a b : Parameter) : (add a b).value = a.value + b.value := by
  apply Complex.ext <;> simp [add, Parameter.value, Rat.cast_add]

@[simp] theorem value_sub (a b : Parameter) : (sub a b).value = a.value - b.value := by
  apply Complex.ext <;> simp [sub, Parameter.value, Rat.cast_sub]

@[simp] theorem value_mul (a b : Parameter) : (mul a b).value = a.value * b.value := by
  apply Complex.ext <;> simp [mul, Parameter.value, Complex.mul_re, Complex.mul_im]

@[simp] theorem value_two (a : Parameter) : (two a).value = 2 * a.value := by
  apply Complex.ext <;> norm_num [two, Parameter.value, Complex.mul_re, Complex.mul_im]

theorem normSq_eq (a : Parameter) : (normSq a : ℝ) = ‖a.value‖ ^ 2 := by
  rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
  push_cast [normSq, Parameter.value, pow_two]
  rfl

/-- The witness grid is independent of the floating-point format being analyzed.
    A dyadic grid keeps all phase arithmetic and accumulated radii bounded in size. -/
structure Grid where
  fractionBits : ℕ

def Grid.scale (g : Grid) : ℚ := (2 : ℚ) ^ g.fractionBits
def Grid.slack (g : Grid) : ℚ := 2 / g.scale
def Grid.up (g : Grid) (x : ℚ) : ℚ := (⌈x * g.scale⌉ : ℚ) / g.scale
def Grid.down (g : Grid) (x : ℚ) : ℚ := (⌊x * g.scale⌋ : ℚ) / g.scale
def Grid.quantize (g : Grid) (z : Parameter) : Parameter := ⟨g.down z.x, g.down z.y⟩

theorem Grid.scale_pos (g : Grid) : 0 < g.scale := by unfold Grid.scale; positivity
theorem Grid.slack_pos (g : Grid) : 0 < g.slack := div_pos (by norm_num) g.scale_pos

theorem Grid.le_up (g : Grid) (x : ℚ) : x ≤ g.up x :=
  (le_div_iff₀ g.scale_pos).2 (Int.le_ceil _)

theorem Grid.down_error (g : Grid) (x : ℚ) : |x - g.down x| ≤ 1 / g.scale := by
  have h₁ : g.down x ≤ x := (div_le_iff₀ g.scale_pos).2 (Int.floor_le (x * g.scale))
  have h₂ : x ≤ g.down x + 1 / g.scale := by
    rw [Grid.down, ← add_div, le_div_iff₀ g.scale_pos]
    exact (Int.lt_floor_add_one (x * g.scale)).le
  exact (abs_le.mpr ⟨by linarith [div_nonneg (by norm_num : (0 : ℚ) ≤ 1) g.scale_pos.le], by linarith⟩)

theorem Grid.quantize_error (g : Grid) (z : Parameter) :
    ‖z.value - (g.quantize z).value‖ ≤ (g.slack : ℝ) := by
  apply (Complex.norm_le_abs_re_add_abs_im _).trans
  have h := add_le_add (g.down_error z.x) (g.down_error z.y)
  have h' : |z.x - g.down z.x| + |z.y - g.down z.y| ≤ g.slack := by
    unfold Grid.slack
    calc
      _ ≤ 1 / g.scale + 1 / g.scale := h
      _ = 2 / g.scale := by ring
  simpa only [Grid.quantize, Parameter.value, Complex.sub_re, Complex.sub_im,
    Rat.cast_sub, Rat.cast_add, Rat.cast_abs] using
    (show ((|z.x - g.down z.x| + |z.y - g.down z.y| : ℚ) : ℝ) ≤ (g.slack : ℝ) by exact_mod_cast h')

/-- An upper Euclidean norm. Using a component sum at each phase would lose
    a factor approaching √2 at each multiplication along a long return. -/
def Grid.normUp (g : Grid) (z : Parameter) : ℚ :=
  let scaled := ⌈normSq z * g.scale ^ 2⌉.toNat
  ((scaled.sqrt + 1 : ℕ) : ℚ) / g.scale

theorem Grid.normUp_bound (g : Grid) (z : Parameter) : ‖z.value‖ ≤ (g.normUp z : ℝ) := by
  let x := normSq z * g.scale ^ 2
  let n := ⌈x⌉.toNat
  have hx : (x : ℝ) ≤ (n : ℝ) := by
    have h : x ≤ (n : ℚ) := (Int.le_ceil x).trans (by exact_mod_cast (Int.self_le_toNat ⌈x⌉))
    exact_mod_cast h
  have h' : (n : ℝ) < ((n.sqrt + 1 : ℕ) : ℝ) ^ 2 := by
    exact_mod_cast (show n < (n.sqrt + 1) ^ 2 by simpa [pow_two, Nat.succ_eq_add_one] using n.lt_succ_sqrt)
  have hg : (0 : ℝ) < g.scale := by exact_mod_cast g.scale_pos
  have hs : (‖z.value‖ * (g.scale : ℝ)) ^ 2 ≤ ((n.sqrt + 1 : ℕ) : ℝ) ^ 2 := by
    have H := hx.trans h'.le
    dsimp [x] at H
    push_cast at H
    rw [normSq_eq] at H
    simpa only [mul_pow, Nat.cast_add, Nat.cast_one] using H
  unfold Grid.normUp
  push_cast
  apply (le_div_iff₀ hg).mpr
  exact le_of_pow_le_pow_left₀ (by decide : (2 : ℕ) ≠ 0) (by positivity) (by push_cast at hs; exact hs)

structure Phase where
  q : Parameter
  a : Parameter
  b : Parameter
  qNorm : ℚ
  aNorm : ℚ
  bNorm : ℚ
  q_bound : ‖q.value‖ ≤ (qNorm : ℝ)
  a_bound : ‖a.value‖ ≤ (aNorm : ℝ)
  b_bound : ‖b.value‖ ≤ (bNorm : ℝ)

def Phase.create (g : Grid) (q a b : Parameter) : Phase :=
  ⟨q, a, b, g.normUp q, g.normUp a, g.normUp b,
   g.normUp_bound q, g.normUp_bound a, g.normUp_bound b⟩

def Phase.first (g : Grid) (anchor : Parameter) : Phase :=
  Phase.create g anchor ⟨1, 0⟩ ⟨1, 0⟩

def Phase.next (g : Grid) (anchor : Parameter) (p : Phase) : Phase :=
  Phase.create g (g.quantize (add (mul p.q p.q) anchor))
    (g.quantize (two (mul p.q p.a))) (g.quantize (add (two (mul p.q p.b)) ⟨1, 0⟩))

/-- `s` bounds the squared starting norm, and `d` bounds the parameter displacement. -/
def Phase.deviation (p : Phase) (s d error : ℚ) : ℚ := p.aNorm * s + p.bNorm * d + error

def Phase.nextError (g : Grid) (p : Phase) (s d eta error : ℚ) : ℚ :=
  g.up (2 * p.qNorm * error + p.deviation s d error ^ 2 + eta + g.slack * (1 + s + d))

def Phase.model (p : Phase) (initial offset : ℂ) : ℂ :=
  p.q.value + p.a.value * initial ^ 2 + p.b.value * offset

theorem Phase.norm_deviation (p : Phase) {initial offset z : ℂ} {s d error : ℚ}
    (hs : ‖initial‖ ^ 2 ≤ (s : ℝ)) (hd : ‖offset‖ ≤ (d : ℝ))
    (he : ‖z - p.model initial offset‖ ≤ (error : ℝ)) :
    ‖z - p.q.value‖ ≤ (p.deviation s d error : ℝ) := by
  have ha := mul_le_mul p.a_bound hs (by positivity) ((norm_nonneg _).trans p.a_bound)
  have hb := mul_le_mul p.b_bound hd (norm_nonneg _) ((norm_nonneg _).trans p.b_bound)
  rw [← Complex.norm_pow, ← Complex.norm_mul] at ha
  rw [← Complex.norm_mul] at hb
  have h := norm_add_le (z - p.model initial offset)
    (p.a.value * initial ^ 2 + p.b.value * offset)
  rw [show z - p.model initial offset + (p.a.value * initial ^ 2 + p.b.value * offset) = z - p.q.value by
    unfold Phase.model; ring] at h
  push_cast [Phase.deviation]
  linarith only [h, he, ha, hb, norm_add_le (p.a.value * initial ^ 2) (p.b.value * offset)]

private theorem one_value : (⟨1, 0⟩ : Parameter).value = 1 := by
  apply Complex.ext <;> norm_num [Parameter.value]

theorem Phase.enclose_step_raw (g : Grid) (anchor : Parameter) (p : Phase)
    {initial offset z next : ℂ} {s d eta error : ℚ}
    (hs : ‖initial‖ ^ 2 ≤ (s : ℝ)) (hd : ‖offset‖ ≤ (d : ℝ))
    (he : ‖z - p.model initial offset‖ ≤ (error : ℝ))
    (hstep : ‖next - (z ^ 2 + (anchor.value + offset))‖ ≤ (eta : ℝ)) :
    ‖next - (p.next g anchor).model initial offset‖ ≤
      2 * (p.qNorm : ℝ) * error + (p.deviation s d error : ℝ) ^ 2 + eta + (g.slack : ℝ) * (1 + s + d) := by
  let q := p.q.value
  let target := q ^ 2 + anchor.value + (2 * (q * p.a.value)) * initial ^ 2 +
    (2 * (q * p.b.value) + 1) * offset
  have hidentity : z ^ 2 + (anchor.value + offset) - target =
      2 * q * (z - p.model initial offset) + (z - q) ^ 2 := by
    dsimp [target, q, Phase.model]; ring
  have hdev := p.norm_deviation hs hd he
  have hsquare := pow_le_pow_left₀ (norm_nonneg _) hdev 2
  have hlinear := mul_le_mul p.q_bound he (norm_nonneg _) ((norm_nonneg _).trans p.q_bound)
  have htarget : ‖z ^ 2 + (anchor.value + offset) - target‖ ≤
      2 * (p.qNorm : ℝ) * error + (p.deviation s d error : ℝ) ^ 2 := by
    rw [hidentity]
    apply (norm_add_le _ _).trans
    rw [Complex.norm_mul, Complex.norm_mul, Complex.norm_pow]
    norm_num
    linarith only [hsquare, hlinear]
  have hq := g.quantize_error (add (mul p.q p.q) anchor)
  have ha := g.quantize_error (two (mul p.q p.a))
  have hb := g.quantize_error (add (two (mul p.q p.b)) ⟨1, 0⟩)
  have hqa : ‖target - (p.next g anchor).model initial offset‖ ≤
      (g.slack : ℝ) * (1 + s + d) := by
    let qErr := q ^ 2 + anchor.value - (p.next g anchor).q.value
    let aErr := 2 * (q * p.a.value) - (p.next g anchor).a.value
    let bErr := 2 * (q * p.b.value) + 1 - (p.next g anchor).b.value
    have heq : target - (p.next g anchor).model initial offset =
        qErr + aErr * initial ^ 2 + bErr * offset := by
      dsimp [qErr, aErr, bErr, target, Phase.model]; ring
    have hq' : ‖qErr‖ ≤ (g.slack : ℝ) := by simpa [qErr, q, Phase.next, Phase.create, pow_two] using hq
    have ha' : ‖aErr‖ ≤ (g.slack : ℝ) := by simpa [aErr, q, Phase.next, Phase.create] using ha
    have hb' : ‖bErr‖ ≤ (g.slack : ℝ) := by simpa [bErr, q, Phase.next, Phase.create, one_value] using hb
    have hsl : (0 : ℝ) ≤ g.slack := by exact_mod_cast g.slack_pos.le
    have hA := mul_le_mul ha' hs (by positivity) hsl
    have hB := mul_le_mul hb' hd (norm_nonneg _) hsl
    rw [← Complex.norm_pow, ← Complex.norm_mul] at hA
    rw [← Complex.norm_mul] at hB
    rw [heq]
    linarith only [norm_add_le (qErr + aErr * initial ^ 2) (bErr * offset),
      norm_add_le qErr (aErr * initial ^ 2), hq', hA, hB]
  have tri (u v w : ℂ) : ‖u - w‖ ≤ ‖u - v‖ + ‖v - w‖ := by
    simpa only [sub_add_sub_cancel] using norm_add_le (u - v) (v - w)
  linarith only [htarget, hstep, hqa, tri next (z ^ 2 + (anchor.value + offset)) target,
    tri next target ((p.next g anchor).model initial offset)]

theorem Phase.enclose_step (g : Grid) (anchor : Parameter) (p : Phase)
    {initial offset z next : ℂ} {s d eta error : ℚ}
    (hs : ‖initial‖ ^ 2 ≤ (s : ℝ)) (hd : ‖offset‖ ≤ (d : ℝ))
    (he : ‖z - p.model initial offset‖ ≤ (error : ℝ))
    (hstep : ‖next - (z ^ 2 + (anchor.value + offset))‖ ≤ (eta : ℝ)) :
    ‖next - (p.next g anchor).model initial offset‖ ≤ (p.nextError g s d eta error : ℝ) := by
  have hup : ((2 * p.qNorm * error + p.deviation s d error ^ 2 + eta + g.slack * (1 + s + d) : ℚ) : ℝ)
      ≤ (p.nextError g s d eta error : ℝ) := by exact_mod_cast g.le_up _
  push_cast at hup
  exact (p.enclose_step_raw g anchor hs hd he hstep).trans hup

/-- A step of either exact iteration or a rounded format whose intermediate
    range has been checked. The residual includes any initial coordinate cast. -/
def Step (z : ℕ → Option ℂ) (c : ℂ) (eta : ℚ) : Prop :=
  ∀ j w, z j = some w → ‖w‖ ≤ radius →
    ∃ v, z (j + 1) = some v ∧ ‖v - (w ^ 2 + c)‖ ≤ (eta : ℝ)

def tail (g : Grid) (anchor : Parameter) : ℕ → Phase → List Phase
  | 0, _ => []
  | n + 1, p => let next := p.next g anchor; next :: tail g anchor n next

def tailReverse (g : Grid) (anchor : Parameter) : ℕ → Phase → List Phase → List Phase
  | 0, _, acc => acc.reverse
  | n + 1, p, acc =>
    let next := p.next g anchor
    tailReverse g anchor n next (next :: acc)

theorem tailReverse_eq (g : Grid) (anchor : Parameter) (n : ℕ) (p : Phase) (acc : List Phase) :
    tailReverse g anchor n p acc = acc.reverse ++ tail g anchor n p := by
  induction n generalizing p acc with
  | zero => simp [tailReverse, tail]
  | succ n ih => simp [tailReverse, tail, ih, List.append_assoc]

def tailCompiled (g : Grid) (anchor : Parameter) (n : ℕ) (p : Phase) : List Phase :=
  tailReverse g anchor n p []

@[csimp] theorem tail_eq_compiled : @tail = @tailCompiled := by
  funext g anchor n p
  simp [tailCompiled, tailReverse_eq]

inductive Follows (g : Grid) (anchor : Parameter) : Phase → List Phase → Prop
  | nil (p : Phase) : Follows g anchor p []
  | cons (p : Phase) {ps : List Phase} : Follows g anchor (p.next g anchor) ps →
      Follows g anchor p (p.next g anchor :: ps)

theorem tail_follows (g : Grid) (anchor : Parameter) (n : ℕ) (p : Phase) :
    Follows g anchor p (tail g anchor n p) := by
  induction n generalizing p with
  | zero => exact .nil p
  | succ n ih => exact .cons p (ih _)

@[simp] theorem tail_length (g : Grid) (anchor : Parameter) (n : ℕ) (p : Phase) :
    (tail g anchor n p).length = n := by
  induction n generalizing p with
  | zero => rfl
  | succ n ih => simp [tail, ih]

def final (p : Phase) : List Phase → Phase
  | [] => p
  | q :: ps => final q ps

/-- In escape mode only the last phase uses a lower norm bound. All earlier
    phases use the original bailout disk and therefore permit the next step. -/
def scan (g : Grid) (s d eta : ℚ) (escape : Bool) (p : Phase) (error : ℚ) :
    List Phase → Option ℚ
  | [] =>
    let gap := p.deviation s d error
    if escape then
      if 0 ≤ gap ∧ (3 + gap) ^ 2 ≤ normSq p.q then some error else none
    else if p.qNorm + gap ≤ 16 then some error else none
  | q :: ps =>
    if p.qNorm + p.deviation s d error ≤ 16 then
      scan g s d eta escape q (p.nextError g s d eta error) ps
    else none

theorem scan_sound {g : Grid} {anchor : Parameter} {p : Phase} {ps : List Phase}
    (path : Follows g anchor p ps) {s d eta error e₁ : ℚ} {escape : Bool}
    (hscan : scan g s d eta escape p error ps = some e₁)
    {z : ℕ → Option ℂ} {initial offset w : ℂ} {start : ℕ}
    (hs : ‖initial‖ ^ 2 ≤ (s : ℝ)) (hd : ‖offset‖ ≤ (d : ℝ))
    (step : Step z (anchor.value + offset) eta) (hw : z start = some w)
    (herror : ‖w - p.model initial offset‖ ≤ (error : ℝ)) :
    (∀ i < ps.length, Good (z (start + i))) ∧
    ∃ v, z (start + ps.length) = some v ∧
      ‖v - (final p ps).model initial offset‖ ≤ (e₁ : ℝ) ∧
      (if escape then 3 ≤ ‖v‖ else ‖v‖ ≤ radius) := by
  induction path generalizing start w error with
  | nil p =>
    refine ⟨by simp, w, by simpa using hw, ?_⟩
    have hg := p.norm_deviation hs hd herror
    by_cases he : escape = true
    · simp only [scan, he, ite_true] at hscan ⊢
      split at hscan
      · rename_i h
        cases hscan
        refine ⟨herror, ?_⟩
        have hq : (3 + (p.deviation s d e₁ : ℝ)) ^ 2 ≤ ‖p.q.value‖ ^ 2 := by
          rw [← normSq_eq]
          exact_mod_cast h.2
        have hq' : 3 + (p.deviation s d e₁ : ℝ) ≤ ‖p.q.value‖ :=
          le_of_pow_le_pow_left₀ (by decide) (norm_nonneg _) hq
        have ht' := (abs_le.mp (abs_norm_sub_norm_le p.q.value w)).2
        rw [norm_sub_rev] at ht'
        linarith only [hg, hq', ht']
      · contradiction
    · have he' : escape = false := by cases escape <;> simp_all
      simp only [scan, he', Bool.false_eq_true, ite_false] at hscan ⊢
      split at hscan
      · rename_i h
        cases hscan
        refine ⟨herror, ?_⟩
        have h' : (p.qNorm : ℝ) + p.deviation s d e₁ ≤ 16 := by exact_mod_cast h
        have htri := (abs_le.mp (abs_norm_sub_norm_le w p.q.value)).2
        unfold radius
        linarith only [hg, h', htri, p.q_bound]
      · contradiction
  | @cons p ps _ ih =>
    simp only [scan] at hscan
    split at hscan
    · rename_i hp
      have h' : (p.qNorm : ℝ) + p.deviation s d error ≤ 16 := by exact_mod_cast hp
      have hsafe : ‖w‖ ≤ radius := by
        have ht := (abs_le.mp (abs_norm_sub_norm_le w p.q.value)).2
        unfold radius
        linarith only [p.norm_deviation hs hd herror, h', ht, p.q_bound]
      obtain ⟨v, hv, he⟩ := step start w hw hsafe
      have he' := p.enclose_step g anchor hs hd herror he
      obtain ⟨hprefix, x, hx, hxE, hxT⟩ := ih hscan hv he'
      refine ⟨?_, x, ?_, hxE, hxT⟩
      · intro i hi
        cases i with
        | zero => simpa using (show Good (z start) from ⟨w, hw, hsafe⟩)
        | succ i =>
          have hi' : i < ps.length := by simpa using hi
          simpa [Nat.add_right_comm, Nat.add_assoc] using hprefix i hi'
      · simpa [Nat.add_right_comm, Nat.add_assoc] using hx
    · contradiction

structure Trail where
  grid : Grid
  anchor : Parameter
  first : Phase
  rest : List Phase
  last : Phase
  first_eq : first = Phase.first grid anchor
  follows : Follows grid anchor first rest
  last_eq : last = final first rest

def Trail.prepare (g : Grid) (anchor : Parameter) (extra : ℕ) : Trail :=
  let first := Phase.first g anchor
  let rest := tail g anchor extra first
  ⟨g, anchor, first, rest, final first rest, rfl, tail_follows g anchor extra first, rfl⟩

def Trail.length (t : Trail) : ℕ := t.rest.length + 1
def Trail.check (t : Trail) (r d eta : ℚ) (escape : Bool := false) : Option ℚ :=
  scan t.grid (r ^ 2) d eta escape t.first eta t.rest

theorem Trail.check_sound (t : Trail) {r d eta error : ℚ} {escape : Bool}
    (checked : t.check r d eta escape = some error) {z : ℕ → Option ℂ}
    {offset initial : ℂ} {n : ℕ} (hstart : z n = some initial) (hsafe : ‖initial‖ ≤ radius)
    (hr : ‖initial‖ ≤ (r : ℝ)) (hd : ‖offset‖ ≤ (d : ℝ))
    (step : Step z (t.anchor.value + offset) eta) :
    (∀ i, 0 < i → i < t.length → Good (z (n + i))) ∧
    ∃ v, z (n + t.length) = some v ∧ ‖v - t.last.model initial offset‖ ≤ (error : ℝ) ∧
      (if escape then 3 ≤ ‖v‖ else ‖v‖ ≤ radius) := by
  obtain ⟨w, hw, hlocal⟩ := step n initial hstart hsafe
  have hfirst : ‖w - t.first.model initial offset‖ ≤ (eta : ℝ) := by
    rw [t.first_eq]
    have heq : (Phase.first t.grid t.anchor).model initial offset =
        initial ^ 2 + (t.anchor.value + offset) := by
      simp only [Phase.first, Phase.create, Phase.model, one_value, one_mul]
      ring
    rw [heq]
    exact hlocal
  have hs : ‖initial‖ ^ 2 ≤ ((r ^ 2 : ℚ) : ℝ) := by
    push_cast
    exact pow_le_pow_left₀ (norm_nonneg _) hr 2
  obtain ⟨hprefix, v, hv, he, ht⟩ := scan_sound t.follows checked hs hd step hw hfirst
  refine ⟨?_, v, ?_, by simpa only [t.last_eq] using he, ht⟩
  · intro i hi hp
    cases i with
    | zero => omega
    | succ i =>
      have hi' : i < t.rest.length := by unfold Trail.length at hp; omega
      simpa [Nat.add_right_comm, Nat.add_assoc] using hprefix i hi'
  · simpa [Trail.length, Nat.add_right_comm, Nat.add_assoc] using hv

def Trail.endRadius (t : Trail) (r d error : ℚ) : ℚ :=
  t.last.qNorm + t.last.deviation (r ^ 2) d error

theorem Trail.endRadius_sound (t : Trail) {r d error : ℚ} {initial offset v : ℂ}
    (hr : ‖initial‖ ≤ (r : ℝ)) (hd : ‖offset‖ ≤ (d : ℝ))
    (he : ‖v - t.last.model initial offset‖ ≤ (error : ℝ)) : ‖v‖ ≤ (t.endRadius r d error : ℝ) := by
  have hs : ‖initial‖ ^ 2 ≤ ((r ^ 2 : ℚ) : ℝ) := by
    push_cast
    exact pow_le_pow_left₀ (norm_nonneg _) hr 2
  have ht := (abs_le.mp (abs_norm_sub_norm_le v t.last.q.value)).2
  push_cast [Trail.endRadius]
  linarith only [ht, t.last.norm_deviation hs hd he, t.last.q_bound]

end FractalSharkProofs.DirectPrecision.ReturnMap
