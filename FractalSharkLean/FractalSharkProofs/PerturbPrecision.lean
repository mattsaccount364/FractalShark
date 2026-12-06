module

public import FractalSharkProofs.DirectPrecision.Resolution
public import FractalSharkProofs.DirectPrecision.ReturnMap

/-! Checked interval execution of the scalar perturbation loop. Each straight-line
program serves both as the rational specification and as the tile checker. -/

@[expose] public section

namespace FractalSharkProofs.PerturbPrecision

open DirectPrecision ReferenceOrbit.PrecisionEstimate

inductive Arithmetic where
  | exact (gridBits : ℕ)
  | binary (format : Format)

/-- The grid encloses exact arithmetic only in the checker. The point semantics
of exact arithmetic is the identity. -/
def Arithmetic.scalar : Arithmetic → ℚ → Option ℚ
  | .exact _, x => some x
  | .binary f, x => f.checked x

abbrev Covers (a : Interval) (x : ℚ) := a.lo ≤ x ∧ x ≤ a.hi

private theorem covers_real {a : Interval} {x : ℚ} : Covers a x ↔ a.Contains x := by
  simp [Covers, Interval.Contains]

/-- For a tile with several possible values, use half the spacing of its
largest occupied binade as a uniform roundoff bound. The power-of-two grid
prevents denominator growth on long orbits. Point intervals round exactly. -/
def Arithmetic.enclose (mode : Arithmetic) (a : Interval) : Option Interval :=
  match mode with
  | .exact bits => some (a.rounded bits)
  | .binary f =>
    if a.lo = a.hi then (f.checked a.lo).map Interval.point
    else
      let k := max f.emin (Int.log 2 a.magnitude)
      let unit := pow2 (k - (f.mantissaBits : ℤ))
      let lo := (⌊a.lo / unit⌋ - 1 : ℤ) * unit
      let hi := (⌈a.hi / unit⌉ + 1 : ℤ) * unit
      if max |lo| |hi| ≤ f.largest then some ⟨lo,hi⟩ else none

theorem Arithmetic.enclose_sound {m : Arithmetic} {a b : Interval} {x : ℚ}
    (hx : Covers a x) (h : m.enclose a = some b) :
    ∃ y, m.scalar x = some y ∧ Covers b y := by
  cases m with
  | exact bits =>
    simp only [enclose, Option.some.injEq] at h
    exact ⟨x, rfl, h ▸ covers_real.mpr (Interval.rounded_contains (covers_real.mp hx) bits)⟩
  | binary f =>
    simp only [enclose] at h
    split at h
    · rename_i he
      obtain rfl : x = a.lo := le_antisymm (hx.2.trans_eq he.symm) hx.1
      cases hc : f.checked a.lo with
      | none => simp [hc] at h
      | some y =>
        simp [hc] at h
        exact ⟨y, hc, h ▸ ⟨le_rfl,le_rfl⟩⟩
    · let k := max f.emin (Int.log 2 a.magnitude)
      let u := pow2 (k - (f.mantissaBits : ℤ))
      have hu : 0 < u := pow2_pos _
      have hm : |x| ≤ a.magnitude := by
        exact_mod_cast Interval.abs_le_magnitude (covers_real.mp hx)
      have herr : |f.round x - x| ≤ u := by
        by_cases hz : x = 0
        · simp [hz, Format.round, hu.le]
        · have hl := Int.log_mono_right (abs_pos.mpr hz) hm (b := 2)
          have hs : f.spacing x / 2 ≤ u := by
            change pow2 (max f.emin (Int.log 2 |x|) - f.mantissaBits + 1) / 2 ≤ _
            rw [pow2_add]
            simp only [pow2, zpow_one, mul_div_cancel_right₀ _ (by norm_num : (2 : ℚ) ≠ 0)]
            exact zpow_le_zpow_right₀ (by norm_num : (1 : ℚ) ≤ 2)
              (sub_le_sub_right (max_le_max_left _ hl) _)
          simpa only [Format.round, ite_eq_right hz] using
            (nearestGrid_error x (show 0 < f.spacing x from pow2_pos _)).trans hs
      let lo : ℚ := (⌊a.lo / u⌋ - 1 : ℤ) * u
      let hi : ℚ := (⌈a.hi / u⌉ + 1 : ℤ) * u
      have hb : lo ≤ f.round x ∧ f.round x ≤ hi := by
        have h₁ := (le_div_iff₀ hu).mp (Int.floor_le (a.lo / u))
        have h₂ := (div_le_iff₀ hu).mp (Int.le_ceil (a.hi / u))
        dsimp [lo, hi]
        push_cast
        constructor <;> linarith [hx.1, hx.2, (abs_le.mp herr).1, (abs_le.mp herr).2]
      change (if max |lo| |hi| ≤ f.largest then some ⟨lo, hi⟩ else none) = some b at h
      split at h
      · rename_i fit
        have hh : |f.round x| ≤ f.largest := abs_le.mpr ⟨by
            linarith [neg_abs_le lo, (le_max_left |lo| |hi|).trans fit, hb.1],
          hb.2.trans ((le_abs_self _).trans ((le_max_right _ _).trans fit))⟩
        obtain rfl := Option.some.inj h
        exact ⟨f.round x, by simp [scalar, Format.checked, hh], hb⟩
      · contradiction

/-- Small expression language for the rounded scalar instructions. Literals
and register reads have already been delivered to the working format. -/
inductive Expr where
  | lit (x : ℚ)
  | reg (i : ℕ)
  | add (a b : Expr)
  | sub (a b : Expr)
  | mul (a b : Expr)
  | sq (a : Expr)

structure Domain (α : Type) where
  lit : ℚ → α
  add : α → α → Option α
  sub : α → α → Option α
  mul : α → α → Option α
  sq : α → Option α
  lt : α → α → Option Bool

def points (m : Arithmetic) : Domain ℚ :=
  ⟨id, fun x y => m.scalar (x+y), fun x y => m.scalar (x-y), fun x y => m.scalar (x*y),
   fun x => m.scalar (x^2), fun x y => some (decide (x < y))⟩

def boxes (m : Arithmetic) : Domain Interval :=
  ⟨Interval.point, fun x y => m.enclose (x.add y), fun x y => m.enclose (x.sub y),
   fun x y => m.enclose (x.mul y), fun x => m.enclose x.square,
   fun x y => if x.hi < y.lo then some true else if y.hi ≤ x.lo then some false else none⟩

def Expr.eval {α : Type} (d : Domain α) (r : ℕ → α) : Expr → Option α
  | .lit x => some (d.lit x)
  | .reg i => some (r i)
  | .add a b => do d.add (← a.eval d r) (← b.eval d r)
  | .sub a b => do d.sub (← a.eval d r) (← b.eval d r)
  | .mul a b => do d.mul (← a.eval d r) (← b.eval d r)
  | .sq a => do d.sq (← a.eval d r)

/-- A failed interval calculation makes no assertion about the point result. -/
def Refines {α β : Type} (rel : α → β → Prop) (a : Option α) (b : Option β) : Prop :=
  ∀ v, a = some v → ∃ w, b = some w ∧ rel v w

private theorem bind_refines {α β γ δ : Type} {r : α → β → Prop} {s : γ → δ → Prop}
    {a : Option α} {b : Option β} {f : α → Option γ} {g : β → Option δ}
    (h : Refines r a b) (h' : ∀ x y, r x y → Refines s (f x) (g y)) :
    Refines s (a.bind f) (b.bind g) := by
  intro v hv
  cases ha : a with
  | none => simp [ha] at hv
  | some x =>
    obtain ⟨y,hy,hr⟩ := h x ha
    simpa [hy] using h' x y hr v (by simpa [ha] using hv)

theorem Expr.eval_sound (e : Expr) (m : Arithmetic) {r : ℕ → Interval} {p : ℕ → ℚ}
    (hr : ∀ i, Covers (r i) (p i)) :
    Refines Covers (e.eval (boxes m) r) (e.eval (points m) p) := by
  induction e with
  | lit x => exact fun _ h => Option.some.inj h ▸ ⟨x,rfl,le_rfl,le_rfl⟩
  | reg i => exact fun _ h => Option.some.inj h ▸ ⟨p i,rfl,hr i⟩
  | sq a ih =>
    apply bind_refines ih
    intro x y hy v hv
    apply Arithmetic.enclose_sound _ hv
    exact covers_real.mpr (by simpa using Interval.square_contains (covers_real.mp hy))
  | add a b ia ib | sub a b ia ib | mul a b ia ib =>
    apply bind_refines ia
    intro x u hu
    apply bind_refines ib
    intro y v hv w hw
    apply Arithmetic.enclose_sound _ hw
    first
    | exact covers_real.mpr (by simpa using Interval.add_contains (covers_real.mp hu) (covers_real.mp hv))
    | exact covers_real.mpr (by simpa using Interval.sub_contains (covers_real.mp hu) (covers_real.mp hv))
    | exact covers_real.mpr (by simpa using Interval.mul_contains (covers_real.mp hu) (covers_real.mp hv))

/-- Registers 0,1 carry the current state; 2,3 contain the pixel parameter
or offset. Temporary registers are local to a single attempted update. -/
inductive Program where
  | write (dest : ℕ) (e : Expr) (next : Program)
  | branch (a b : Expr) (yes no : Program)
  | keep (cursor : ℕ) (x y : ℕ)
  | escape
  | exhausted (reason : String)

structure State (α : Type) where
  cursor : ℕ
  x : α
  y : α

inductive Event (α : Type) where
  | keep (s : State α)
  | escape
  | exhausted (reason : String)

def Program.run {α : Type} (d : Domain α) (r : ℕ → α) : Program → Option (Event α)
  | .write dest e next => do
    let v ← e.eval d r
    next.run d (fun i => if i = dest then v else r i)
  | .branch a b yes no => do
    let v ← d.lt (← a.eval d r) (← b.eval d r)
    if v then yes.run d r else no.run d r
  | .keep cursor x y => some (.keep ⟨cursor,r x,r y⟩)
  | .escape => some .escape
  | .exhausted reason => some (.exhausted reason)

def State.Covers (s : State Interval) (p : State ℚ) : Prop :=
  s.cursor = p.cursor ∧ PerturbPrecision.Covers s.x p.x ∧ PerturbPrecision.Covers s.y p.y

inductive Event.Covers : Event Interval → Event ℚ → Prop where
  | keep {s p} : State.Covers s p → Event.Covers (.keep s) (.keep p)
  | escape : Event.Covers .escape .escape
  | exhausted (reason : String) : Event.Covers (.exhausted reason) (.exhausted reason)

theorem Program.run_sound (prog : Program) (m : Arithmetic) {r : ℕ → Interval} {p : ℕ → ℚ}
    (hr : ∀ i, Covers (r i) (p i)) :
    Refines Event.Covers (prog.run (boxes m) r) (prog.run (points m) p) := by
  induction prog generalizing r p with
  | write dest e _ ih =>
    apply bind_refines (e.eval_sound m hr)
    intro x y h
    apply ih
    intro i
    by_cases hi : i = dest
    · simpa only [ite_eq_left hi] using h
    · simpa only [ite_eq_right hi] using hr i
  | branch a b yes no iy ino =>
    apply bind_refines (a.eval_sound m hr)
    intro x u hu
    apply bind_refines (b.eval_sound m hr)
    intro y v hv
    dsimp [boxes, points]
    split
    · rename_i h
      have hlt := hu.2.trans_lt (h.trans_le hv.1)
      simpa [hlt, boxes, points] using iy hr
    · split
      · rename_i h
        have hle := hv.2.trans (h.trans hu.1)
        simpa [not_lt.mpr hle, boxes, points] using ino hr
      · simp [Refines]
  | keep cursor x y =>
    exact fun _ h => Option.some.inj h ▸ ⟨_,rfl,.keep ⟨rfl,hr x,hr y⟩⟩
  | escape => exact fun _ h => Option.some.inj h ▸ ⟨_,rfl,.escape⟩
  | exhausted reason => exact fun _ h => Option.some.inj h ▸ ⟨_,rfl,.exhausted reason⟩

def registers {α : Type} (s : State α) (cx cy : α) : ℕ → α
  | 0 => s.x
  | 1 => s.y
  | 2 => cx
  | _ => cy

inductive Observation where
  | count (n : ℕ)
  | stopped (reason : String) (accepted : ℕ)
  deriving Repr, DecidableEq

/-- Fuel is computational work. Only the iteration cap and a witnessed escape
return counts. On escape the attempted update has not been committed. -/
def trace {α : Type} (d : Domain α) (program : ℕ → Program) (cx cy : α) (cap : ℕ) :
    ℕ → ℕ → State α → Observation
  | 0, n, _ => if n = cap then .count n else .stopped "work_limit" n
  | fuel+1, n, s =>
    if n = cap then .count n else
    match (program s.cursor).run d (registers s cx cy) with
    | none => .stopped "arithmetic_or_branch_unresolved" n
    | some (.exhausted why) => .stopped why n
    | some .escape => .count n
    | some (.keep next) => trace d program cx cy cap fuel (n+1) next

theorem trace_sound (m : Arithmetic) (prog : ℕ → Program) {cx cy : Interval} {px py : ℚ}
    (hx : Covers cx px) (hy : Covers cy py) (cap fuel n : ℕ)
    {s : State Interval} {p : State ℚ} (hs : s.Covers p) {count : ℕ}
    (h : trace (boxes m) prog cx cy cap fuel n s = .count count) :
    trace (points m) prog px py cap fuel n p = .count count := by
  induction fuel generalizing n s p with
  | zero => exact h
  | succ fuel ih =>
    simp only [trace] at h ⊢
    split at h
    · rename_i hn
      simpa [hn] using h
    · rename_i hn
      rw [ite_eq_right hn]
      have hr : ∀ i, Covers (registers s cx cy i) (registers p px py i) := by
        intro i
        rcases i with _ | _ | _ | i
        · exact hs.2.1
        · exact hs.2.2
        · exact hx
        · exact hy
      cases he : (prog s.cursor).run (boxes m) (registers s cx cy) with
      | none => simp [he] at h
      | some e =>
        obtain ⟨v,hv,rel⟩ := (prog s.cursor).run_sound m hr e he
        rw [← hs.1, hv]
        cases rel with
        | escape => simpa [he] using h
        | exhausted why => simp [he] at h
        | keep hk => exact ih _ hk (by simpa [he] using h)

/-- Given two resolved rectangle counts, their distance is the count error
of every corresponding point execution in the rectangle. -/
theorem count_error {ma mb : Arithmetic} {pa pb : ℕ → Program}
    {ax ay bx byy : Interval} {x y u v : ℚ} {cap fuel a b : ℕ}
    (hx : Covers ax x) (hy : Covers ay y) (hu : Covers bx u) (hv : Covers byy v)
    (ha : trace (boxes ma) pa ax ay cap fuel 0 ⟨0,.point 0,.point 0⟩ = .count a)
    (hb : trace (boxes mb) pb bx byy cap fuel 0 ⟨0,.point 0,.point 0⟩ = .count b) :
    trace (points ma) pa x y cap fuel 0 ⟨0,0,0⟩ = .count a ∧
    trace (points mb) pb u v cap fuel 0 ⟨0,0,0⟩ = .count b := by
  have zero : (⟨0,.point 0,.point 0⟩ : State Interval).Covers ⟨0,0,0⟩ :=
    ⟨rfl,⟨le_rfl,le_rfl⟩,⟨le_rfl,le_rfl⟩⟩
  exact ⟨trace_sound ma pa hx hy cap fuel 0 zero ha, trace_sound mb pb hu hv cap fuel 0 zero hb⟩

end FractalSharkProofs.PerturbPrecision
