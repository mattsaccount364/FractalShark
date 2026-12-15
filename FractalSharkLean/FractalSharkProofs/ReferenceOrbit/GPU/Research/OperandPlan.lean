module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RadixWindow
import Mathlib.Tactic.Ring

/-! The four exponent windows of BuildNewtonIterationPlan. Missing values
denote exact zeros. Exponents denote the least bit of the active window,
after removal of ignored words. The cache is supplied by the caller. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.OperandPlan
open Montgomery (prime)

abbrev Exponent := Option ℤ

def common : Exponent → Exponent → Exponent
  | none, b => b
  | a, none => a
  | some x, some y => some (min x y)

def offset (x base : Exponent) :=
  match x,base with
  | some e,some b => (e-b).toNat
  | _,_ => 0

theorem aligned (x y : ℤ) :
    let b := common (some x) (some y)
    (offset (some x) b : ℤ)+min x y = x ∧ (offset (some y) b : ℤ)+min x y = y ∧
    max (offset (some x) b) (offset (some y) b) = (x-y).natAbs := by
  simp only [common,offset]
  omega

structure Frame where
  storage : ℕ
  limbs : ℕ
  derivative : ℕ
  x : Exponent
  y : Exponent
  dx : Exponent
  dy : Exponent
  cx : Exponent
  cy : Exponent
  one : Exponent
  maxStage : ℕ := 25
  valid : ℕ → Bool := fun _ => true
  threads : ℕ := 256
  deriving Inhabited

-- Both components use the same prepared length in each pair. Distinct
-- derivative lengths below model a prospective width allocation.
def digits (n w : ℕ) (signed : Bool) := Production.span w n 0 + signed.toNat
def extent (n w : ℕ) (signed : Bool) (a b : Exponent) :=
  Production.span w n (offset a (common a b)) + signed.toNat

structure Counts where
  re : ℕ
  im : ℕ
  p1 : ℕ
  p2 : ℕ
  p3 : ℕ
  deriving Repr, BEq, DecidableEq

def Counts.deriv (s : Counts) := max s.p1 (max s.p2 s.p3)
def Counts.need (s : Counts) := max (max s.re s.im) s.deriv

def counts (a : Frame) (w : ℕ) (signed : Bool) : Counts :=
  let x := extent a.limbs w signed a.x a.y
  let y := extent a.limbs w signed a.y a.x
  let u := extent a.derivative w signed a.dx a.dy
  let v := extent a.derivative w signed a.dy a.dx
  let z := a.x.isSome || a.y.isSome
  let d := a.dx.isSome || a.dy.isSome
  ⟨if z then 2*max x y-1 else 0,
    if a.x.isSome && a.y.isSome then x+y-1 else 0,
    if a.x.isSome && a.dx.isSome then x+u-1 else 0,
    if a.y.isSome && a.dy.isSome then y+v-1 else 0,
    if z && d then max x y + max u v - 1 else 0⟩

theorem support (a : Frame) (w : ℕ) (signed : Bool) :
    (counts a w signed).need = max (counts a w signed).re (counts a w signed).p3 := by
  simp only [Counts.need,Counts.deriv,counts]
  cases a.x.isSome <;> cases a.y.isSome <;> cases a.dx.isSome <;>
    cases a.dy.isSome <;> simp <;> omega

-- Gauss's third product can be required even when p1 and p2 are absent.
theorem gauss {R : Type} [CommRing R] (x y u v : R) :
    2*((x+y)*(u+v)-x*u-y*v) = 2*(x*v+y*u) := by ring

theorem crossOnly :
    let a : Frame := ⟨16384,10000,10000,some 0,none,none,some 0,none,none,some 0,
      25,fun _ => true,256⟩
    counts a 16 false = ⟨39999,0,0,0,39999⟩ := by decide +kernel

def output (product linear : Exponent) (bits linearBits : ℕ) :=
  let b := common product linear
  max (offset product b+bits) (if linear.isSome then offset linear b+linearBits else 0)

theorem coverage (e f : ℤ) (product linear : ℕ) :
    let top := (min e f)+(output (some e) (some f) product linear : ℤ)
    e+product ≤ top ∧ f+linear ≤ top := by
  simp [output,offset,common]
  omega

def words (a : Frame) (w : ℕ) (c : Counts) :=
  let z := common a.x a.y
  let d := common a.dx a.dy
  let zz := z.map (2*·)
  let zd := z.bind fun e => d.map (e+·)
  let n := a.limbs*32
  let re := output zz a.cx (c.re*w) n
  let im := output (if c.im = 0 then none else zz) a.cy (c.im*w) n
  let dr := output zd a.one (c.deriv*w) n
  (max (max re im) (max dr (c.deriv*w))+31)/32+2

-- Unshifted occupied digit counts bound the number of simultaneous
-- products on every diagonal. The extra signed terminal is counted
-- conservatively. Apply a centered lift only after the Gauss subtraction.
def envelope (a : Frame) (w : ℕ) (signed : Bool) :=
  let z := max (extent a.limbs w signed a.x a.y) (extent a.limbs w signed a.y a.x)
  let d := max (extent a.derivative w signed a.dx a.dy) (extent a.derivative w signed a.dy a.dx)
  let u := if signed then 2^(w-1) else 2^w-1
  max (2*z) (if a.derivative = 0 then 0 else 4*min z d) * u^2

inductive Outcome where
  | zero | linear (words : ℕ) | range | coefficients | missing | limbs | tokens
  | ok (stage words : ℕ)
  deriving BEq, Repr, Inhabited

def trial (a : Frame) (w : ℕ) (signed : Bool) : Outcome :=
  let c := counts a w signed
  let stage := Plan.stages (2*a.storage).log2 c.need
  let k := words a w c
  if c.need = 0 then
    if a.cx.isSome || a.cy.isSome || a.one.isSome then .linear (a.storage+2) else .zero
  else if w < 2 || w > 31 || envelope a w signed > (prime-1)/2 then .range
  else if stage > a.maxStage then .coefficients
  else if !a.valid stage then .missing
  else if k > 2^a.maxStage/2+4 then .limbs
  else if Production.tokens k a.threads > 2^30 then .tokens
  else .ok stage k

theorem admitted {a : Frame} {w s k : ℕ} {b : Bool} (ok : trial a w b = .ok s k) :
    (counts a w b).need ≤ 2^s ∧ s ≤ a.maxStage ∧ a.valid s ∧
      envelope a w b ≤ (prime-1)/2 ∧ k ≤ 2^a.maxStage/2+4 ∧
      Production.tokens k a.threads ≤ 2^30 := by
  unfold trial at ok
  dsimp only at ok
  split at ok
  · split at ok <;> contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  rename_i _ fit stage cache limbs tokens
  cases ok
  simp only [Bool.or_eq_true,decide_eq_true_eq] at fit
  refine ⟨((Plan.minimal _ _ _).mp le_rfl).2,le_of_not_gt stage,?_,by omega,
    le_of_not_gt limbs,le_of_not_gt tokens⟩
  simpa using cache

-- A real implementation must fall back without mutating the input
-- windows. A tie never pays a recoding charge in this schedule.
def choose (native wide : Outcome) :=
  match native,wide with
  | .ok s _,.ok t _ => if t < s then wide else native
  | _,_ => native

theorem conservative (native wide : Outcome) :
    choose native wide = native ∨
      ∃ s t k j, native = .ok s k ∧ wide = .ok t j ∧ t < s ∧ choose native wide = wide := by
  cases native <;> cases wide <;> simp [choose]
  grind

end FractalSharkProofs.ReferenceOrbit.GPU.Research.OperandPlan
