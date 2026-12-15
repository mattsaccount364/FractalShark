module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Independent
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith

/-! Arithmetic and publication contracts of the single GPU refinement path.
The host may shorten the two intermediate upper norms. The grid centers
and terminal residual test stay at the original scale. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Certified
open PrecisionEstimate hiding Box
open FractalSharkProofs.DirectPrecision.ReturnMap Disk

/-- Nonnegative magnitudes in a common integer unit. A gap of h units
is the spacing of the retained digits at the larger exponent. -/
def clip (h x : ℕ) := x / h * h

theorem clipBounds (x h : ℕ) (pos : 0 < h) :
    clip h x ≤ x ∧ x < clip h x + h := by
  have lt := (Nat.div_lt_iff_lt_mul pos).mp (Nat.lt_succ_self (x / h))
  rw [Nat.succ_mul] at lt
  exact ⟨Nat.div_mul_le_self x h, lt⟩

/-- A subtraction of opposite signs adds the magnitudes. Both operands
can lose a low part before the sum. Include the final copy as well.
The bound concerns this operation only, with no assumption about how
the Newton step was computed. -/
theorem guardAddition (x y h k goal : ℕ) (hp : 0 < h) (kp : 0 < k)
    (budget : 2*h + k ≤ goal) :
    let out := clip k (clip h x + clip h y)
    out ≤ x + y ∧ x + y < out + goal := by
  have a := clipBounds x h hp
  have b := clipBounds y h hp
  have c := clipBounds (clip h x + clip h y) k kp
  dsimp only
  omega

theorem lostCarry : clip 4 3 + clip 4 3 + 4 < 3 + 3 ∧ clip 4 (3 + 3) = 4 := by
  decide

def ceilDiv (a h : ℕ) := (a+h-1)/h
def upper (x y : ℕ) := Nat.sqrt (x*x+y*y)+1

theorem ceil_bound (a h : ℕ) (pos : 0 < h) : a ≤ ceilDiv a h * h := by
  by_contra! e
  have := (Nat.div_lt_iff_lt_mul pos).mp (Nat.lt_succ_self ((a+h-1)/h))
  rw [Nat.succ_mul] at this
  unfold ceilDiv at e
  omega

/-- x,y are absolute integer components. Includes zero and an arbitrarily
large shift. Restoring the scale after the square root is conservative. -/
theorem scaled (x y s : ℕ) :
    upper x y ≤ upper (ceilDiv x (2^s)) (ceilDiv y (2^s)) * 2^s := by
  let h := 2^s
  let a := ceilDiv x h
  let b := ceilDiv y h
  have pos : 0 < h := by unfold h; positivity
  have hx : x ≤ a*h := ceil_bound x h pos
  have hy : y ≤ b*h := ceil_bound y h pos
  have e : x*x+y*y ≤ (a*a+b*b)*(h*h) := by
    rw [show (a*a+b*b)*(h*h) = a*h*(a*h)+b*h*(b*h) by ring]
    exact Nat.add_le_add (Nat.mul_le_mul hx hx) (Nat.mul_le_mul hy hy)
  have k : a*a+b*b < upper a b * upper a b := (a*a+b*b).lt_succ_sqrt
  have t := e.trans_lt (Nat.mul_lt_mul_of_pos_right k (Nat.mul_pos pos pos))
  rw [show upper a b * upper a b * (h*h) = upper a b*h*(upper a b*h) by ring] at t
  exact Nat.sqrt_lt.mpr t

theorem numerator (u r s : ℕ) :
    (u*r)*2^s + r*r = (u*2^s+r)*r := by ring

theorem secantNumerator (u v r t s j : ℕ) :
    2*(v*r*2^j+t*r)+u*t*2^s = u*2^s*t+2*r*(v*2^j+t) := by ring

-- A scan only needs a bound at the two quantized centers at each step.
structure Norm (g : Grid) where
  eval : Parameter → ℚ
  dominates : ∀ x, g.normUp x ≤ eval x

def next (g : Grid) (u : Norm g) (c : Parameter) (ρ : ℚ) (b : Box) : Box :=
  { advance g c ρ b with
    e := g.up ((2*u.eval b.z+b.e)*b.e+g.slack)
    r := g.up ((2*u.eval b.z+b.r)*b.r+ρ+g.slack)
    t := g.up (2*u.eval b.z*b.t+2*b.r*(u.eval b.d+b.t)+g.slack) }

def run (g : Grid) (u : Norm g) (c : Parameter) (ρ : ℚ) (p : ℕ) :
    ℕ → ℕ → Box → Option Box
  | 0, _, b => some b
  | n+1, i, b =>
    if b.r > 1 || (i > 0 && p % i == 0 && !separated b) then none
    else run g u c ρ p n (i+1) (next g u c ρ b)

structure Covers (a b : Box) : Prop where
  z : a.z = b.z
  d : a.d = b.d
  e : 0 ≤ a.e ∧ a.e ≤ b.e
  r : 0 ≤ a.r ∧ a.r ≤ b.r
  t : 0 ≤ a.t ∧ a.t ≤ b.t

theorem nonneg (g : Grid) (x : Parameter) : 0 ≤ g.normUp x := by
  exact_mod_cast (norm_nonneg _).trans (g.normUp_bound x)

theorem upMono (g : Grid) {a b : ℚ} (h : a ≤ b) : g.up a ≤ g.up b := by
  unfold Grid.up
  have := g.scale_pos
  gcongr

theorem step {g : Grid} (u : Norm g) (c : Parameter) {ρ : ℚ} (hr : 0 ≤ ρ)
    {a b : Box} (h : Covers a b) : Covers (advance g c ρ a) (next g u c ρ b) := by
  obtain ⟨z,d,⟨e0,e⟩,⟨r0,r⟩,⟨t0,t⟩⟩ := h
  have hz := nonneg g b.z
  have hd := nonneg g b.d
  have hu := u.dominates b.z
  have hv := u.dominates b.d
  have zu := hz.trans hu
  have du := hd.trans hv
  have he := e0.trans e
  have hb := r0.trans r
  have ht := t0.trans t
  have hs := g.slack_pos
  constructor <;> simp only [advance, next, z, d]
  all_goals
    constructor
    · exact le_trans (by positivity) (g.le_up _)
    · apply upMono
      gcongr

/-- A passing enlarged scan implies a passing exact scan on the same disk.
In particular, widening cannot mask an earlier return at a proper divisor. -/
theorem simulation {g : Grid} {u : Norm g} {c : Parameter} {ρ : ℚ} (hr : 0 ≤ ρ)
    {p n i : ℕ} {a b out : Box} (h : Covers a b)
    (good : run g u c ρ p n i b = some out) :
    ∃ small, scan g c ρ p n i a = some small ∧ Covers small out := by
  induction n generalizing i a b with
  | zero =>
    simp only [run, Option.some.injEq] at good
    subst out
    exact ⟨a,rfl,h⟩
  | succ n ih =>
    rw [run] at good
    split at good
    · contradiction
    rename_i hb
    rw [Disk.scan]
    split
    · rename_i bad
      have r := h.r.2
      simp [separated,h.z] at bad hb
      grind
    exact ih (step u c hr h) good

theorem verified {g : Grid} {u : Norm g} {c : Parameter} {ρ ε : ℚ} {p : ℕ} {b : Box}
    (hp : 0 < p) (good : run g u c ρ p p 0 initial = some b)
    (self : selfTest g b ρ = true) (accept : accepts g c b ρ ε c = true)
    (seed : ℂ) (R : ℝ) (inside : dist c.value seed + (ε : ℝ) ≤ R) :
    ∃ root ∈ ball c ρ, Period.LeastPeriod root p ∧ dist root seed ≤ R ∧
      (∀ y ∈ ball c ρ, orbit y p = 0 → y = root) ∧
      ‖b.d.value⁻¹ * orbit c.value p‖ ≤ (ε : ℝ) ∧ dist c.value root ≤ (ε : ℝ) := by
  simp only [selfTest, decide_eq_true_eq] at self
  simp only [accepts, decide_eq_true_eq] at accept
  obtain ⟨hr,hs,hf⟩ := self
  obtain ⟨hx,he,hpnt⟩ := accept
  obtain ⟨a,exactRun,h⟩ := simulation hr (a := initial) (by constructor <;> simp [initial]) good
  have slope := h.t.2.trans_lt hs
  have test : selfTest g a ρ = true := by
    simp only [selfTest,decide_eq_true_eq,h.z,h.d]
    refine ⟨hr,slope,le_trans (add_le_add (le_refl _) h.e.2) (hf.trans ?_)⟩
    exact mul_le_mul_of_nonneg_right (sub_le_sub_left h.t.2 _) hr
  have accepted : accepts g c a ρ ε c = true := by
    simp only [accepts,decide_eq_true_eq,h.z,h.d]
    refine ⟨hx,he,le_trans (add_le_add (add_le_add (le_refl _) h.e.2)
      (mul_le_mul_of_nonneg_left h.t.2 (nonneg _ _))) (hpnt.trans ?_)⟩
    exact mul_le_mul_of_nonneg_right (sub_le_sub_left h.t.2 _) he
  obtain ⟨root,mem,least,uniq,bound⟩ := common_root hp exactRun test
  obtain ⟨_,corr,err⟩ := bound c ε accepted
  rw [h.d] at corr
  refine ⟨root,mem,least,?_,uniq,corr,err⟩
  linarith [dist_triangle root c.value seed, dist_comm root c.value]

/-- Perf-only repetitions are fixed-seed observations, with no host update.
A rejected chunk retains the last published endpoint and cursor together. -/
def repeatPrefix {α : Type} (f : α → α) (seed : α) (n count : ℕ) :=
  (List.range count).map fun _ => f^[n] seed

theorem samePrefix {α : Type} (f : α → α) (seed : α) (n count : ℕ) :
    repeatPrefix f seed n count = List.replicate count (f^[n] seed) := by
  simp [repeatPrefix, List.map_const']

def commit {α : Type} (old : ℕ × α) (requested done : ℕ) (x : α) :=
  if requested = done then (old.1+done,x) else old

theorem reject {α : Type} (old : ℕ × α) {requested done : ℕ}
    (short : done < requested) (x : α) : commit old requested done x = old := by
  simp [commit,short.ne']

theorem resume {α : Type} (f : α → α) (s : α) (n m : ℕ) :
    commit (n, f^[n] s) m m (f^[m] (f^[n] s)) = (n+m, f^[n+m] s) := by
  simp [commit,Independent.resume]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Certified

