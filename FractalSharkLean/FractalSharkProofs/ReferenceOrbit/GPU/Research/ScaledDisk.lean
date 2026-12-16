module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.DualRadius
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! One propagated error envelope for two disks. The wide disk uses
C times the propagated radius and slope variation, the narrow disk uses
them directly. Only bounds are shortened, always toward positive infinity.
The signed z and d and the final correction stay on the requested grid. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ScaledDisk
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap
open IntegerScan (G Pair)

-- Keep zero means no further truncation. Otherwise the significand
-- may round up by one bit (a power of two, renormalized losslessly).
def up (keep : ℕ) (x : ℤ) :=
  let k := if keep = 0 then 0 else x.natAbs.log2+1-keep
  (-((-x) >>> k)) * (↑((2:ℕ)^k) : ℤ)

theorem enlarged (keep : ℕ) (x : ℤ) : x ≤ up keep x := by
  unfold up
  dsimp only
  rw [Int.shiftRight_eq_div_pow,neg_mul,← neg_le_neg_iff]
  rw [neg_neg]
  exact Int.ediv_mul_le _ (by positivity)

def ceil (g : G) (n : ℤ) := -((-n) >>> g.fractionBits)

theorem ceil_iff (g : G) (x y : ℤ) : ceil g x ≤ y ↔ x ≤ y*2^g.fractionBits := by
  rw [ceil,Int.shiftRight_eq_div_pow,neg_le,Int.le_ediv_iff_mul_le (by positivity),
    neg_mul,neg_le_neg_iff]
  norm_cast

theorem positive (g : G) {x : ℤ} (h : 0 ≤ x) : 0 ≤ ceil g x := by
  have a := (ceil_iff g x _).mp le_rfl
  by_contra! he
  exact (not_lt_of_ge (h.trans a)) (mul_neg_of_neg_of_pos he (by positivity))

theorem compare (g : G) {x y D : ℤ} (pos : 0 ≤ D) (h : x ≤ D*y) :
    ceil g x ≤ D*ceil g y := by
  rw [ceil_iff,mul_assoc]
  exact h.trans (mul_le_mul_of_nonneg_left ((ceil_iff g y _).mp le_rfl) pos)

def grow (D : ℤ) (s : IntegerScan.State) := {s with r := D*s.r, t := D*s.t}
def dual (C : ℤ) (s : IntegerScan.State) : DualRadius.Joint := ⟨s,C*s.r,C*s.t⟩

structure Encloses (a b : IntegerScan.State) : Prop where
  z : a.z = b.z
  d : a.d = b.d
  e : 0 ≤ a.e ∧ a.e ≤ b.e
  r : 0 ≤ a.r ∧ a.r ≤ b.r
  t : 0 ≤ a.t ∧ a.t ≤ b.t

theorem projection {a b : IntegerScan.State} (g : G) (h : Encloses a b) :
    Certified.Covers (IntegerScan.box g a) (IntegerScan.box g b) := by
  have pos := g.scale_pos
  obtain ⟨z,d,⟨e0,e⟩,⟨r0,r⟩,⟨t0,t⟩⟩ := h
  constructor <;> simp only [IntegerScan.box,IntegerScan.read,z,d]
  all_goals constructor
  all_goals first | positivity | gcongr

def step (g : G) (norm keep : ℕ) (a : Pair) (r C : ℤ) (s : IntegerScan.State) : IntegerScan.State :=
  let x := s.z.x
  let y := s.z.y
  let u := 2*CorrectingScan.upper norm s.z
  let v := CorrectingScan.upper norm s.d
  let cap := up keep
  let lo := fun i j : ℤ => (i >>> g.fractionBits) + j
  ⟨⟨lo (x*x-y*y) a.x,lo (2*x*y) a.y⟩,
   ⟨lo (2*(x*s.d.x-y*s.d.y)) (IntegerScan.unit g),lo (2*(x*s.d.y+y*s.d.x)) 0⟩,
   cap (ceil g (cap (u+s.e)*s.e) + 2),
   cap (ceil g (cap (u+C*s.r)*s.r) + (r+2)),
   cap (ceil g (u*s.t+2*s.r*cap (v+C*s.t)) + 2)⟩

-- D=1 covers the accuracy disk. D=C covers the search disk. Larger
-- inputs can be pessimistic, yet no cancellation in error bounds is used.
theorem next {g : G} {norm keep : ℕ} {a : Pair} {ρ r C D : ℤ}
    (one : 1 ≤ D) (maxD : D ≤ C) (rho : 0 ≤ ρ) (room : ρ ≤ D*r)
    {s b : IntegerScan.State} (nonnegR : 0 ≤ b.r) (nonnegT : 0 ≤ b.t)
    (h : Encloses s (grow D b)) :
    Encloses (CorrectingScan.next g norm a ρ s) (grow D (step g norm keep a r C b)) := by
  obtain ⟨z,d,⟨e0,e⟩,⟨r0,rad⟩,⟨t0,t⟩⟩ := h
  simp only [grow] at z d e rad t
  let u := 2*CorrectingScan.upper norm b.z
  let v := CorrectingScan.upper norm b.d
  have hu : 0 ≤ u := by exact mul_nonneg (by decide) (Int.natCast_nonneg _)
  have hv : 0 ≤ v := by exact Int.natCast_nonneg _
  have hd : 0 ≤ D := by omega
  have ec : u+s.e ≤ up keep (u+b.e) := (add_le_add (le_refl _) e).trans (enlarged ..)
  have rc : u+s.r ≤ up keep (u+C*b.r) :=
    (add_le_add (le_refl _) (rad.trans (mul_le_mul_of_nonneg_right maxD nonnegR))).trans (enlarged ..)
  have tc : v+s.t ≤ up keep (v+C*b.t) :=
    (add_le_add (le_refl _) (t.trans (mul_le_mul_of_nonneg_right maxD nonnegT))).trans (enlarged ..)
  have eh := compare g (D := 1) (x := (u+s.e)*s.e) (y := up keep (u+b.e)*b.e)
    (by decide) (by rw [one_mul]; exact mul_le_mul ec e e0 ((by positivity : 0 ≤ u+s.e).trans ec))
  rw [one_mul] at eh
  have rh := compare g (x := (u+s.r)*s.r) (y := up keep (u+C*b.r)*b.r) hd
    (by rw [mul_left_comm]; exact mul_le_mul rc rad r0 ((by positivity : 0 ≤ u+s.r).trans rc))
  have th := compare g (x := u*s.t+2*s.r*(v+s.t))
      (y := u*b.t+2*b.r*up keep (v+C*b.t)) hd (by
    rw [mul_add D,mul_left_comm D u,← mul_assoc D (2*b.r),mul_left_comm D 2]
    exact add_le_add (mul_le_mul_of_nonneg_left t hu)
      (mul_le_mul (mul_le_mul_of_nonneg_left rad (by decide)) tc (by positivity) (by positivity)))
  constructor
  · simp [CorrectingScan.next,CorrectingScan.advance,grow,step,z]
  · simp [CorrectingScan.next,CorrectingScan.advance,grow,step,z,d]
  · change 0 ≤ ceil g ((2*CorrectingScan.upper norm s.z+s.e)*s.e)+2 ∧
      ceil g ((2*CorrectingScan.upper norm s.z+s.e)*s.e)+2 ≤ up keep (ceil g (up keep (u+b.e)*b.e)+2)
    rw [z]
    exact ⟨add_nonneg (positive _ (by change 0 ≤ (u+s.e)*s.e; positivity)) (by decide),
      (add_le_add eh (le_refl _)).trans (enlarged ..)⟩
  · rw [show (CorrectingScan.next g norm a ρ s).r =
        ceil g ((u+s.r)*s.r)+(ρ+2) by simp [CorrectingScan.next,CorrectingScan.advance,ceil,z,u]]
    refine ⟨add_nonneg (positive _ (by positivity)) (by omega),?_⟩
    refine le_trans ?_ (mul_le_mul_of_nonneg_left (enlarged keep
      (ceil g (up keep (u+C*b.r)*b.r)+(r+2))) hd)
    rw [mul_add,mul_add D r]
    exact add_le_add rh (by omega)
  · rw [show (CorrectingScan.next g norm a ρ s).t = ceil g (u*s.t+2*s.r*(v+s.t))+2 by
        simp [CorrectingScan.next,CorrectingScan.advance,ceil,z,d,u,v]]
    refine ⟨add_nonneg (positive _ (by positivity)) (by decide),?_⟩
    refine le_trans ?_ (mul_le_mul_of_nonneg_left (enlarged keep
      (ceil g (u*b.t+2*b.r*up keep (v+C*b.t))+2)) hd)
    rw [mul_add D]
    exact add_le_add th (by omega)

theorem small_grow (s : IntegerScan.State) : grow 1 s = s := by simp [grow]

theorem guard {s b : IntegerScan.State} (g : G) (p i : ℕ) (h : Encloses s b)
    (good : ¬ DualRadius.reject g p i b = true) : ¬ DualRadius.reject g p i s = true := by
  have hr := h.r.2
  have u := (projection g h).r.2
  have z := (projection g h).z
  simp only [DualRadius.reject, Bool.or_eq_true, Bool.and_eq_true,
    decide_eq_true_eq,Disk.separated,z] at good ⊢
  grind

-- Compare against both real integer trajectories. An early rejection
-- may cost a retry. An early success may never omit a divisor or poll.
def scan (g : G) (norm keep : ℕ) (a : Pair) (r C : ℤ) (p : ℕ) (stop : ℕ → Bool) :
    ℕ → ℕ → IntegerScan.State → Option IntegerScan.State
  | 0, _, s => some s
  | n+1, i, s =>
    if i%64 = 0 ∧ stop i then none
    else if DualRadius.reject g p i (grow C s) then none
    else scan g norm keep a r C p stop n (i+1) (step g norm keep a r C s)

theorem inside {C : ℤ} (one : 1 ≤ C) {s : IntegerScan.State}
    (r : 0 ≤ s.r) (t : 0 ≤ s.t) (e : 0 ≤ s.e) : Encloses s (grow C s) := by
  refine ⟨rfl,rfl,⟨e,le_refl _⟩,⟨r,?_⟩,⟨t,?_⟩⟩
  · exact le_mul_of_one_le_left r one
  · exact le_mul_of_one_le_left t one

theorem refine_scan {g : G} {norm keep : ℕ} {a : Pair} {r R C : ℤ} {p n i : ℕ}
    {stop : ℕ → Bool} {s out : IntegerScan.State} {b : DualRadius.Joint}
    (one : 1 ≤ C) (lo : 0 ≤ r) (wide : r ≤ R) (cover : R ≤ C*r)
    (l : Encloses b.small s) (h : Encloses b.large (grow C s))
    (ok : scan g norm keep a r C p stop n i s = some out) :
    ∃ result, DualRadius.scan g norm a r R p stop n i b = some result ∧
      Encloses result.small out ∧ Encloses result.large (grow C out) := by
  induction n generalizing i s b with
  | zero =>
    simp only [scan,Option.some.injEq] at ok
    subst out
    exact ⟨b,rfl,l,h⟩
  | succ n ih =>
    rw [scan] at ok
    split at ok
    · contradiction
    next live =>
      split at ok
      · contradiction
      next good =>
        have rad := l.r.1.trans l.r.2
        have slope := l.t.1.trans l.t.2
        have err := l.e.1.trans l.e.2
        have test := guard g p i (inside one rad slope err) good
        have small := next (g := g) (norm := norm) (keep := keep) (a := a)
          (r := r) (D := 1) le_rfl one lo (by simp) rad slope
          (show Encloses b.small (grow 1 s) by rwa [small_grow])
        rw [small_grow] at small
        have large := next (g := g) (norm := norm) (keep := keep) (a := a)
          one le_rfl (lo.trans wide) cover rad slope h
        have guards : ¬ (DualRadius.reject g p i b.small ||
            DualRadius.reject g p i b.large) = true := by
          rw [Bool.or_eq_true,not_or]
          exact ⟨guard g p i l test,guard g p i h good⟩
        rw [DualRadius.scan,ite_eq_right live,ite_eq_right guards]
        exact ih (b := DualRadius.step g norm a r R b) small large ok

def multiplier (r R : ℤ) : ℤ :=
  if R ≤ r then 1 else 2^((R-1).natAbs.log2+1-r.natAbs.log2)

def calculate (q : FinalAcceptance.Request) (g : G) (norm keep : ℕ) (a : Pair)
    (r : ℤ) (stop : ℕ → Bool) : Option DualRadius.Joint := do
  let R := DualRadius.wide q g r
  let C := multiplier r R
  if 0 < r && 1 ≤ C && R ≤ C*r then
    let s ← scan g norm keep a r C q.period stop q.period 0 default
    return dual C s
  else none

def run (q : FinalAcceptance.Request) (g : G) (norm keep : ℕ) (a : Pair)
    (r : ℤ) (stop : ℕ → Bool) : Option Parameter := do
  let s ← calculate q g norm keep a r stop
  DualRadius.gate q g a r s

theorem self {g : G} {x y : Disk.Box} {r : ℚ} (h : Certified.Covers x y)
    (ok : Disk.selfTest g y r = true) : Disk.selfTest g x r = true := by
  simp only [Disk.selfTest,decide_eq_true_eq] at ok ⊢
  obtain ⟨hr,ht,hz⟩ := ok
  rw [h.z,h.d]
  exact ⟨hr,h.t.2.trans_lt ht,
    (add_le_add (le_refl _) h.e.2).trans (hz.trans
      (mul_le_mul_of_nonneg_right (sub_le_sub_left h.t.2 _) hr))⟩

theorem finish {q : FinalAcceptance.Request} {g : G} {a : Pair} {r : ℤ} {x : Parameter}
    {b w : Disk.Box} (h : Certified.Covers b w)
    (ok : CorrectingScan.finish q g a r w = some x) :
    CorrectingScan.finish q g a r b = some x := by
  simp only [CorrectingScan.finish,h.z,h.d] at ok ⊢
  cases p : CorrectingScan.proposal g (IntegerScan.pair g a) w.z w.d with
  | none => simp [p] at ok
  | some y =>
    simp only [p,Option.bind_eq_bind,Option.bind_some] at ok ⊢
    split at ok
    · rename_i guard
      rw [ite_eq_left _]
      · exact ok
      · simp only [Disk.acceptPair,Bool.and_eq_true] at guard ⊢
        exact ⟨guard.1,⟨⟨self h guard.2.1.1,FinalAcceptance.shrink h guard.2.1.2⟩,
          FinalAcceptance.shrink h guard.2.2⟩⟩
    · contradiction

theorem gate {q : FinalAcceptance.Request} {g : G} {a : Pair} {r : ℤ} {x : Parameter}
    {b w : DualRadius.Joint}
    (left : Encloses b.small w.small) (right : Encloses b.large w.large)
    (ok : DualRadius.gate q g a r w = some x) :
    DualRadius.gate q g a r b = some x := by
  have l := projection g left
  have h := projection g right
  simp only [DualRadius.gate,l.z,l.d] at ok ⊢
  split at ok
  · rename_i test
    rw [ite_eq_left _]
    · cases p : CorrectingScan.proposal g (IntegerScan.pair g a) (IntegerScan.box g w.small).z
          (IntegerScan.box g w.small).d with
      | none => simp [p] at ok
      | some y =>
        simp only [p,Option.bind_eq_bind,Option.bind_some] at ok ⊢
        exact finish l ok
    · rw [Bool.and_eq_true] at test ⊢
      exact ⟨test.1,self h test.2⟩
  · contradiction

-- Recover both enclosures before deciding which points to check. The
-- off-center publication test also needs the small enclosure.
theorem witness {q : FinalAcceptance.Request} {g : G} {norm keep : ℕ} {a : Pair}
    {r : ℤ} {stop : ℕ → Bool} {w : DualRadius.Joint}
    (ok : calculate q g norm keep a r stop = some w) :
    ∃ b, DualRadius.scan g norm a r (DualRadius.wide q g r) q.period stop q.period 0
      default = some b ∧ Encloses b.small w.small ∧ Encloses b.large w.large := by
  simp only [calculate,Option.bind_eq_bind,Option.pure_def] at ok
  split at ok
  · rename_i tests
    simp only [Bool.and_eq_true,decide_eq_true_eq] at tests
    let R := DualRadius.wide q g r
    let C := multiplier r R
    cases e : scan g norm keep a r C q.period stop q.period 0 default with
    | none => simp [R,C] at e; simp [e] at ok
    | some s =>
      have accepted : dual C s = w := by
        simp only [C,R] at e ⊢
        simpa only [e,Option.bind_some,Option.some.injEq] using ok
      subst w
      have L : Encloses (default : DualRadius.Joint).small default := by
        constructor <;> first | rfl | exact ⟨le_rfl,le_rfl⟩
      have H : Encloses (default : DualRadius.Joint).large (grow C default) := by
        constructor <;> simp [DualRadius.Joint.large,grow,show (default : IntegerScan.State) =
          ⟨⟨0,0⟩,⟨0,0⟩,0,0,0⟩ by rfl,show (default : DualRadius.Joint) = ⟨default,0,0⟩ by rfl]
      have wide : r ≤ R := le_max_left _ _
      obtain ⟨result,proof,big,small⟩ := refine_scan tests.1.2 tests.1.1.le wide tests.2 L H e
      exact ⟨result,proof,big,small⟩
  · simp at ok

-- A successful compressed calculation implies success of the full
-- dual scan, with exactly the same proposed and checked correction.
theorem refine_run {q : FinalAcceptance.Request} {g : G} {norm keep : ℕ} {a : Pair}
    {r : ℤ} {stop : ℕ → Bool} {x : Parameter} (ok : run q g norm keep a r stop = some x) :
    DualRadius.run q g norm a r stop = some x := by
  simp only [run,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
  obtain ⟨w,h,checked⟩ := ok
  obtain ⟨b,proof,l,u⟩ := witness h
  simp only [DualRadius.run,proof,Option.bind_eq_bind,Option.bind_some]
  exact gate l u checked

theorem sound {q : FinalAcceptance.Request} {g : G} {norm keep : ℕ} {a : Pair}
    {r : ℤ} {stop : ℕ → Bool} {x : Parameter} (ok : run q g norm keep a r stop = some x) :
    ∃ (b : Disk.Box) (root : ℂ),
      CorrectingScan.proposal g (IntegerScan.pair g a) b.z b.d = some x ∧
      Period.LeastPeriod root q.period ∧ dist root q.seed.value ≤ q.radius ∧
      (∀ z, dist z q.seed.value ≤ q.radius → orbit z q.period = 0 → z = root) ∧
      ‖b.d.value⁻¹ * orbit x.value q.period‖ ≤ (q.ε : ℝ) ∧ dist x.value root ≤ (q.ε : ℝ) :=
  DualRadius.sound (refine_run ok)

-- An upward-rounded nonnegative quantity can be represented by a
-- significand of at most keep+1 bits and a nonnegative binary exponent.
-- Shift factors combine outside every product without an early rounding.
theorem width {x : ℤ} {keep : ℕ} (hx : 0 ≤ x) (hk : 0 < keep) :
    ∃ (m : ℤ) (k : ℕ), 0 ≤ m ∧ m ≤ 2^keep ∧ up keep x = m*2^k := by
  let k := x.natAbs.log2+1-keep
  let m := -((-x) >>> k)
  have bound : x.natAbs < 2^(x.natAbs.log2+1) := by
    by_cases hz : x.natAbs = 0
    · simp [hz]
    · exact ((Nat.log2_eq_iff hz).mp rfl).2
  have bound' : x ≤ (2:ℤ)^keep*2^k := by
    have n : x.natAbs ≤ 2^(keep+k) := bound.le.trans
      (Nat.pow_le_pow_right (by decide) (by unfold k; omega))
    rw [← pow_add,← abs_of_nonneg hx,← Int.natCast_natAbs]
    exact_mod_cast n
  refine ⟨m,k,?_,?_,?_⟩
  · exact positive (⟨k⟩ : G) hx
  · exact (ceil_iff (⟨k⟩ : G) _ _).mpr bound'
  · simp [up,hk.ne',m,k]

theorem shifted_product (x y : ℤ) (a b : ℕ) :
    (x*2^a)*(y*2^b) = x*y*2^(a+b) := by rw [pow_add]; ring

-- Price only the propagated radii in this comparison. The center,
-- derivative, two upper norms, final tests and unchanged work cancel.
-- One center error, two radii and two slope bounds use seven products.
-- A single scaled radius and slope with the center error use four.
theorem savings (common steps full short extra : ℕ) :
    common+steps*(4*short+extra) < common+steps*(7*full) ↔
    0 < steps ∧ 4*short+extra < 7*full := by
  rw [add_lt_add_iff_left]
  by_cases h : 0 < steps
  · rw [Nat.mul_lt_mul_left h,and_iff_right h]
  · have : steps = 0 := by omega
    simp [this]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ScaledDisk
