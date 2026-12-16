module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.CorrectingScan
import Mathlib.Tactic.Linarith

/-! A search-safe early finish. One narrow disk bounds the off-center
correction. A second disk must cover the entire original search region.
The two scans share the center, derivative, center error, and both norms,
including their rounding. No CPU solution is supplied to the decision. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.DualRadius
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap
open IntegerScan (G Pair)

structure Joint where
  small : IntegerScan.State
  radius : ℤ
  slope : ℤ
  deriving Inhabited

def Joint.large (s : Joint) : IntegerScan.State := {s.small with r := s.radius, t := s.slope}

def step (g : G) (keep : ℕ) (a : Pair) (r R : ℤ) (s : Joint) : Joint :=
  let u := 2 * CorrectingScan.upper keep s.small.z
  let v := CorrectingScan.upper keep s.small.d
  let hi := fun x y : ℤ => -((-x) >>> g.fractionBits) + y
  ⟨CorrectingScan.advance g a r s.small u v,
    hi ((u+s.radius)*s.radius) (R+2), hi (u*s.slope+2*s.radius*(v+s.slope)) 2⟩

theorem small_step (g : G) (k : ℕ) (a : Pair) (r R : ℤ) (s : Joint) :
    (step g k a r R s).small = CorrectingScan.next g k a r s.small := rfl

theorem large_step (g : G) (k : ℕ) (a : Pair) (r R : ℤ) (s : Joint) :
    (step g k a r R s).large = CorrectingScan.next g k a R s.large := rfl

def reject (g : G) (p i : ℕ) (s : IntegerScan.State) : Bool :=
  s.r > IntegerScan.unit g ||
    (i > 0 && p%i == 0 && !Disk.separated (IntegerScan.box g s))

-- The single cancellation poll is shared. The wide radius may reject a
-- proper divisor that the narrow radius excludes, so check both.
def scan (g : G) (k : ℕ) (a : Pair) (r R : ℤ) (p : ℕ) (stop : ℕ → Bool) :
    ℕ → ℕ → Joint → Option Joint
  | 0, _, s => some s
  | n+1, i, s =>
    if i%64 = 0 ∧ stop i then none
    else if reject g p i s.small || reject g p i s.large then none
    else scan g k a r R p stop n (i+1) (step g k a r R s)

theorem projections {g : G} {k : ℕ} {a : Pair} {r R : ℤ} {p : ℕ} {stop : ℕ → Bool}
    {n i : ℕ} {s t : Joint} (ok : scan g k a r R p stop n i s = some t) :
    CorrectingScan.scan g k a r p stop n i s.small = some t.small ∧
    CorrectingScan.scan g k a R p stop n i s.large = some t.large := by
  induction n generalizing s i with
  | zero =>
    simp only [scan,Option.some.injEq] at ok
    subst t
    exact ⟨rfl,rfl⟩
  | succ n ih =>
    rw [scan] at ok
    split at ok
    · contradiction
    next live =>
      split at ok
      · contradiction
      next good =>
        rw [Bool.or_eq_true,not_or] at good
        unfold reject at good
        obtain ⟨small,large⟩ := ih ok
        rw [small_step] at small
        rw [large_step] at large
        constructor
        · rw [CorrectingScan.scan,ite_eq_right live,ite_eq_right good.1,small]
        · rw [CorrectingScan.scan,ite_eq_right live,ite_eq_right good.2,large]

-- At least twice the search radius, rounded out. The additional grid
-- unit also covers the strict upper square-root rounding in the search.
def wide (q : FinalAcceptance.Request) (g : G) (r : ℤ) : ℤ :=
  max r (2 * (⌊q.radius*g.scale⌋ + 1))

theorem covers (q : FinalAcceptance.Request) (g : G) (r : ℤ) :
    2*q.radius ≤ IntegerScan.read g (wide q g r) := by
  rw [IntegerScan.read, le_div_iff₀ g.scale_pos, mul_assoc]
  apply le_trans (b := (↑(2 * (⌊q.radius*g.scale⌋ + 1) : ℤ) : ℚ))
  · push_cast
    exact mul_le_mul_of_nonneg_left (Int.lt_floor_add_one _).le (by decide)
  · exact_mod_cast le_max_right r (2 * (⌊q.radius*g.scale⌋ + 1))

def gate (q : FinalAcceptance.Request) (g : G) (a : Pair) (r : ℤ)
    (s : Joint) : Option Parameter := do
  let c := IntegerScan.pair g a
  let b := IntegerScan.box g s.small
  if g.normUp (sub c q.seed) ≤ q.radius &&
      Disk.selfTest g (IntegerScan.box g s.large) (IntegerScan.read g (wide q g r)) then
    let x ← CorrectingScan.proposal g c b.z b.d
    -- The small test checks x itself. Identification with *any* solution
    -- inside the requested region is established by the wide test.
    CorrectingScan.finish {q with incumbent := x} g a r b
  else none

def run (q : FinalAcceptance.Request) (g : G) (k : ℕ) (a : Pair)
    (r : ℤ) (stop : ℕ → Bool) : Option Parameter := do
  let s ← scan g k a r (wide q g r) q.period stop q.period 0 default
  gate q g a r s

theorem independent (q : FinalAcceptance.Request) (g : G) (k : ℕ) (a : Pair)
    (r : ℤ) (stop : ℕ → Bool) (y : Parameter) :
    run {q with incumbent := y} g k a r stop = run q g k a r stop := rfl

theorem wide_unique {g : G} {k : ℕ} {a : Pair} {R : ℤ} {p : ℕ} {stop : ℕ → Bool}
    {s : IntegerScan.State} (hp : 0 < p)
    (ok : CorrectingScan.scan g k a R p stop p 0 default = some s)
    (self : Disk.selfTest g (IntegerScan.box g s) (IntegerScan.read g R) = true) :
    ∃ z, ∀ w ∈ Disk.ball (IntegerScan.pair g a) (IntegerScan.read g R), orbit w p = 0 → w = z := by
  rw [CorrectingScan.scan_eq] at ok
  have cert := IntegerScan.refinement g k a R p stop p 0 default s ok
  have init : IntegerScan.box g default = Disk.initial := by
    change IntegerScan.box g ⟨⟨0,0⟩,⟨0,0⟩,0,0,0⟩ = Disk.initial
    simp [IntegerScan.box,IntegerScan.pair,IntegerScan.read,Disk.initial]
  rw [init] at cert
  simp only [Disk.selfTest,decide_eq_true_eq] at self
  obtain ⟨hr,hs,hf⟩ := self
  obtain ⟨b,exactRun,h⟩ := Certified.simulation hr (a := Disk.initial)
    (by constructor <;> simp [Disk.initial]) cert
  have test : Disk.selfTest g b (IntegerScan.read g R) = true := by
    simp only [Disk.selfTest,decide_eq_true_eq,h.z,h.d]
    refine ⟨hr,h.t.2.trans_lt hs,le_trans (add_le_add (le_refl _) h.e.2) (hf.trans ?_)⟩
    exact mul_le_mul_of_nonneg_right (sub_le_sub_left h.t.2 _) hr
  obtain ⟨root,_,_,unique,_⟩ := Disk.common_root hp exactRun test
  exact ⟨root,unique⟩

-- Existence and uniqueness throughout the *requested* search region, not
-- merely a small disk around an otherwise unidentified solution.
theorem sound {q : FinalAcceptance.Request} {g : G} {k : ℕ} {a : Pair}
    {r : ℤ} {stop : ℕ → Bool} {x : Parameter} (ok : run q g k a r stop = some x) :
    ∃ (b : Disk.Box) (root : ℂ),
      CorrectingScan.proposal g (IntegerScan.pair g a) b.z b.d = some x ∧
      Period.LeastPeriod root q.period ∧ dist root q.seed.value ≤ q.radius ∧
      (∀ z, dist z q.seed.value ≤ q.radius → orbit z q.period = 0 → z = root) ∧
      ‖b.d.value⁻¹ * orbit x.value q.period‖ ≤ (q.ε : ℝ) ∧ dist x.value root ≤ (q.ε : ℝ) := by
  unfold run at ok
  cases e : scan g k a r (wide q g r) q.period stop q.period 0 default with
  | none => simp [e] at ok
  | some s =>
    have checked : gate q g a r s = some x := by simpa [e] using ok
    simp only [gate] at checked
    split at checked
    · rename_i guard
      simp only [Bool.and_eq_true,decide_eq_true_eq] at guard
      obtain ⟨small,large⟩ := projections e
      change CorrectingScan.scan g k a r q.period stop q.period 0 default = some s.small at small
      let c := IntegerScan.pair g a
      let b := IntegerScan.box g s.small
      cases h : CorrectingScan.proposal g c b.z b.d with
      | none => simp [c,b] at h; simp [h] at checked
      | some y =>
        change CorrectingScan.proposal g (IntegerScan.pair g a)
          (IntegerScan.box g s.small).z (IntegerScan.box g s.small).d = some y at h
        simp only [h,Option.bind_eq_bind,Option.bind_some] at checked
        have good : CorrectingScan.run {q with incumbent := y} g k a r stop = some x := by
          simpa only [CorrectingScan.run,small,Option.bind_eq_bind,Option.bind_some] using checked
        obtain ⟨box,prop,root,_,least,near,_,both,_⟩ := CorrectingScan.sound good
        obtain ⟨z,unique⟩ := wide_unique least.1 large guard.2
        have seed := g.normUp_bound (sub c q.seed)
        rw [value_sub,← dist_eq_norm] at seed
        have base : dist c.value q.seed.value ≤ q.radius :=
          seed.trans (by exact_mod_cast guard.1)
        have twice : (2:ℝ)*q.radius ≤ IntegerScan.read g (wide q g r) := by
          exact_mod_cast covers q g r
        have inside (v : ℂ) (mem : dist v q.seed.value ≤ q.radius) :
            v ∈ Disk.ball c (IntegerScan.read g (wide q g r)) := by
          apply Metric.mem_closedBall.mpr
          refine (dist_triangle v q.seed.value c.value).trans ?_
          rw [dist_comm q.seed.value]
          linarith only [base,twice,mem]
        refine ⟨box,root,prop,least,near,?_,(both x (by simp)).2⟩
        intro w mem hz
        exact (unique w (inside w mem) hz).trans (unique root (inside root near) least.2.1).symm
    · contradiction

-- Grid, guard bits, search path, proposed center and even requested
-- accuracy may differ. Equal radii and seeds identify the same search
-- region. Bitwise agreement of the returned coordinates is unnecessary.
theorem agreement {q q' : FinalAcceptance.Request} {g g' : G} {k k' : ℕ}
    {a a' : Pair} {r r' : ℤ} {stop stop' : ℕ → Bool} {x y : Parameter}
    (period : q.period = q'.period) (seed : q.seed = q'.seed) (radius : q.radius = q'.radius)
    (left : run q g k a r stop = some x) (right : run q' g' k' a' r' stop' = some y) :
    ∃ root : ℂ, Period.LeastPeriod root q.period ∧ dist root q.seed.value ≤ q.radius ∧
      dist x.value root ≤ (q.ε : ℝ) ∧ dist y.value root ≤ (q'.ε : ℝ) ∧
      dist x.value y.value ≤ (q.ε : ℝ) + q'.ε := by
  obtain ⟨_,z,_,least,near,unique,_,dx⟩ := sound left
  obtain ⟨_,w,_,least',near',_,_,dy⟩ := sound right
  have eq : w = z := unique w (by rw [seed,radius]; exact near')
    (by rw [period]; exact least'.2.1)
  subst w
  refine ⟨z,least,near,dx,dy,?_⟩
  exact (dist_triangle x.value z y.value).trans (add_le_add dx (by rwa [dist_comm]))

end FractalSharkProofs.ReferenceOrbit.GPU.Research.DualRadius
