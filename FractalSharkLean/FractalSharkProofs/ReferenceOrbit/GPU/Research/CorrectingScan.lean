module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.IntegerScan
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! A final Newton correction *inside* the independent disk scan. The scan
starts at an untrusted intermediate center. Its (z,d) already suffice for
an off-center proposal. The point before this step need not pass the final
accuracy test. The proposed and incumbent points must both pass it.
The integer loop uses the same upward norm and proper-divisor exclusions
as the existing certificate, without constructing rationals in the hot path. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.CorrectingScan
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap
open IntegerScan (G Pair)

-- Exact complex division of the recorded value by its derivative. This
-- is also the offline Newton predictor for a recorded intermediate pass.
def ratio (z d : Parameter) : Parameter :=
  ⟨(z.x*d.x + z.y*d.y) / normSq d, (z.y*d.x - z.x*d.y) / normSq d⟩

theorem cancel (z d : Parameter) (h : normSq d ≠ 0) : mul (ratio z d) d = z := by
  unfold normSq at h
  cases z
  simp only [ratio,mul,normSq]
  congr 1 <;> field_simp <;> ring

def proposal (g : G) (c z d : Parameter) : Option Parameter :=
  if normSq d = 0 then none else some (g.quantize (sub c (ratio z d)))

theorem proposed {g : G} {c z d x : Parameter} (h : proposal g c z d = some x) :
    normSq d ≠ 0 ∧ mul (ratio z d) d = z ∧ x = g.quantize (sub c (ratio z d)) := by
  unfold proposal at h
  split at h
  · contradiction
  next hd => exact ⟨hd, cancel z d hd, (Option.some.inj h).symm⟩

-- All arithmetic up to the division by the grid scale is signed integer.
-- The optional norm truncation always rounds away from zero.
def upper (keep : ℕ) (a : Pair) : ℤ :=
  let x := a.x.natAbs
  let y := a.y.natAbs
  let j := if keep = 0 then 0 else max x.log2 y.log2 + 1 - keep
  Int.ofNat (Certified.upper (Certified.ceilDiv x (2^j)) (Certified.ceilDiv y (2^j)) * 2^j)

theorem upper_eq (g : G) (keep : ℕ) (a : Pair) : upper keep a = IntegerScan.upper g keep a := by
  simp [upper, IntegerScan.upper, IntegerScan.pair, IntegerScan.magnitude]

def advance (g : G) (c : Pair) (radius : ℤ) (s : IntegerScan.State)
    (u v : ℤ) : IntegerScan.State :=
  let x := s.z.x
  let y := s.z.y
  let lo := fun a b : ℤ => (a >>> g.fractionBits) + b
  let hi := fun a b : ℤ => -((-a) >>> g.fractionBits) + b
  ⟨⟨lo (x*x-y*y) c.x,lo (2*x*y) c.y⟩,
   ⟨lo (2*(x*s.d.x-y*s.d.y)) (IntegerScan.unit g),lo (2*(x*s.d.y+y*s.d.x)) 0⟩,
   hi ((u+s.e)*s.e) 2,hi ((u+s.r)*s.r) (radius+2),hi (u*s.t+2*s.r*(v+s.t)) 2⟩

def next (g : G) (keep : ℕ) (c : Pair) (radius : ℤ) (s : IntegerScan.State) : IntegerScan.State :=
  advance g c radius s (2 * upper keep s.z) (upper keep s.d)

theorem next_eq (g : G) (keep : ℕ) (c : Pair) (r : ℤ) (s : IntegerScan.State) :
    next g keep c r s = IntegerScan.step g keep c r s := by
  simp [next, advance, IntegerScan.step, upper_eq g, IntegerScan.down, IntegerScan.up, IntegerScan.unit,
    Int.shiftRight_eq_div_pow]

-- Only check a proper divisor at a positive index. A failed radius bound
-- or a cancellation never yields a certifiable partial state.
def scan (g : G) (keep : ℕ) (c : Pair) (radius : ℤ) (p : ℕ) (stop : ℕ → Bool) :
    ℕ → ℕ → IntegerScan.State → Option IntegerScan.State
  | 0, _, s => some s
  | n+1, i, s =>
    if i%64 = 0 ∧ stop i then none
    else if s.r > IntegerScan.unit g ||
        (i > 0 && p%i == 0 && !Disk.separated (IntegerScan.box g s)) then none
    else scan g keep c radius p stop n (i+1) (next g keep c radius s)

theorem scan_eq (g : G) (keep : ℕ) (c : Pair) (r : ℤ) (p : ℕ) (stop : ℕ → Bool)
    (n i : ℕ) (s : IntegerScan.State) :
    scan g keep c r p stop n i s = IntegerScan.scan g keep c r p stop n i s := by
  induction n generalizing s i with
  | zero => rfl
  | succ n ih =>
    have rad : (IntegerScan.box g s).r > 1 ↔ s.r > IntegerScan.unit g := by
      change 1 < (s.r : ℚ)/g.scale ↔ _
      rw [lt_div_iff₀ g.scale_pos,one_mul,← IntegerScan.scale]
      exact_mod_cast Iff.rfl
    rw [scan,IntegerScan.scan,next_eq,ih]
    simp only [rad]

def center (g : G) (x : Parameter) : Pair := ⟨⌊x.x*g.scale⌋,⌊x.y*g.scale⌋⟩

-- Use a positive, explicitly chosen disk radius in grid units. The caller
-- cannot change the requested accuracy, period or comparator on a retry.
def finish (q : FinalAcceptance.Request) (g : G) (a : Pair) (r : ℤ)
    (b : Disk.Box) : Option Parameter := do
  let c := IntegerScan.pair g a
  let x ← proposal g c b.z b.d
  if 0 < q.period && 0 < q.bits &&
      g.normUp (sub x q.seed) + q.ε ≤ q.radius &&
      Disk.acceptPair g c b (IntegerScan.read g r) q.ε x q.incumbent then
    some x
  else none

def run (q : FinalAcceptance.Request) (g : G) (keep : ℕ) (a : Pair)
    (r : ℤ) (stop : ℕ → Bool) : Option Parameter := do
  let s ← scan g keep a r q.period stop q.period 0 default
  finish q g a r (IntegerScan.box g s)

-- Uniqueness is on a common isolating disk, distinct from the seed's
-- search region. A small displacement from the seed alone is insufficient.
def CertifiedPair (q : FinalAcceptance.Request) (c x : Parameter) (ρ : ℚ) (b : Disk.Box) : Prop :=
  ∃ root ∈ Disk.ball c ρ, Period.LeastPeriod root q.period ∧ dist root q.seed.value ≤ q.radius ∧
    (∀ z ∈ Disk.ball c ρ, orbit z q.period = 0 → z = root) ∧
    (∀ z ∈ [x,q.incumbent], z.value ∈ Disk.ball c ρ ∧
      ‖b.d.value⁻¹ * orbit z.value q.period‖ ≤ (q.ε : ℝ) ∧ dist z.value root ≤ (q.ε : ℝ)) ∧
    dist x.value q.incumbent.value ≤ 2*(q.ε : ℝ)

theorem sound {q : FinalAcceptance.Request} {g : G} {keep : ℕ} {a : Pair}
    {r : ℤ} {stop : ℕ → Bool} {x : Parameter} (ok : run q g keep a r stop = some x) :
    ∃ b : Disk.Box, proposal g (IntegerScan.pair g a) b.z b.d = some x ∧
      CertifiedPair q (IntegerScan.pair g a) x (IntegerScan.read g r) b := by
  unfold run at ok
  cases e : scan g keep a r q.period stop q.period 0 default with
  | none => simp [e] at ok
  | some s =>
    let b := IntegerScan.box g s
    let c := IntegerScan.pair g a
    have checked : finish q g a r b = some x := by simpa [e,b] using ok
    unfold finish at checked
    have scanOK := IntegerScan.refinement g keep a r q.period stop q.period 0 default s
      ((scan_eq g keep a r q.period stop q.period 0 default).symm.trans e)
    have init : IntegerScan.box g default = Disk.initial := by
      change IntegerScan.box g ⟨⟨0,0⟩,⟨0,0⟩,0,0,0⟩ = Disk.initial
      simp [IntegerScan.box,IntegerScan.pair,IntegerScan.read,Disk.initial]
    rw [init] at scanOK
    cases h : proposal g c b.z b.d with
    | none => simp [c] at h; simp [h] at checked
    | some y =>
      change proposal g (IntegerScan.pair g a) b.z b.d = some y at h
      simp only [h, Option.bind_eq_bind, Option.bind_some] at checked
      split at checked
      · rename_i guard
        simp only [Bool.and_eq_true,decide_eq_true_eq] at guard
        cases checked
        obtain ⟨⟨⟨hp,_⟩,near⟩,tests⟩ := guard
        obtain ⟨z,hz,hd,pass⟩ := FinalAcceptance.reduce scanOK tests
        obtain ⟨root,mem,least,unique,pair,close⟩ := Disk.pair_sound hp hz pass
        change z.d = b.d at hd
        rw [hd] at pair
        refine ⟨b,h,root,mem,least,?_,unique,pair,close⟩
        have hx := (pair x (by simp)).2.2
        have distBound := g.normUp_bound (sub x q.seed)
        rw [value_sub,← dist_eq_norm] at distBound
        have bound : (g.normUp (sub x q.seed) : ℝ) + (q.ε : ℝ) ≤ q.radius := by
          exact_mod_cast near
        rw [dist_comm] at hx
        exact (dist_triangle root x.value q.seed.value).trans (by linarith only [hx,distBound,bound])
      · contradiction

end FractalSharkProofs.ReferenceOrbit.GPU.Research.CorrectingScan
