module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.CutBudget
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The right challenger for a high product includes the *full* direct
convolution. A triangular work reduction need not remove an issue wave.
Model one coherent cooperative grid with whole-step in-grid NTT repair. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnCost
open CutBudget AlignedHigh

-- The padded operands include at least one extra sign word. At least
-- n columns therefore survive and n terms per surviving column suffice.
theorem traffic (nr : Bool) (f : Formula) {a b g w gap : ℕ}
    (hw : 0 < w) (width : a ≤ b) :
    let s := layout nr f a b g w gap
    s.terms ≤ s.columns*s.words := by
  have cut := capacity a b g w f hw width
  let n := a+rounds (gap+(f == .reduced).toNat) 32+1
  let k := (plan a b g w f).skip*w
  have enough : n ≤ 2*n-1-k := by unfold n k; omega
  have cols := (Nat.sub_le (n*n) ((plan a b g w f).skip*((plan a b g w f).skip+1)*w*w/2)).trans
    (Nat.mul_le_mul_right n enough)
  simp only [layout,HeadTiles.products]
  rw [mul_assoc _ (2*_ - 1 - _)]
  exact Nat.mul_le_mul_left _ cols

-- The second inequality puts an explicit limit on issue capacity.
-- The quote includes one 96-bit accumulator per column reduction.
theorem provision (nr : Bool) (f : Formula) {a b g w gap : ℕ}
    (hw : 0 < w) (width : a ≤ b) (r : Rates) (team : ℕ) (ok : fitsTeam r team = true) :
    let s := layout nr f a b g w gap
    s.terms ≤ StripedProduct.waves r.blocks r.threads team s.columns *
      (r.blocks*(r.threads/(32*team))) * (rounds s.words (32*team) * (32*team)) :=
  (traffic (g := g) (gap := gap) nr f hw width).trans (capacity_paid r _ team ok)

def sameWave (r : Rates) (x y : Shape) (team : ℕ) : Prop :=
  x.words = y.words ∧ x.prework = y.prework ∧
  StripedProduct.waves r.blocks r.threads team x.columns =
    StripedProduct.waves r.blocks r.threads team y.columns

-- At equal padded width, prework and waves, shortened products do not
-- improve this *schedule*. One additional join costs exactly one join.
theorem plateau (r : Rates) (x y : Shape) (team : ℕ) (same : sameWave r x y team) :
    quote {r with joins := r.joins+1} x team = quote r y team + r.p.join := by
  obtain ⟨words,prep,waves⟩ := same
  simp only [quote,words,prep,waves]
  ring

-- Selecting the better *fixed* schedule for a whole pass must include
-- repair overhead. No oracle is allowed to select the cheap branch
-- per iteration in retrospect.
theorem direct (w : Work) (full misses : ℕ) (a : full ≤ w.short) (b : full ≤ w.full) :
    w.setup+(w.interior+w.exits)*full ≤ w.time misses := by
  unfold Work.time Work.fixed
  rw [add_mul]
  have := Nat.mul_le_mul_left w.interior a
  have := Nat.mul_le_mul_left w.exits b
  omega

structure Account where
  paid : ℕ
  reclaimed : ℕ
  proposal : ℕ
  failures : ℕ
  repair : ℕ
  deriving Repr

def Account.total (a : Account) := a.paid-a.reclaimed + a.proposal + a.failures*a.repair

theorem strictly_faster (a : Account) (safe : a.reclaimed ≤ a.paid) :
    a.total < a.paid ↔ a.proposal+a.failures*a.repair < a.reclaimed := by
  unfold Account.total
  omega

-- reserve is the measured verifier and unchanged host work. Under a
-- throughput shock, credit at most the discounted launch time. A later
-- certificate may replace just the pass suffix and the existing check.
def credit (paid reserve launch pct : ℕ) := min (paid-reserve) (launch*pct/100)

theorem retained {paid reserve : ℕ} (h : reserve ≤ paid) (launch pct : ℕ) :
    reserve ≤ paid - credit paid reserve launch pct := by
  unfold credit
  omega

def replaceSuffix (paid sharedCost suffixCost checkCost oldPrefix newPrefix verify : ℕ) :=
  paid-(sharedCost+suffixCost+checkCost) + (sharedCost-oldPrefix) + newPrefix + verify

theorem no_overlap {p shared suffix check old next verify : ℕ}
    (fit : shared+suffix+check ≤ p) (pref : old ≤ shared) :
    replaceSuffix p shared suffix check old next verify + suffix + check + old =
      p + next + verify := by
  unfold replaceSuffix
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnCost
