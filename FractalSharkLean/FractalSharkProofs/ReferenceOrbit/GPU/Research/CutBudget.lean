module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.OutputGuard
import Mathlib.Tactic.Linarith

/-! A cut is a proposal, never an error permit. Price one resident grid,
including the affine carry, collective acceptance, and exact repairs.
Keep arithmetic rates and measured whole-solver budgets separate. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.CutBudget
open AlignedHigh

-- a and b count input and requested output words. Two normalized inputs
-- can have product height 64*a-1. The guard is before cancellation, so
-- even a positive guard never replaces the endpoint agreement test.
def tiles (a b guard w : ℕ) := (64*a-(1+32*b+guard))/(32*w)
def plan (a b guard w : ℕ) (f : Formula) : Cut :=
  ⟨32*w,tiles a b guard w - 1,f⟩

theorem slack {a b g w : ℕ} (hw : 0 < w) (room : 0 < tiles a b g w) :
    32*w*tiles a b g w + 1 + 32*b + g ≤ 64*a ∧
    64*a < 32*w*(tiles a b g w+1) + 1 + 32*b + g := by
  have lo := Nat.mul_div_le (64*a-(1+32*b+g)) (32*w)
  have hi := Nat.lt_mul_div_succ (64*a-(1+32*b+g)) (by omega : 0 < 32*w)
  have pos := Nat.mul_pos (show 0 < 32*w by omega) room
  unfold tiles at *
  rw [Nat.mul_comm (32*w)] at lo pos
  constructor
  · rw [Nat.mul_comm (32*w)]; omega
  · omega

theorem capacity (a b g w : ℕ) (f : Formula) (hw : 0 < w) (width : a ≤ b) :
    (plan a b g w f).skip*w ≤ a := by
  have hd : 0 < 32*w := by omega
  have lim := Nat.mul_div_le (64*a-(1+32*b+g)) (32*w)
  have h := Nat.mul_le_mul_right w (Nat.sub_le (tiles a b g w) 1)
  rw [Nat.mul_comm (32*w),Nat.mul_left_comm] at lim
  unfold plan
  simp only
  unfold tiles at *
  omega

-- Keeping the full storage result at the bottom of a dispatch bucket
-- eliminates the entire triangular saving when the cut has fewer than
-- two whole tiles. The three guards use this same general test.
theorem no_triangle {a b g w : ℕ} (f : Formula) (hw : 0 < w)
    (small : 64*a < 32*b+1+g+64*w) : (plan a b g w f).skip = 0 := by
  have bound : tiles a b g w < 2 :=
    (Nat.div_lt_iff_lt_mul (by omega : 0 < 32*w)).mpr (by omega)
  simp only [plan]
  omega

structure Shape where
  words : ℕ
  skipped : ℕ
  terms : ℕ
  columns : ℕ
  prework : ℕ
  deriving Repr

-- One column per output word and product stream. Include a sign word
-- for a signed temporary, and one further bit before reduced products.
def layout (nr : Bool) (f : Formula) (a out guard w gap : ℕ) : Shape :=
  let red := f == .reduced
  let n := a+rounds (gap+red.toNat) 32+1
  let p := if red then Schedule.products nr else RedesignCost.school nr
  let k := (plan a out guard w f).skip
  let prep := if red then (if nr then 5 else 2)*n else 0
  ⟨n,k*w,p*HeadTiles.products n n w k,p*(2*n-1-k*w),prep⟩

structure Rates where
  p : RedesignCost.Prices
  blocks : ℕ
  threads : ℕ
  visits : ℕ
  joins : ℕ
  deriving Repr

-- Use the slowest column in every wave. Each warp tree has three
-- accumulator words. The final two interval limits share one carry
-- pass only in the optimistic regime.
def quote (r : Rates) (s : Shape) (team : ℕ) : ℕ :=
  let wave := StripedProduct.waves r.blocks r.threads team s.columns
  let terms := rounds s.words (32*team)
  let tree := 3*(5+team.log2)
  let prepare := rounds (s.prework*r.visits) (r.blocks*r.threads)*r.p.visit
  let joins := r.joins + (if s.prework = 0 then 0 else 1)
  wave*(terms*r.p.mul+(r.visits*terms+tree)*r.p.visit) + prepare + joins*r.p.join

-- A feasible subteam must fit the block. Zero issue waves must not
-- make an impossible team appear to win the comparison.
def fitsTeam (r : Rates) (team : ℕ) : Bool :=
  0 < r.blocks && 0 < team && 32*team ≤ r.threads && r.threads%(32*team) == 0

theorem capacity_paid (r : Rates) (s : Shape) (team : ℕ) (ok : fitsTeam r team = true) :
    s.columns*s.words ≤ StripedProduct.waves r.blocks r.threads team s.columns *
      (r.blocks*(r.threads/(32*team))) * (rounds s.words (32*team) * (32*team)) := by
  simp only [fitsTeam,Bool.and_eq_true,decide_eq_true_eq] at ok
  exact StripedProduct.coverage ok.1.1.2
    (Nat.mul_pos ok.1.1.1 (Nat.div_pos ok.1.2 (by have := ok.1.1.2; omega)))

-- setup includes the retained tables needed for an exact repair.
-- Do not add a second launch fee for a repair inside the same grid.
structure Work where
  baseline : ℕ
  setup : ℕ
  interior : ℕ
  exits : ℕ
  short : ℕ
  full : ℕ
  replay : ℕ
  deriving Repr

def Work.fixed (s : Work) := s.setup + s.interior*s.short + s.exits*s.full
def Work.time (s : Work) (repairs : ℕ) := s.fixed + repairs*s.replay

def ceiling (s : Work) := CompletionCosts.ceiling (95*s.baseline/100) s.fixed s.replay

theorem margin {s : Work} {limit : ℕ} (ok : ceiling s = some limit) (n : ℕ) :
    100*s.time n ≤ 95*s.baseline ↔ n ≤ limit := by
  rw [← CompletionCosts.quoted ok n,Nat.le_div_iff_mul_le (by decide),
    Nat.mul_comm _ 100,Nat.mul_comm s.replay]
  rfl

theorem lost {s : Work} (ok : ceiling s = none) (p : 0 < s.replay) (n : ℕ) :
    95*s.baseline < 100*s.time n := by
  have h := CompletionCosts.impossible p ok n
  rw [Nat.div_lt_iff_lt_mul (by decide),Nat.mul_comm _ 100,Nat.mul_comm s.replay] at h
  exact h

end FractalSharkProofs.ReferenceOrbit.GPU.Research.CutBudget
