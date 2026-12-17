module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnRepair
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnMagnitude
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Cooperative
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Direct column cost in a single resident grid. All terms in an
inequality share one unit. The nonlinear effects of occupancy, traffic,
unbalanced warps and register pressure need explicit prices. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnPrices

def length (w : ℕ) := w+8
def pairs (w : ℕ) := length w+2
def groups (w : ℕ) := (pairs w+255)/256
def blocks (nr : Bool) := if nr then 4 else 2

-- Count products in the actual symmetric square. Each off-diagonal
-- pair is evaluated once for X and once for Y. A diagonal survives
-- exactly when its tile index i satisfies 2*i >= k.
def retained (w k : ℕ) := HeadTiles.products (length w) (length w) 8 k
def diag (w k : ℕ) := length w-8*((k+1)/2)
def square (w k : ℕ) := (retained w k+diag w k)/2
def render (w k : ℕ) := 2*square w k+retained w k
def newton (w k : ℕ) := render w k+4*retained w k
def gauss (w k : ℕ) := render w k+3*retained w k
def realOnly (nr : Bool) (w k : ℕ) := square w k + if nr then retained w k else 0

theorem diagonal (i k : ℕ) : 2*(i/8) < k ↔ i < 8*((k+1)/2) := by omega

theorem room (w required : ℕ) (larger : w ≤ required) :
    ColumnTrial.skip w required * 8 ≤ length w := by
  unfold ColumnTrial.skip length
  omega

theorem square_cost (w k : ℕ) (fit : k*8 ≤ length w) :
    2*square w k = retained w k+diag w k := by
  have count := HeadTiles.count _ _ _ _ fit fit
  have tri := HeadTiles.triangle 8 k
  have parity : ∃ n : ℕ, length w * length w + length w = 2*n := by
    have split : length w = 2*(length w/2) ∨ length w = 2*(length w/2)+1 := by omega
    rcases split with a|a
    · refine ⟨2*(length w/2)^2 + length w/2,?_⟩
      conv => lhs; rw [a]
      ring
    · refine ⟨2*(length w/2)^2 + 3*(length w/2)+1,?_⟩
      conv => lhs; rw [a]
      ring
  obtain ⟨n,even⟩ := parity
  unfold square retained diag
  omega

theorem price (w k : ℕ) (fit : k*8 ≤ length w) :
    render w k = 2*retained w k+diag w k ∧
    newton w k = 6*retained w k+diag w k ∧
    gauss w k + retained w k = newton w k ∧
    realOnly true w k + 3*retained w k + square w k = gauss w k := by
  have := square_cost w k fit
  simp only [realOnly,ite_true,gauss,newton,render]
  omega

theorem uncut (w : ℕ) :
    render w 0 = 2*(length w)^2+length w ∧
    newton w 0 = 6*(length w)^2+length w ∧
    gauss w 0 = 5*(length w)^2+length w := by
  obtain ⟨a,b,c,_⟩ := price w 0 (by simp)
  simp only [retained,HeadTiles.products,diag,Nat.zero_mul,Nat.zero_div,Nat.sub_zero] at a b c
  norm_num at a b c
  rw [pow_two]
  omega

-- The saved multiplication must fund the extra signed-difference
-- work, including any precomputation and longer critical path.
theorem gauss_price (w k mul delta fixed imbalance : ℕ) :
    gauss w k*mul + retained w k*delta + fixed + imbalance < newton w k*mul ↔
      retained w k*delta + fixed + imbalance < retained w k*mul := by
  have eq : newton w k = gauss w k + retained w k := by unfold newton gauss; omega
  rw [eq,add_mul]
  omega

-- Baseline is measured, not reconstructed from counts. Credit only
-- the attributed part work, with one multiplication throughput for
-- both arms. Compare a five-percent target without rounding a quotient.
def target (total work before after extra : ℕ) :=
  100*((total-work+extra)*before+work*after) ≤ 95*total*before

theorem required (total work before after extra : ℕ) (part : work ≤ total) :
    target total work before after extra ↔
      (5*total+100*extra)*before + 100*work*after ≤ 100*work*before := by
  unfold target
  rw [add_mul,Nat.sub_mul]
  have := Nat.mul_le_mul_right before part
  rw [Nat.add_mul,Nat.mul_assoc,Nat.mul_assoc]
  simp only [mul_add,mul_assoc]
  omega

-- At least 30% of the original time must scale with the underlying
-- products, even granting zero incremental cost to signed differences.
theorem share (w k total work extra : ℕ) (part : work ≤ total)
    (positive : 0 < retained w k) (fit : k*8 ≤ length w)
    (ok : target total work (newton w k) (gauss w k) extra) :
    30*total+600*extra ≤ 100*work := by
  have h := (required _ _ _ _ _ part).mp ok
  obtain ⟨_,n,g,_⟩ := price w k fit
  apply le_of_mul_le_mul_right _ positive
  rw [← g] at h
  have fee := Nat.mul_le_mul_left (5*total+100*extra)
    (show 6*retained w k ≤ gauss w k+retained w k by omega)
  nlinarith

-- One 256-thread owner processes a whole pair at each lane. Its
-- initial width reset is followed by four block joins per pass. The
-- channel owners can progress concurrently, hence the critical-path
-- count has no multiplier for the number of outputs.
def localJoins (w : ℕ) := 1 + 4*groups w
def outputPasses (required : ℕ) := (required+255)/256
def shared (w : ℕ) := 8*(pairs w+8)+4*8

theorem visits (w : ℕ) :
    (groups w-1)*256 < pairs w ∧ pairs w ≤ groups w*256 ∧
    (groups w ≤ 17 ↔ w ≤ 4342) ∧ (w ≤ 4096 → shared w ≤ 48*1024) := by
  unfold groups shared pairs length
  omega

theorem checkpoint (w capacity : ℕ) (ok : w ≤ capacity) :
    outputPasses w ≤ outputPasses capacity ∧
    ColumnTrial.skip w capacity ≤ ColumnTrial.skip w w := by
  exact ⟨by unfold outputPasses; omega,ColumnTrial.checkpoint _ _ ok⟩

-- Split each channel over its pair segments. One extra grid join
-- publishes maps, another publishes digits and extrema. The original
-- outer Step joins are common to both choices. Prefix, halo reads,
-- spill, traffic and any extra block joins must all be charged.
def segmented (nr : Bool) (w resident : ℕ) := blocks nr * groups w ≤ resident
def bill (w localPrice : ℕ) := localJoins w*localPrice
def distributed (localPrice sync fee : ℕ) := 5*localPrice + 2*sync + fee

theorem split_wins (w localPrice sync fee : ℕ) :
    distributed localPrice sync fee < bill w localPrice ↔
      2*sync+fee < 4*(groups w-1)*localPrice := by
  have positive : 0 < groups w := by unfold groups pairs length; omega
  have h : localJoins w = 5+4*(groups w-1) := by unfold localJoins; omega
  rw [distributed,bill,h,add_mul]
  omega

theorem first_win (cost extra : ℕ) (p : 0 < cost) (s : ℕ) :
    extra < s*cost ↔ extra/cost+1 ≤ s := by
  rw [← Nat.div_lt_iff_lt_mul p]
  omega

theorem no_cut (w localPrice sync fee : ℕ) (single : w ≤ 246) :
    bill w localPrice ≤ distributed localPrice sync fee := by
  rw [← not_lt,split_wins]
  have one : groups w = 1 := by unfold groups pairs length; omega
  simp [one]

-- Use the actual number of advances. A stopped rendering sample enters
-- Capture but does not advance. A premature publication is a full replay.
-- The final (possibly short) normal advance of each chunk is wide.
def checkpoints (n : ℕ) (last : Bool) :=
  if last then (n-1)/1024 else ServiceCost.chunks n

theorem progress (n : ℕ) (stop : Bool) (positive : stop.toNat ≤ n) :
    checkpoints n stop ≤ n-stop.toNat ∧
      checkpoints n stop + (n-stop.toNat-checkpoints n stop) = n-stop.toNat := by
  cases stop <;> simp [checkpoints,ServiceCost.chunks] <;> omega

def ordinary (nr : Bool) (w k : ℕ) := if nr then newton w k else render w k

-- All counts exclude separate-exponent passes, whose alignment charge
-- must be priced independently. Guard repairs recompute a full result.
def billProducts (nr : Bool) (w capacity hot wide repairs replays : ℕ) :=
  ordinary nr w (ColumnTrial.skip w w)*hot +
  ordinary nr w (ColumnTrial.skip w capacity)*wide + ordinary nr w 0*(repairs+replays)

theorem replay (nr : Bool) (w capacity hot wide repairs replays : ℕ) :
    billProducts nr w capacity hot wide repairs replays =
      billProducts nr w capacity hot wide 0 0 + ordinary nr w 0*(repairs+replays) := by
  simp [billProducts]

-- Price only the observed failed arms. Eager pays the whole repair,
-- partial pays the failed streams plus mask and imbalance overhead.
-- Both use the same two extra grid joins whenever any stream fails.
def retried (full sync : ℕ) (work : List ℕ) :=
  work.length*(full+2*sync)
def partialCost (extra sync : ℕ) (work : List ℕ) :=
  work.sum + work.length*(2*sync)+extra

theorem partial_wins (full extra sync : ℕ) (work : List ℕ) :
    partialCost extra sync work < retried full sync work ↔
      work.sum+extra < work.length*full := by
  unfold partialCost retried
  rw [mul_add]
  omega

-- Recovering every attempted component loses whenever trial work is
-- positive. A structural zero precheck can skip exactly that charge.
theorem all_repaired (attempts full trial precheck : ℕ) :
    precheck+attempts*full < attempts*(trial+full) ↔ precheck < attempts*trial := by
  rw [mul_add]
  omega

-- The arithmetic saving can disappear in an unchanged slow partition.
-- x is the longest competing path in a resident grid. The y path is
-- shortened to z and the new coordination is on the critical path.
theorem imbalance {x y z fee : ℕ} :
    max x z + fee < max x y ↔ x+fee < y ∧ z+fee < y := by omega

theorem edges :
    groups 129 = 1 ∧ groups 178 = 1 ∧ groups 4096 = 17 ∧
    localJoins 4096 = 69 ∧ shared 4096 = 32944 ∧
    checkpoints 16045 false = 16 ∧ checkpoints 16045 true = 15 ∧
    ColumnTrial.skip 129 129 = 14 ∧ ColumnTrial.skip 129 256 = 0 ∧
    ColumnTrial.skip 2432 4096 = 94 ∧
    segmented true 4096 68 ∧ ¬segmented true 4096 65 := by
  unfold segmented
  decide +kernel

-- Whole passes can run at very different active widths. The price
-- below is per 32-bit product. Real-axis specialization, if valid,
-- replaces both complex streams and cannot be stacked with Gauss.
def candidate (real : Bool) (w : ℕ) :=
  if real then realOnly true w 0 else gauss w 0

def removable (real : Bool) (w : ℕ) := newton w 0 - candidate real w

theorem removed (real : Bool) (w : ℕ) :
    removable real w + candidate real w = newton w 0 ∧
    2*removable real w =
      if real then 9*(length w)^2+length w else 2*(length w)^2 := by
  have ⟨_,_,a,b⟩ := price w 0 (by simp)
  have h := square_cost w 0 (by simp)
  have base := uncut w
  have full : retained w 0 = (length w)^2 := by omega
  have d : diag w 0 = length w := by simp [diag]
  cases real <;> simp only [removable,candidate,Bool.false_eq_true,ite_false,ite_true] <;> omega

theorem trajectory (passes : List (ℕ × Bool)) (n : ℕ) :
    n*(passes.map (fun p => removable p.2 p.1)).sum +
      n*(passes.map (fun p => candidate p.2 p.1)).sum =
      n*(passes.map (fun p => newton p.1 0)).sum := by
  induction passes with
  | nil => simp
  | cons p ps ih =>
    simp only [List.map_cons,List.sum_cons,mul_add]
    have h := congrArg (n*·) (removed p.2 p.1).1
    rw [mul_add] at h
    omega

/-- Elapsed and extra are nanoseconds, unit is femtoseconds. The
threshold includes a certified endpoint if elapsed is the solve time.
Saturating subtraction cannot grant a win when there is no saving. -/
def minimumPrice (elapsed extra count : ℕ) :=
  ((elapsed+20*extra)*50000+count-1)/count

theorem completeTarget (elapsed extra count unit : ℕ) (pos : 0 < count) :
    minimumPrice elapsed extra count ≤ unit ↔
      100*(1000000*(elapsed+extra)-unit*count) ≤ 95*(1000000*elapsed) := by
  unfold minimumPrice
  rw [← Nat.lt_succ_iff,Nat.div_lt_iff_lt_mul pos,Nat.succ_mul unit count]
  omega

theorem passBound (pass elapsed extra count unit : ℕ) (part : pass ≤ elapsed)
    (miss : 20*unit*count < 1000000*pass) :
    95*(1000000*elapsed) < 100*(1000000*(elapsed+extra)-unit*count) := by
  rw [mul_assoc] at miss
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnPrices
