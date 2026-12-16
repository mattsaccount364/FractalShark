module

public import FractalSharkProofs.ReferenceOrbit.LAv3JetGuard
import Mathlib.Tactic.Ring

/-! Compare a serial coefficient reconstruction with a tree of adjacent
segments after a row has been selected. The reference at a join belongs
to neither child. It supplies the prepared step between them. The tree
never retimes a threshold test or changes a period boundary. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Rebuild
open GPU.Research.FrontierBridge

structure Coeff where
  a : ℂ
  b : ℂ
  q : ℂ

def extract (r : Row) : Coeff := ⟨r.a,r.b,r.xx⟩

noncomputable def merge (l : Coeff) (z : ℂ) (r : Coeff) : Coeff :=
  let a := 2*z*l.a
  let b := 2*z*l.b
  let q := 2*z*l.q+l.a^2
  ⟨r.a*a,r.a*b+r.b,r.a*q+r.q*a^2⟩

-- The boundary maps delta to delta*(2*z+delta). The right row
-- contributes the parameter, so inserting +dc at this step is erroneous.
noncomputable def prepare (z : ℂ) : Row := ⟨2*z,0,1,0,0⟩

theorem bridge (l : Row) (z : ℂ) : compose (compose l (prepare z)) Jet.init = Jet.push l z := by
  simp [Jet.init,Jet.push,prepare,compose]

theorem project (l r : Row) (z : ℂ) :
    merge (extract l) z (extract r) = extract (compose (compose l (prepare z)) r) := by
  simp [merge,extract,compose,prepare]

theorem through (l r : Row) (zs : List ℂ) :
    compose l (zs.foldl Jet.push r) = zs.foldl Jet.push (compose l r) := by
  induction zs generalizing r with
  | nil => rfl
  | cons z zs ih =>
    rw [List.foldl_cons,ih,List.foldl_cons,Jet.local_rule,Jet.local_rule,associative]

inductive Tree
  | leaf (inner : List ℂ)
  | fork (left : Tree) (boundary : ℂ) (right : Tree)

def serial : Tree → List ℂ
  | .leaf xs => xs
  | .fork l z r => serial l ++ z :: serial r

noncomputable def build : Tree → Coeff
  | .leaf xs => extract (xs.foldl Jet.push Jet.init)
  | .fork l z r => merge (build l) z (build r)

-- For exact arithmetic any adjacent partition has the same first
-- two coefficients and the same prepared-square coefficient. Inputs
-- may have arbitrary defects, which still enter JetGuard.selected.
theorem equivalent (t : Tree) : build t = extract ((serial t).foldl Jet.push Jet.init) := by
  induction t with
  | leaf => rfl
  | fork l z r a b =>
    rw [build,a,b,project,through,bridge,serial,List.foldl_append,List.foldl_cons]

-- The local rounding of an actual complex product need not be relative.
-- The estimate can be applied separately to every multiply in merge.
theorem product_loss (a b x y p : ℂ) :
    ‖a*b-p‖ ≤ ‖a‖*‖b-y‖+‖a-x‖*‖y‖+‖x*y-p‖ := by
  rw [show a*b-p = a*(b-y)+(a-x)*y+(x*y-p) by ring]
  refine (norm_add_le ..).trans (add_le_add (norm_add_le ..) le_rfl |>.trans ?_)
  simp only [norm_mul,le_refl]

-- For q = A*P + Q*B^2, P is the prepared left coefficient,
-- B the prepared left linear coefficient and A,Q come from the right.
-- Include both input discrepancies and the measured local arithmetic error.
theorem quadratic_loss (A P Q B a p q b out : ℂ) :
    ‖A*P+Q*B^2-out‖ ≤
      (‖A‖*‖P-p‖+‖A-a‖*‖p‖) +
      (‖Q‖*(‖B-b‖*‖B+b‖)+‖Q-q‖*‖b‖^2) + ‖a*p+q*b^2-out‖ := by
  rw [show A*P+Q*B^2-out =
      (A*(P-p)+(A-a)*p)+(Q*((B-b)*(B+b))+(Q-q)*b^2)+(a*p+q*b^2-out) by ring]
  refine (norm_add_le ..).trans (add_le_add ((norm_add_le ..).trans
    (add_le_add (norm_add_le ..) (norm_add_le ..))) le_rfl |>.trans ?_)
  simp only [norm_mul,norm_pow,le_refl]

def joins : Tree → ℕ
  | .leaf _ => 0
  | .fork l _ r => joins l+joins r+1

-- Count complex products, including complex squares. Linear Step takes
-- two products and Composite takes four. The sparse quadratic companion
-- takes two more per step and five more per join, reusing 2*z*l.a.
def work (square : Bool) : Tree → ℕ
  | .leaf xs => (if square then 4 else 2)*xs.length
  | .fork l _ r => work square l + work square r + if square then 9 else 4

theorem count (t : Tree) :
    work false t = 2*(serial t).length+2*joins t ∧
    work true t = 4*(serial t).length+5*joins t := by
  induction t with
  | leaf => simp [work,serial,joins]
  | fork l z r a b =>
    simp only [work,serial,List.length_append,List.length_cons,joins,Bool.false_eq_true,
      ite_true,ite_false]
    omega

-- A price in nanoseconds per issued wave is distinct from work. If
-- the two children execute concurrently the slower child dominates.
def span (square : Bool) : Tree → ℕ
  | .leaf xs => (if square then 4 else 2)*xs.length
  | .fork l _ r => max (span square l) (span square r) + if square then 9 else 4

theorem floor (s : Bool) (t : Tree) : span s t ≤ work s t := by
  induction t with
  | leaf => exact le_rfl
  | fork l z r a b => simp only [span,work]; omega

-- Repeated applications must repay every additional product in the
-- builder. There is no assumed overlap between construction and use.
theorem gain (t : Tree) (price other visits avoided application : ℕ) :
    work true t*price + other + visits*application < work false t*price + visits*avoided ↔
      (2*(serial t).length+3*joins t)*price + other + visits*application < visits*avoided := by
  have h : work true t = work false t + (2*(serial t).length+3*joins t) := by
    obtain ⟨a,b⟩ := count t
    omega
  rw [h,add_mul,add_assoc,add_assoc,Nat.add_lt_add_iff_left,add_assoc]

end FractalSharkProofs.ReferenceOrbit.LAv3.Rebuild
