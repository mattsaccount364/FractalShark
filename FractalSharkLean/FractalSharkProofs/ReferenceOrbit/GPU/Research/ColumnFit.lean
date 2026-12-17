module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnPrices
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Fitting a common-origin timing model. Each sample is per published
step, including the stopping probe. The features are 32-bit products
and block passes on the critical path. The intercept absorbs the rest,
including synchronization and amortized chunk overhead. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnFit
open ColumnPrices

structure Row where
  products : ℚ
  passes : ℚ
  ns : ℚ
  deriving Inhabited, Repr

structure Price where
  fixed : ℚ
  mul : ℚ
  pass : ℚ
  deriving Inhabited, Repr

def features (nr guarded : Bool) (w capacity n retries replays : ℕ) (stop : Bool)
    (duration : ℕ) : Row :=
  let ends := checkpoints n stop
  let hot := n-stop.toNat-ends
  let steps := hot+ends+retries+replays
  let products := if guarded then billProducts nr w capacity hot ends retries replays
    else ordinary nr w 0*steps
  ⟨(products:ℚ)/n, (groups w*steps:ℕ)/ (n:ℚ), (duration:ℚ)/n⟩

def predict (p : Price) (x : Row) := p.fixed+p.mul*x.products+p.pass*x.passes

def total (f : Row → ℚ) : List Row → ℚ
  | [] => 0
  | x::xs => f x + total f xs

def covariance (xs : List Row) (f g : Row → ℚ) :=
  xs.length*total (fun x => f x*g x) xs - total f xs*total g xs

def det (xs : List Row) :=
  covariance xs Row.products Row.products * covariance xs Row.passes Row.passes -
  covariance xs Row.products Row.passes ^ 2

def fit (xs : List Row) : Price :=
  let a := covariance xs Row.products Row.products
  let b := covariance xs Row.products Row.passes
  let c := covariance xs Row.passes Row.passes
  let x := covariance xs Row.products Row.ns
  let y := covariance xs Row.passes Row.ns
  let m := (c*x-b*y)/det xs
  let t := (a*y-b*x)/det xs
  let f := (total Row.ns xs-m*total Row.products xs-t*total Row.passes xs)/xs.length
  ⟨f,m,t⟩

def residual (p : Price) (x : Row) := x.ns - predict p x
def loss (p : Price) := total (fun x => residual p x ^ 2)

-- The runner checks the following rational identities on the supplied
-- fit before using any price. They certify global optimality for this
-- objective even if model error on a different workload is large.
def normal (p : Price) (xs : List Row) : Bool :=
  total (residual p) xs == 0 &&
  total (fun x => residual p x*x.products) xs == 0 &&
  total (fun x => residual p x*x.passes) xs == 0

theorem leastSquares (p q : Price) (xs : List Row) (ok : normal p xs) :
    loss p xs ≤ loss q xs := by
  have decomp (ys : List Row) : loss p ys ≤ loss q ys +
      2*((q.fixed-p.fixed)*total (residual p) ys +
      (q.mul-p.mul)*total (fun x => residual p x*x.products) ys +
      (q.pass-p.pass)*total (fun x => residual p x*x.passes) ys) := by
    induction ys with
    | nil => simp [loss,total]
    | cons x ys ih =>
      have pt : residual p x ^ 2 ≤ residual q x ^ 2 +
          2*((q.fixed-p.fixed)*residual p x+(q.mul-p.mul)*(residual p x*x.products)+
          (q.pass-p.pass)*(residual p x*x.passes)) := by
        unfold residual predict
        have h := sq_nonneg (predict q x-predict p x)
        unfold predict at h
        linarith
      simp only [loss,total] at ih ⊢
      linarith
  simp only [normal,Bool.and_eq_true,beq_iff_eq] at ok
  simpa [ok.1.1,ok.1.2,ok.2] using decomp xs

-- A strictly safe claim on a *new* run needs two supplied bounds.
-- A previously observed residual is not a guarantee of either bound.
theorem band {p q : Price} {x y : Row} {a b : ℚ}
    (hx : |residual p x| ≤ a) (hy : |residual q y| ≤ b)
    (gap : predict p x+a < predict q y-b) : x.ns < y.ns := by
  rw [abs_le] at hx hy
  unfold residual at hx hy
  linarith

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnFit
