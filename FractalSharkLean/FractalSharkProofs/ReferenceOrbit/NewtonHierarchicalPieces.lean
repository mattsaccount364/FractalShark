module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPath
public import Mathlib.Algebra.Polynomial.Div
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Ordered piece composition. A bookkeeping variable X counts total
degree in both inputs, independently of the second-order parameter jet.
Congruence modulo X^(d+1) expresses exactly the diagonals retained by the
host merge. It does not assert identical rounded coefficients. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPieces
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHierarchicalTransport
open NewtonHierarchicalPolynomial Polynomial

abbrev Series := Polynomial Jet

def Agree (d : ℕ) (x y : Series) : Prop := X^(d+1) ∣ x-y

variable {d : ℕ} {x y u v : Series}

theorem Agree.refl (x : Series) : Agree d x x := by simp [Agree]

theorem Agree.trans (h : Agree d x y) (g : Agree d y u) : Agree d x u := by
  unfold Agree at *
  simpa only [sub_add_sub_cancel] using dvd_add h g

theorem Agree.add (h : Agree d x y) (g : Agree d u v) : Agree d (x+u) (y+v) := by
  unfold Agree at *
  rw [show x+u-(y+v) = (x-y)+(u-v) by ring]
  exact dvd_add h g

theorem Agree.mul (h : Agree d x y) (g : Agree d u v) : Agree d (x*u) (y*v) := by
  unfold Agree at *
  rw [show x*u-y*v = (x-y)*u+y*(u-v) by ring]
  exact dvd_add (dvd_mul_of_dvd_left h _) (dvd_mul_of_dvd_right g _)

theorem Agree.pow (h : Agree d x y) (m : ℕ) : Agree d (x^m) (y^m) := by
  induction m with
  | zero => simp [Agree]
  | succ m ih => rw [pow_succ,pow_succ]; exact ih.mul h

theorem Agree.zero (h : Agree d x y) (hy : X ∣ y) : X ∣ x := by
  have q := (dvd_pow_self X (by omega : d+1 ≠ 0)).trans h
  simpa using dvd_add q hy

def item (t b : Series) (m : Term) := C (scalar m.a) * t^m.i * b^m.j
def read (t b : Series) (p : List Term) := (p.map (item t b)).sum

theorem read_cons (t b : Series) (m : Term) (p : List Term) :
    read t b (m::p) = item t b m + read t b p := by simp [read]

theorem read_append (t b : Series) (p q : List Term) :
    read t b (p++q) = read t b p + read t b q := by simp [read]

theorem read_cross (t b : Series) (p q : List Term) :
    read t b (cross p q) = read t b p * read t b q := by
  induction p with
  | nil => simp [read,cross]
  | cons m p ih =>
    have row : read t b (q.map (m.join ·)) = item t b m * read t b q := by
      clear ih
      induction q with
      | nil => simp [read]
      | cons n q h =>
        rw [List.map_cons,read_cons,read_cons t b n,mul_add,h]
        congr 1
        simp only [item,Term.join,scalar_mul,map_mul,pow_add]
        ring
    rw [show cross (m::p) q = q.map (m.join ·) ++ cross p q by simp [cross],
        read_append,row,ih,read_cons,add_mul]

theorem cut_read (d : ℕ) (hx : X ∣ x) (hy : X ∣ y) (p : List Term) :
    Agree d (read x y (cut d p)) (read x y p) := by
  induction p with
  | nil => exact .refl _
  | cons m p ih =>
    by_cases keep : m.degree ≤ d
    · rw [show cut d (m::p) = m::cut d p by simp [cut,keep],read_cons,read_cons]
      exact (Agree.refl _).add ih
    · rw [show cut d (m::p) = cut d p by simp [cut,keep],read_cons]
      have h : X^(d+1) ∣ item x y m := by
        apply (pow_dvd_pow X (show d+1 ≤ m.i+m.j from Nat.lt_of_not_ge keep)).trans
        rw [pow_add]
        exact mul_dvd_mul (dvd_mul_of_dvd_right (pow_dvd_pow_of_dvd hx _) _) (pow_dvd_pow_of_dvd hy _)
      unfold Agree at *
      rw [show read x y (cut d p) - (item x y m + read x y p) =
             (read x y (cut d p) - read x y p) - item x y m by ring]
      exact dvd_sub ih h

/-- The right model's entrance variable is replaced by the polynomial
arriving from the left. An intermediate power may discard its high
diagonals right away, even before the multiplication by b^j. -/
def powerTerms (d : ℕ) (p : List Term) : ℕ → List Term
  | 0 => [⟨0,0,1⟩]
  | n+1 => cut d (cross (powerTerms d p n) p)

theorem read_power (d : ℕ) (hx : X ∣ x) (hy : X ∣ y) (p : List Term) (n : ℕ) :
    Agree d (read x y (powerTerms d p n)) ((read x y p)^n) := by
  induction n with
  | zero =>
    have one : scalar 1 = 1 := rfl
    simp [powerTerms,read,item,one,Agree]
  | succ n ih =>
    rw [powerTerms,pow_succ]
    refine (cut_read d hx hy _).trans ?_
    rw [read_cross]
    exact ih.mul (.refl _)

def substitute (d : ℕ) (p q : List Term) :=
  q.flatMap fun m => cut d (cross [⟨0,m.j,m.a⟩] (powerTerms d p m.i))

theorem read_substitute (d : ℕ) (hx : X ∣ x) (hy : X ∣ y) (p q : List Term) :
    Agree d (read x y (substitute d p q)) (read (read x y p) y q) := by
  induction q with
  | nil => exact .refl _
  | cons m q ih =>
    rw [show substitute d p (m::q) =
          cut d (cross [⟨0,m.j,m.a⟩] (powerTerms d p m.i)) ++ substitute d p q by simp [substitute],
        read_append, read_cons]
    refine Agree.add ((cut_read d hx hy _).trans ?_) ih
    rw [read_cross, show item (read x y p) y m =
          read x y [⟨0,m.j,m.a⟩] * (read x y p)^m.i by simp [read,item]; ring]
    exact (Agree.refl _).mul (read_power d hx hy p m.i)

/-- Starting immediately after Z_(s+1), perform n scalar-base updates.
A later piece starts from t, while the first piece sees t+b. -/
def run (a : ℂ) (s : ℕ) (t b : Series) : ℕ → Series
  | 0 => t
  | n+1 =>
    let z := run a s t b n
    (C (scalar (2*orbit a (s+n+1))) + z)*z + b

theorem run_zero (a : ℂ) (s n : ℕ) (hx : X ∣ x) (hy : X ∣ y) :
    X ∣ run a s x y n := by
  induction n with
  | zero => exact hx
  | succ n ih => exact dvd_add (dvd_mul_of_dvd_right ih _) hy

theorem run_add (a : ℂ) (s j k : ℕ) (x y : Series) :
    run a s x y (j+k) = run a (s+j) (run a s x y j) y k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [← Nat.add_assoc,run,ih,run,Nat.add_assoc s j k]

theorem run_agree (a : ℂ) (s n : ℕ) (h : Agree d x u) (y : Series) :
    Agree d (run a s x y n) (run a s u y n) := by
  induction n with
  | zero => exact h
  | succ n ih => exact (((Agree.refl _).add ih).mul ih).add (.refl _)

def Model (a : ℂ) (d s n : ℕ) (p : List Term) :=
  ∀ x y : Series, X ∣ x → X ∣ y → Agree d (read x y p) (run a s x y n)

/-- A worker owns a contiguous range of the scalar tape. -/
def segment (a : ℂ) (d s : ℕ) : ℕ → List Term
  | 0 => [⟨1,0,1⟩]
  | n+1 =>
    let p := segment a d s n
    cut d (cross (⟨0,0,2*orbit a (s+n+1)⟩::p) p ++ [⟨0,1,1⟩])

theorem segment_model (a : ℂ) (d s n : ℕ) : Model a d s n (segment a d s n) := by
  have one : scalar 1 = 1 := rfl
  induction n with
  | zero =>
    intro x y _ _
    simp [read,segment,run,item,one,Agree]
  | succ n ih =>
    intro x y hx hy
    refine (cut_read d hx hy _).trans ?_
    rw [read_append,read_cross,read_cons,run]
    have p := ih x y hx hy
    have h : read x y [⟨0,1,1⟩] = y := by simp [read,item,one]
    rw [h]
    simp only [item,pow_zero,mul_one]
    exact (((Agree.refl _).add p).mul p).add (.refl _)

theorem Model.join {a : ℂ} {s j k : ℕ} {p q : List Term}
    (left : Model a d s j p) (right : Model a d (s+j) k q) :
    Model a d s (j+k) (substitute d p q) := by
  intro x y hx hy
  have l := left x y hx hy
  have h := l.zero (run_zero a s j hx hy)
  rw [run_add]
  exact (read_substitute d hx hy p q).trans
    ((right _ _ h hy).trans (run_agree a (s+j) k l y))

/-- Parentheses may vary between groups. Order and abutting scalar
indices may not. No associativity of floating-point merge is used. -/
inductive Pieces (a : ℂ) (d : ℕ) : ℕ → ℕ → List Term → Prop where
  | worker (s n : ℕ) : Pieces a d s n (segment a d s n)
  | join {s j k : ℕ} {p q : List Term}
      (left : Pieces a d s j p) (right : Pieces a d (s+j) k q) :
      Pieces a d s (j+k) (substitute d p q)

theorem Pieces.model {a : ℂ} {s n : ℕ} {p : List Term} (w : Pieces a d s n p) :
    Model a d s n p := by
  induction w with
  | worker s n => exact segment_model _ _ _ _
  | join _ _ l r => exact l.join r

theorem original (a : ℂ) (x y : Series) (n : ℕ) :
    read x y (terms a n) = run a 0 (x+y) y n := by
  have one : scalar 1 = 1 := rfl
  induction n with
  | zero => simp [terms,read,item,one,run]
  | succ n ih =>
    rw [terms,read_append,read_cross,read_cons,ih,run]
    have h : read x y [⟨0,1,1⟩] = y := by simp [read,item,one]
    simp only [h,item,pow_zero,mul_one,zero_add]

def critical (d : ℕ) (p : List Term) := substitute d [⟨1,0,1⟩,⟨0,1,1⟩] p

theorem regroup {a : ℂ} {n : ℕ} {p : List Term} (w : Pieces a d 0 n p)
    (hx : X ∣ x) (hy : X ∣ y) :
    Agree d (read x y (critical d p)) (read x y (terms a n)) := by
  have one : scalar 1 = 1 := rfl
  unfold critical
  refine (read_substitute d hx hy _ _).trans ?_
  rw [show read x y [⟨1,0,1⟩,⟨0,1,1⟩] = x+y by simp [read,item,one],original]
  exact w.model _ _ (dvd_add hx hy) hy

/-- Erase the bookkeeping variable after reading the retained diagonals. -/
def project (d : ℕ) (f : Series) := ∑ i ∈ Finset.range (d+1), f.coeff i

theorem projection (d : ℕ) (t b : Jet) (p : List Term) :
    project d (read (C t * X) (C b * X) p) = val t b (cut d p) := by
  induction p with
  | nil => simp [project,read,cut,val]
  | cons m p ih =>
    have head : item (C t * X) (C b * X) m = C (m.eval t b) * X^m.degree := by
      simp only [item,Term.eval,Term.degree,map_mul,map_pow,mul_pow,pow_add]
      ring
    rw [read_cons,head]
    unfold project at ih ⊢
    simp only [coeff_add,coeff_C_mul_X_pow,Finset.sum_add_distrib,Finset.sum_ite_eq',
      Finset.mem_range,Nat.lt_succ_iff,ih]
    by_cases keep : m.degree ≤ d <;> simp [cut,val,keep]

theorem Agree.project_eq {k : ℕ} (h : Agree d x y) (hk : k ≤ d) :
    project k x = project k y := by
  refine Finset.sum_congr rfl fun i hi => ?_
  have g := X_pow_dvd_iff.mp h i (by simp at hi; omega)
  rwa [coeff_sub,sub_eq_zero] at g

/-- A prefix snapshot can use *any* smaller cutoff. Specializing b=0
covers the entrance-only triangle. -/
theorem same_train {a : ℂ} {n k : ℕ} {p : List Term} (w : Pieces a d 0 n p)
    (hk : k ≤ d) (t b : Jet) :
    val t b (cut k (critical d p)) = val t b (train a k n) := by
  have h := regroup w (dvd_mul_left X (C t)) (dvd_mul_left X (C b))
  simpa only [projection,train_eq] using h.project_eq hk

open NewtonHierarchicalPath

/-- A saved fit includes the critical input t + b exactly once. All
ordinary pieces to the right start with an entrance alone. Keeping this
invariant explicit also permits an already extended fit to seed another. -/
def Checkpoint (a : ℂ) (d n : ℕ) (p : List Term) : Prop :=
  ∀ x y : Series, X ∣ x → X ∣ y → Agree d (read x y p) (run a 0 (x+y) y n)

variable {a : ℂ} {D n j : ℕ} {p q : List Term}

theorem checkpoint (w : Pieces a d 0 n p) : Checkpoint a d n (critical d p) := by
  intro x y hx hy
  rw [← original]
  exact regroup w hx hy

/-- Restore an arbitrary earlier checkpoint at equal or lower degree.
The right piece must start at n with the same base parameter. Its first
factor is 2·Z_(n+1). The old bound on the omitted tail is not reused. -/
theorem Checkpoint.extend (saved : Checkpoint a D n p) (smaller : d ≤ D)
    (suffix : Pieces a d n j q) :
    Checkpoint a d (n+j) (substitute d (cut d p) q) := by
  intro x y hx hy
  have old : Agree d (read x y p) (run a 0 (x+y) y n) :=
    (pow_dvd_pow X (Nat.succ_le_succ smaller)).trans (saved _ _ hx hy)
  have h := (cut_read d hx hy p).trans old
  have aligned := h.zero (run_zero a 0 n (dvd_add hx hy) hy)
  rw [run_add,Nat.zero_add]
  exact (read_substitute d hx hy _ _).trans
    ((suffix.model _ _ aligned hy).trans (run_agree a n j h y))

theorem Checkpoint.same (w : Checkpoint a d n p) {k : ℕ} (hk : k ≤ d) (t b : Jet) :
    val t b (cut k p) = val t b (train a k n) := by
  have h := w _ _ (dvd_mul_left X (C t)) (dvd_mul_left X (C b))
  rw [← original] at h
  simpa only [projection,train_eq] using h.project_eq hk

/-- A valid extension can be consumed in either evaluation mode. The
current level supplies the constant, the domain and the analytic tail.
The stored coefficient disks and recopy rounding are charged in arithmetic. -/
def Checkpoint.trained {c : ℂ} {n k : ℕ} {p : List Term} {r R ρ : ℝ} {U : ℕ → ℝ}
    {start out : Jet} {e arithmetic f : Radii}
    (w : Checkpoint a d n p) (hk : k ≤ d) (domain : Domain a c n r R U)
    (nonnegative : 0 ≤ ρ) (small : ρ ≤ 1)
    (fits : ∀ t : Jet, e.Holds start t → size r (t^2) ≤ R*ρ)
    (motion : size r (variableAt c-scalar a) ≤ R*ρ)
    (rounded : ∀ t : Jet, e.Holds start t → arithmetic.Holds out
      (scalar (orbit a (n+1)) + val (t^2) (variableAt c-scalar a) (cut k p)))
    (charged : (arithmetic.merge (split r (magnitude R U n * ρ^(k+1)))).Dom f) :
    Trained c start e n out f := by
  refine ⟨a,r,R,U,ρ,k,arithmetic,domain,nonnegative,small,fits,motion,?_,charged⟩
  intro t ht
  rw [← w.same hk]
  exact rounded t ht

def Checkpoint.entrance {c : ℂ} {n k : ℕ} {p : List Term} {r R ρ σ : ℝ} {U : ℕ → ℝ}
    {start out : Jet} {e arithmetic f : Radii}
    (w : Checkpoint c d n p) (hk : k ≤ d) (domain : Domain c c n r R U)
    (nonnegative : 0 ≤ ρ) (small : ρ ≤ 1) (parameter : 0 ≤ σ) (tiny : σ ≤ 1)
    (fits : ∀ t : Jet, e.Holds start t → size r (t^2) ≤ R*ρ)
    (motion : size r (variableAt c-scalar c) ≤ R*σ)
    (rounded : ∀ t : Jet, e.Holds start t → arithmetic.Holds out
      (exactJet c (n+1) + val (t^2) 0 (cut k p)))
    (charged : (arithmetic.merge ((split r (magnitude R U n * ρ^(k+1))).merge
      (NewtonHierarchicalAxes.derivatives r (magnitude R U n * ρ * σ)))).Dom f) :
    EntranceFit c start e n out f := by
  refine ⟨r,R,U,ρ,σ,k,arithmetic,domain,nonnegative,small,parameter,tiny,fits,motion,?_,charged⟩
  intro t ht
  rw [← w.same hk]
  exact rounded t ht


/-- The computed disks include scalar-tape error, digit rounding and
ordered joins. The analytic tail is charged *once*, separately, when
a retained polynomial is actually used by the hierarchical trajectory. -/
def trained {a c : ℂ} {n k : ℕ} {p : List Term} {r R ρ : ℝ} {U : ℕ → ℝ}
    {start out : Jet} {e arithmetic f : Radii}
    (w : Pieces a d 0 n p) (hk : k ≤ d) (domain : Domain a c n r R U)
    (nonnegative : 0 ≤ ρ) (small : ρ ≤ 1)
    (fits : ∀ t : Jet, e.Holds start t → size r (t^2) ≤ R*ρ)
    (motion : size r (variableAt c-scalar a) ≤ R*ρ)
    (rounded : ∀ t : Jet, e.Holds start t → arithmetic.Holds out
      (scalar (orbit a (n+1)) + val (t^2) (variableAt c-scalar a) (cut k (critical d p))))
    (charged : (arithmetic.merge (split r (magnitude R U n * ρ^(k+1)))).Dom f) :
    Trained c start e n out f := by
  exact (checkpoint w).trained hk domain nonnegative small fits motion rounded charged

def entrance {c : ℂ} {n k : ℕ} {p : List Term} {r R ρ σ : ℝ} {U : ℕ → ℝ}
    {start out : Jet} {e arithmetic f : Radii}
    (w : Pieces c d 0 n p) (hk : k ≤ d) (domain : Domain c c n r R U)
    (nonnegative : 0 ≤ ρ) (small : ρ ≤ 1) (parameter : 0 ≤ σ) (tiny : σ ≤ 1)
    (fits : ∀ t : Jet, e.Holds start t → size r (t^2) ≤ R*ρ)
    (motion : size r (variableAt c-scalar c) ≤ R*σ)
    (rounded : ∀ t : Jet, e.Holds start t → arithmetic.Holds out
      (exactJet c (n+1) + val (t^2) 0 (cut k (critical d p))))
    (charged : (arithmetic.merge ((split r (magnitude R U n * ρ^(k+1))).merge
      (NewtonHierarchicalAxes.derivatives r (magnitude R U n * ρ * σ)))).Dom f) :
    EntranceFit c start e n out f := by
  exact (checkpoint w).entrance hk domain nonnegative small parameter tiny fits motion rounded charged

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPieces
