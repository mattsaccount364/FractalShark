module

public import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveTransport
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! The two independent formal inputs of a trained return are the square
of the entrance jet and the moving parameter minus the fixed training
parameter. A list retains the monomials before like terms are collected.
It is only a denotational model. The runtime streams a small triangle. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePolynomial
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonAdaptiveTransport

structure Term where
  i : ℕ
  j : ℕ
  a : ℂ

def Term.degree (u : Term) := u.i+u.j
def Term.join (u v : Term) : Term := ⟨u.i+v.i, u.j+v.j, u.a*v.a⟩
def Term.eval (t b : Jet) (u : Term) : Jet := scalar u.a * t^u.i * b^u.j
def Term.mass (R : ℝ) (u : Term) : ℝ := ‖u.a‖ * R^u.degree

def val (t b : Jet) (p : List Term) : Jet := (p.map (Term.eval t b)).sum
def mass (R : ℝ) (p : List Term) : ℝ := (p.map (Term.mass R)).sum
def cut (d : ℕ) (p : List Term) := p.filter fun x => decide (x.degree ≤ d)
def cross (p q : List Term) := p.flatMap fun x => q.map (x.join ·)

variable {r R ρ M : ℝ} {t b : Jet} {p q : List Term}

theorem scalar_mul (x y : ℂ) : scalar (x*y) = scalar x * scalar y := by
  rw [mul_data]
  apply same <;> simp [scalar,times]

theorem scalar_add (x y : ℂ) : scalar (x+y) = scalar x + scalar y := by
  rw [add_data]
  apply same <;> simp [scalar,plus]

theorem Term.eval_join (u v : Term) :
    (u.join v).eval t b = u.eval t b * v.eval t b := by
  dsimp [Term.eval,Term.join]
  rw [scalar_mul,pow_add,pow_add]
  ring

theorem Term.degree_join (u v : Term) :
    (u.join v).degree = u.degree+v.degree := by
  simp only [degree,join]
  omega

theorem Term.mass_join (u v : Term) : (u.join v).mass R = u.mass R * v.mass R := by
  rw [Term.mass,Term.degree_join,pow_add]
  simp only [Term.mass,Term.join,norm_mul]
  ring

theorem Term.mass_pos (hR : 0 ≤ R) (u : Term) : 0 ≤ u.mass R := by
  unfold Term.mass
  positivity

theorem mass_pos (hR : 0 ≤ R) (p : List Term) : 0 ≤ mass R p := by
  induction p with
  | nil => simp [mass]
  | cons x p ih =>
    change 0 ≤ (List.map _ (_::_)).sum
    rw [List.map_cons,List.sum_cons]
    exact add_nonneg (x.mass_pos hR) ih

theorem val_cross (p q : List Term) :
    val t b (cross p q) = val t b p * val t b q := by
  induction p with
  | nil => simp [cross,val]
  | cons u p ih =>
    have row : val t b (q.map (u.join ·)) = u.eval t b * val t b q := by
      clear ih
      induction q with
      | nil => simp [val]
      | cons v q h =>
        simp only [val,List.map_cons,List.sum_cons,Term.eval_join,mul_add] at h ⊢
        rw [h]
    simp only [cross,List.flatMap_cons,val,List.map_cons,List.sum_cons,List.map_append,
               List.sum_append,add_mul] at row ih ⊢
    rw [row,ih]

theorem mass_cross (p q : List Term) :
    mass R (cross p q) = mass R p * mass R q := by
  induction p with
  | nil => simp [cross,mass]
  | cons u p ih =>
    have row : mass R (q.map (u.join ·)) = u.mass R * mass R q := by
      clear ih
      induction q with
      | nil => simp [mass]
      | cons v q h =>
        simp only [mass,List.map_cons,List.sum_cons,Term.mass_join,mul_add] at h ⊢
        rw [h]
    simp only [cross,List.flatMap_cons,mass,List.map_cons,List.sum_cons,List.map_append,
               List.sum_append,add_mul] at row ih ⊢
    rw [row,ih]

/-- A coefficient lost above the diagonal cannot contribute to any
later retained coefficient. The proof works at degree zero as well. -/
theorem cut_cross (d : ℕ) (p q : List Term) :
    cut d (cross (cut d p) (cut d q)) = cut d (cross p q) := by
  induction p with
  | nil => simp [cross,cut]
  | cons x p ih =>
    have row : cut d ((cut d q).map (x.join ·)) =
        cut d (q.map (x.join ·)) := by
      clear ih
      induction q with
      | nil => simp [cut]
      | cons y q h =>
        by_cases hy : y.degree ≤ d
        · simp only [cut,List.filter_cons,decide_eq_true_eq,hy,ite_true,
            List.map_cons] at h ⊢
          rw [h]
        · have large : ¬(x.join y).degree ≤ d := by rw [Term.degree_join]; omega
          simp [cut,hy,large] at h ⊢
          exact h
    by_cases hx : x.degree ≤ d
    · simp only [cut,List.filter_cons,decide_eq_true_eq,hx,ite_true,cross,
        List.flatMap_cons,List.filter_append] at row ih ⊢
      rw [row,ih]
    · have empty : cut d (q.map (x.join ·)) = [] := by
        clear ih row
        induction q with
        | nil => simp [cut]
        | cons y q h =>
          have large : ¬(x.join y).degree ≤ d := by rw [Term.degree_join]; omega
          simp [cut,large] at h ⊢
          exact h
      simp only [cut,List.filter_cons,decide_eq_true_eq,hx,ite_false,cross,List.flatMap_cons,
                 List.filter_append] at empty ih ⊢
      rw [empty,List.nil_append,ih]

theorem power (hr : 0 ≤ r) (x : Jet) (n : ℕ) : size r (x^n) ≤ (size r x)^n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ,pow_succ]
    exact (product hr _ _).trans (mul_le_mul_of_nonneg_right ih (nonneg hr _))

theorem monomial (hr : 0 ≤ r) (hR : 0 ≤ R) (hρ : 0 ≤ ρ)
    (ht : size r t ≤ R*ρ) (hb : size r b ≤ R*ρ) (u : Term) :
    size r (u.eval t b) ≤ u.mass R * ρ^u.degree := by
  have ht' := (power hr t u.i).trans (pow_le_pow_left₀ (nonneg hr t) ht u.i)
  have hb' := (power hr b u.j).trans (pow_le_pow_left₀ (nonneg hr b) hb u.j)
  refine (product hr _ _).trans ?_
  refine (mul_le_mul ((product hr _ _).trans
    (mul_le_mul_of_nonneg_left ht' (nonneg hr _))) hb' (nonneg hr _) ?_).trans_eq ?_
  · exact mul_nonneg (nonneg hr _) (by positivity)
  · simp only [on_scalar,Term.mass,Term.degree,pow_add,mul_pow]
    ring

theorem truncation (hr : 0 ≤ r) (hR : 0 ≤ R) (hρ : 0 ≤ ρ) (unit : ρ ≤ 1)
    (ht : size r t ≤ R*ρ) (hb : size r b ≤ R*ρ) (d : ℕ) (p : List Term) :
    size r (val t b p - val t b (cut d p)) ≤ mass R p * ρ^(d+1) := by
  induction p with
  | nil => simp [val,mass,cut]
  | cons x p ih =>
    rw [show val t b (x::p) = x.eval t b + val t b p by simp [val],
        show mass R (x::p) = x.mass R + mass R p by simp [mass],add_mul]
    by_cases keep : x.degree ≤ d
    · rw [show val t b (cut d (x::p)) = x.eval t b + val t b (cut d p) by
            simp [cut,keep,val], add_sub_add_left_eq_sub]
      exact ih.trans (le_add_of_nonneg_left (mul_nonneg (x.mass_pos hR) (by positivity)))
    · rw [show cut d (x::p) = cut d p by simp [cut,keep],add_sub_assoc]
      have small := pow_le_pow_of_le_one hρ unit (show d+1 ≤ x.degree by omega)
      exact (triangle hr _ _).trans (add_le_add
        ((monomial hr hR hρ ht hb x).trans (mul_le_mul_of_nonneg_left small (x.mass_pos hR))) ih)

/-- k counts the steps *after* the first critical square. -/
def terms (a : ℂ) : ℕ → List Term
  | 0 => [⟨1,0,1⟩,⟨0,1,1⟩]
  | k+1 => cross (⟨0,0,2*orbit a (k+1)⟩ :: terms a k) (terms a k) ++ [⟨0,1,1⟩]

/-- The streaming triangle discards degrees greater than d at *every*
iteration, including all mixed products below the cut. -/
def train (a : ℂ) (d : ℕ) : ℕ → List Term
  | 0 => cut d (terms a 0)
  | k+1 => cut d (cross (⟨0,0,2*orbit a (k+1)⟩ :: train a d k) (train a d k) ++ [⟨0,1,1⟩])

theorem train_eq (a : ℂ) (d k : ℕ) : train a d k = cut d (terms a k) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    let base : Term := ⟨0,0,2*orbit a (k+1)⟩
    have h := cut_cross d (base :: terms a k) (terms a k)
    rw [show cut d (base :: terms a k) = base :: cut d (terms a k) by
      simp [cut,base,Term.degree]] at h
    rw [train,ih,terms]
    unfold cut at h ⊢
    rw [List.filter_append,List.filter_append,h]

def magnitude (R : ℝ) (upper : ℕ → ℝ) : ℕ → ℝ
  | 0 => 2*R
  | k+1 => (2*upper (k+1)+magnitude R upper k)*magnitude R upper k+R

theorem mass_bound {a : ℂ} {upper : ℕ → ℝ} (hR : 0 ≤ R) (k : ℕ)
    (bound : ∀ j, 1 ≤ j → j ≤ k → ‖orbit a j‖ ≤ upper j) :
    mass R (terms a k) ≤ magnitude R upper k := by
  induction k with
  | zero => simp [terms,mass,Term.mass,Term.degree,magnitude,two_mul]
  | succ k ih =>
    have prev := ih fun j p l => bound j p (by omega)
    have hz := bound (k+1) (by omega) le_rfl
    have step := mass_pos hR (terms a k)
    have next := mul_le_mul
      (add_le_add (mul_le_mul_of_nonneg_left hz (by norm_num : (0:ℝ) ≤ 2)) prev)
      prev step (add_nonneg (mul_nonneg (by norm_num) ((norm_nonneg _).trans hz)) (step.trans prev))
    rw [terms, show ∀ u v, mass R (u++v) = mass R u + mass R v from by
      intros; simp [mass], mass_cross, magnitude]
    simpa [mass,Term.mass,Term.degree,norm_mul] using add_le_add_left next R

theorem identity (a c : ℂ) (t : Jet) (k : ℕ) :
    scalar (orbit a (k+1)) +
      val t (variableAt c - scalar a) (terms a k) = response c t k := by
  have first : scalar 1 = (1:Jet) := rfl
  induction k with
  | zero =>
    simp [terms,val,Term.eval,response,orbit,first]
    ring
  | succ k ih =>
    rw [terms, show ∀ u v, val t (variableAt c-scalar a) (u++v) =
        val t (variableAt c-scalar a) u + val t (variableAt c-scalar a) v from by
        intros; simp [val], val_cross,response,← ih,orbit]
    have double (z : ℂ) : scalar (2*z) = 2*scalar z := by
      rw [two_mul,scalar_add,two_mul]
    have sq (z : ℂ) : scalar (z^2) = scalar z^2 := by rw [pow_two,scalar_mul,pow_two]
    simp only [val,Term.eval,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,
      pow_zero,pow_one,mul_one,one_mul,first,add_zero,scalar_add,sq,double]
    ring

/-- The constant endpoint may have been obtained through earlier jumps.
The observed coefficient and evaluation error `E` also pays for the chosen
dyadic entrance and shift. No division by the near-zero return is used. -/
theorem skipped {a c : ℂ} {s k d : ℕ} {x : Jet} {E : ℝ}
    (hr : 0 < r) (hR : 0 ≤ R) (hρ : 0 ≤ ρ) (unit : ρ ≤ 1)
    (inlet : size r ((exactJet c s)^2) ≤ R*ρ)
    (move : size r (variableAt c-scalar a) ≤ R*ρ)
    (total : mass R (terms a k) ≤ M)
    (observed : size r (x - (scalar (orbit a (k+1)) +
        val ((exactJet c s)^2) (variableAt c-scalar a) (train a d k))) ≤ E) :
    (split r (E + M * ρ^(d+1))).Holds x (exactJet c (s+(k+1))) := by
  rw [train_eq] at observed
  apply unweight hr
  rw [← response_exact,← identity a c]
  refine (via hr.le _ _ _).trans (add_le_add observed ?_)
  rw [add_sub_add_left_eq_sub,symm r]
  exact (truncation hr.le hR hρ unit inlet move d _).trans
    (mul_le_mul_of_nonneg_right total (by positivity))

end
end FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePolynomial
