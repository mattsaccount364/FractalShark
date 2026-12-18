module

public import FractalSharkProofs.ReferenceOrbit.LAv3PairScreen
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Operation-level error budgets for the HDR pair shortcut in LAv3Step.
All operands in one relation are expressed in the same decoded units.
The trace is a specification of the native compensated operations, not
an assumption of a correctly rounded 48-bit add or multiply. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.PairOps
open LAv2Handoff ScalarRebase FastTail PairScreen
noncomputable section

-- The absolute term covers finite subnormal/flush and input effects.
-- It is a premise, not a promise about all possible CUDA instructions.
-- The unit is u for reconstruction and u² for a squared norm.
def Round (unit exactValue result : ℝ) : Prop :=
  |exactValue| ≤ 128*unit ∧
  |result-exactValue| ≤ |exactValue|/2^23 + unit/2^16

def δ (unit : ℝ) := unit / 32768

theorem one {u x y : ℝ} (r : Round u x y) : |y-x| ≤ δ u := by
  unfold δ
  linarith only [r.1,r.2]

-- Renorm(a,b) returns the rounded head h and a recomputed low part.
-- h cancels algebraically. Only the two residual roundings remain.
def Renorm (u a b out : ℝ) : Prop :=
  ∃ h t l, Round u (a-h) t ∧ Round u (t+b) l ∧ out = h+l

theorem renorm {u a b out : ℝ} (h : Renorm u a b out) :
    |out-(a+b)| ≤ 2*δ u := by
  obtain ⟨head,t,l,rt,rl,rfl⟩ := h
  rw [abs_le]
  constructor <;> linarith only [abs_le.mp (one rt),abs_le.mp (one rl)]

-- TwoSum uses d = fl(h-a), then v = fl(h-d). The exact errors of
-- h and d drop out when reconstructing the two residuals.
def TwoSum (unit a b h l : ℝ) : Prop :=
  ∃ d v r w, Round unit (h-d) v ∧ Round unit (b-d) r ∧
    Round unit (a-v) w ∧ Round unit (r+w) l

theorem twoSum {u a b h l : ℝ} (r : TwoSum u a b h l) :
    |h+l-(a+b)| ≤ 4*δ u := by
  obtain ⟨d,v,t,w,rv,rt,rw,rl⟩ := r
  rw [abs_le]
  constructor <;> linarith only [abs_le.mp (one rv),abs_le.mp (one rt),
    abs_le.mp (one rw),abs_le.mp (one rl)]

-- DoubleFloat.mul, including the low-low term. HDRFloat::square
-- calls that product with equal arguments. The cross products are
-- separate fused operations and the rounded high product is subtracted.
def Multiply (u x y out : ℝ) : Prop :=
  ∃ a b c d h r s t v : ℝ, x = a+b ∧ y = c+d ∧
    Round u (a*c-h) r ∧ Round u (b*d+r) s ∧ Round u (a*d+s) t ∧
    Round u (b*c+t) v ∧ Renorm u h v out

theorem multiply {u x y out : ℝ} (h : Multiply u x y out) :
    |out-x*y| ≤ 6*δ u := by
  obtain ⟨a,b,c,d,w,r,s,t,v,rfl,rfl,hr,hs,ht,hv,lo⟩ := h
  rw [abs_le]
  constructor <;> linarith only [abs_le.mp (one hr),abs_le.mp (one hs),
    abs_le.mp (one ht),abs_le.mp (one hv),abs_le.mp (renorm lo)]

-- The final two renormalizations differ: the first returns a head
-- and low word which are split again before adding the last residual.
def Add (u x y out : ℝ) : Prop :=
  ∃ a b c d h l i j t v w k : ℝ, x = a+b ∧ y = c+d ∧
    TwoSum u a c h l ∧ TwoSum u b d i j ∧ Round u (l+i) t ∧
    Renorm u h t (v+w) ∧ Round u (w+j) k ∧ Renorm u v k out

theorem add {u x y out : ℝ} (r : Add u x y out) :
    |out-(x+y)| ≤ 14*δ u := by
  obtain ⟨a,b,c,d,h,l,i,j,t,v,w,k,rfl,rfl,hh,hl,rt,rv,rk,ro⟩ := r
  rw [abs_le]
  constructor <;> linarith only [abs_le.mp (twoSum hh),abs_le.mp (twoSum hl),
    abs_le.mp (one rt),abs_le.mp (renorm rv),abs_le.mp (one rk),abs_le.mp (renorm ro)]

-- Below the alignment cutoff, multiplication by an exact power of two
-- is multiplication by one in decoded units. Beyond it, the discarded
-- term is bounded separately instead of treating it as an exact zero.
def Combine (u x y out : ℝ) : Prop :=
  (∃ a, Multiply u x 1 a ∧ Add u a y out) ∨
  (∃ b, Multiply u y 1 b ∧ Add u x b out) ∨
  (|x| ≤ δ u ∧ out = y) ∨ (|y| ≤ δ u ∧ out = x)

theorem discarded {x : Component} {e : ℤ} (h : x.valid) (gap : x.exp+120 ≤ e+1) :
    |x.decode| ≤ δ (2^e) := by
  have scale : x.scale + 17 ≤ e := by
    unfold Component.scale
    have := h.2.2.2.1
    omega
  have pow := zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2) scale
  rw [zpow_add₀ (by norm_num : (2:ℝ) ≠ 0),show (2:ℝ)^(17:ℤ) = 131072 by norm_num] at pow
  unfold δ
  linarith only [pow, (component x h).2,show (0:ℝ) < 2^x.scale by positivity]

theorem combine {u x y out : ℝ} (pos : 0 ≤ u) (h : Combine u x y out) :
    |out-(x+y)| ≤ 20*δ u := by
  have nonneg : 0 ≤ δ u := by unfold δ; positivity
  rcases h with ⟨v,m,r⟩ | ⟨v,m,r⟩ | ⟨small,rfl⟩ | ⟨small,rfl⟩
  · rw [abs_le]
    constructor <;> linarith only [abs_le.mp (multiply m),abs_le.mp (add r)]
  · rw [abs_le]
    constructor <;> linarith only [abs_le.mp (multiply m),abs_le.mp (add r)]
  · rw [abs_le]
    constructor <;> linarith only [nonneg,abs_le.mp small]
  · rw [abs_le]
    constructor <;> linarith only [nonneg,abs_le.mp small]

-- Head normalization is a power-of-two field change. Charge one more
-- residual for the rescaled tail, including a rounded-to-zero tail.
def Norm (u : ℝ) (z : ℂ) (v : ℝ) : Prop :=
  ∃ p q t, Multiply (u^2) z.re z.re p ∧ Multiply (u^2) z.im z.im q ∧
    Combine (u^2) p q t ∧ |v-t| ≤ δ (u^2)

theorem products {z : ℂ} {v u : ℝ} (h : Norm u z v) : Products z v u := by
  obtain ⟨p,q,t,hp,hq,ht,scale⟩ := h
  have combineBound := combine (sq_nonneg u) ht
  have realBound := multiply hp
  have imagBound := multiply hq
  unfold δ at *
  refine ⟨p,q,?_,?_,?_⟩
  · rw [sq z.re]
    linarith only [realBound,sq_nonneg u,sq_nonneg z.re]
  · rw [sq z.im]
    linarith only [imagBound,sq_nonneg u,sq_nonneg z.im]
  · rw [abs_le]
    constructor <;> linarith only [abs_le.mp combineBound,abs_le.mp scale,sq_nonneg u,
      abs_nonneg p,abs_nonneg q]

structure Trace (a : Arithmetic) (z d : ℂ) (u : ℝ) : Prop where
  re : Combine u z.re d.re (a.reconstruct z d).re
  im : Combine u z.im d.im (a.reconstruct z d).im
  full : Norm u (a.reconstruct z d) (a.normSq (a.reconstruct z d))
  delta : Norm u d (a.normSq d)

theorem budget {a : Arithmetic} {z d : ℂ} {e : ℤ} (pass : Pass z d e)
    (t : Trace a z d (2^e)) : Accuracy a z d (2^e) := by
  refine local_budget pass ?_ (products t.full) (products t.delta)
  have pos := (window pass).1
  have bound := max_le (combine pos.le t.re) (combine pos.le t.im)
  have nonneg (x : ℂ) : 0 ≤ chebyshev x := (abs_nonneg _).trans (le_max_left _ _)
  change max _ _ ≤ _
  rw [Complex.sub_re,Complex.sub_im,Complex.add_re,Complex.add_im]
  unfold δ at bound
  linarith only [bound,pos,nonneg z,nonneg d]

theorem decisions {a : Arithmetic} {z d : ℂ} {e : ℤ} (pass : Pass z d e)
    (t : Trace a z d (2^e)) (m n : Component) (hm : Normal m) (hn : Normal n)
    (mx : m.decode = a.normSq (a.reconstruct z d)) (nd : n.decode = a.normSq d) :
    m.exp < 8 ∧ ¬ Before m n := PairScreen.decisions pass (budget pass t) m n hm hn mx nd

variable {p : Prefix} {a : Arithmetic} {dc : ℂ}

structure Guard (p : Prefix) (a : Arithmetic) (dc : ℂ) where
  take : ScalarRebase.State p → Bool
  proof : ∀ s, take s = true →
    s.cursor.val+1 < p.last ∧ ∃ e : ℤ, Pass (p.sample s.cursor.succ) (nextDelta a dc s) e ∧
      Trace a (p.sample s.cursor.succ) (nextDelta a dc s) (2^e)

def policy (g : Guard p a dc) : PairScreen.Policy p a dc :=
  ⟨g.take,fun s h => by
    obtain ⟨live,e,test,t⟩ := g.proof s h
    exact ⟨live,e,test,budget test t⟩⟩

theorem identical (g : Guard p a dc) (n : ℕ) (s : ScalarRebase.State p) :
    PairScreen.loop (policy g) n s = ScalarRebase.run a dc n s :=
  PairScreen.identical _ n s

end
end FractalSharkProofs.ReferenceOrbit.LAv3.PairOps
