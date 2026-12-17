module
public import FractalSharkProofs.ReferenceOrbit.LAv3FastTail
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! A two-word mantissa can cross a bin edge in either direction.
The normal head's exponent is exact for the head alone. Include the low
word before using the screen, and leave margin for the final comparison. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.PairScreen
open LAv2Handoff ScalarRebase FastTail
noncomputable section

/-- `exp` is the outer HDR exponent, `bin` the unbiased exponent of
the normal binary32 head. Both words are decoded before taking norms. -/
structure Component where
  exp : ℤ
  bin : ℤ
  head : ℝ
  tail : ℝ

def Component.decode (x : Component) : ℝ := (x.head + x.tail) * 2^x.exp
def Component.scale (x : Component) : ℤ := x.exp + x.bin
def Component.valid (x : Component) : Prop :=
  -(2^26) ≤ x.exp ∧ x.exp ≤ 3 ∧ -1 ≤ x.bin ∧ x.bin ≤ 0 ∧
  2^x.bin ≤ |x.head| ∧ |x.head| < 2 * 2^x.bin ∧ |x.tail| ≤ 1/2^20

theorem component (x : Component) (h : x.valid) :
    999/1000 * 2^x.scale ≤ |x.decode| ∧ |x.decode| ≤ 2001/1000 * 2^x.scale := by
  obtain ⟨_,_,lo,_,hl,hh,ht⟩ := h
  have base : (1:ℝ)/2 ≤ 2^x.bin :=
    le_trans (by norm_num : (1:ℝ)/2 ≤ 2^(-1:ℤ)) (zpow_le_zpow_right₀ (by norm_num) lo)
  have back := abs_add_le (x.head+x.tail) (-x.tail)
  rw [add_neg_cancel_right, abs_neg] at back
  rw [Component.decode, Component.scale, zpow_add₀ (by norm_num : (2:ℝ) ≠ 0),
      abs_mul, abs_of_pos (show (0:ℝ) < 2^x.exp by positivity), mul_comm ((2:ℝ)^x.exp),
      ← mul_assoc, ← mul_assoc]
  constructor
  · apply mul_le_mul_of_nonneg_right _ (by positivity)
    linarith only [base,ht,hl,back]
  · apply mul_le_mul_of_nonneg_right _ (by positivity)
    linarith only [base,ht,hh,abs_add_le x.head x.tail]

def combine (x y : Component) : ℂ := ⟨x.decode,y.decode⟩

theorem box (x y : Component) (hx : x.valid) (hy : y.valid) :
    let u := (2:ℝ)^max x.scale y.scale
    999/1000 * u ≤ chebyshev (combine x y) ∧ chebyshev (combine x y) ≤ 2001/1000 * u := by
  have a := component x hx
  have b := component y hy
  change _ ≤ max |x.decode| |y.decode| ∧ max |x.decode| |y.decode| ≤ _
  constructor
  · rcases le_total x.scale y.scale with h|h
    · rw [max_eq_right h]; exact b.1.trans (le_max_right ..)
    · rw [max_eq_left h]; exact a.1.trans (le_max_left ..)
  · exact max_le (a.2.trans (mul_le_mul_of_nonneg_left
      (zpow_le_zpow_right₀ (by norm_num) (le_max_left _ _)) (by norm_num)))
      (b.2.trans (mul_le_mul_of_nonneg_left
        (zpow_le_zpow_right₀ (by norm_num) (le_max_right _ _)) (by norm_num)))

structure Pass (z d : ℂ) (e : ℤ) : Prop where
  hi : e ≤ 2
  fields : ∃ x y a b : Component, x.valid ∧ y.valid ∧ a.valid ∧ b.valid ∧
    a.bin = 0 ∧ b.bin = 0 ∧ e = max x.scale y.scale ∧ max a.exp b.exp + 3 ≤ e ∧
    z = combine x y ∧ d = combine a b

theorem window {z d : ℂ} {e : ℤ} (h : Pass z d e) :
    let u := (2:ℝ)^e
    0 < u ∧ u ≤ 4 ∧ 999/1000*u ≤ chebyshev z ∧
    chebyshev z ≤ 2001/1000*u ∧ chebyshev d ≤ 251/1000*u := by
  obtain ⟨top,x,y,a,b,hx,hy,ha,hb,ba,bb,rfl,gap,rfl,rfl⟩ := h
  obtain ⟨l,r⟩ := box x y hx hy
  have delta := (box a b ha hb).2
  simp only [Component.scale,ba,bb,add_zero] at delta
  have scale := zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2) gap
  rw [zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), show (2:ℝ)^(3:ℤ) = 8 by norm_num] at scale
  refine ⟨by positivity, (zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2) top).trans
    (by norm_num),l,r,?_⟩
  linarith only [scale,delta,show (0:ℝ) < 2^max a.exp b.exp by positivity]


/-- Local budgets on the computed products and their final sum. Allow
an absolute unit of scale u² when cancellation makes the result tiny.
The bound is applied only to the four inputs in the current decision. -/
structure Products (z : ℂ) (v u : ℝ) : Prop where
  parts : ∃ p q : ℝ,
    |p-z.re^2| ≤ (z.re^2+u^2)/1024 ∧ |q-z.im^2| ≤ (z.im^2+u^2)/1024 ∧
    |v-(p+q)| ≤ (|p|+|q|+u^2)/1024

theorem norm_local {z : ℂ} {v u : ℝ} (parts : Products z v u)
    (bound : chebyshev z ≤ 3*u) : |v-Complex.normSq z| ≤ u^2/16 := by
  obtain ⟨p,q,hp,hq,hv⟩ := parts.parts
  have one {x t : ℝ} (h : |x| ≤ 3*u) (op : |t-x^2| ≤ (x^2+u^2)/1024) :
      |t-x^2| ≤ 10*u^2/1024 ∧ |t| ≤ 10*u^2 := by
    have small := pow_le_pow_left₀ (abs_nonneg x) h 2
    rw [sq_abs] at small
    have diff : |t-x^2| ≤ 10*u^2/1024 := by nlinarith only [small,op]
    refine ⟨diff,abs_le.mpr ?_⟩
    obtain ⟨a,b⟩ := abs_le.mp diff
    constructor <;> nlinarith only [a,b,small,sq_nonneg x,sq_nonneg u]
  obtain ⟨real,imag⟩ := max_le_iff.mp bound
  obtain ⟨pe,px⟩ := one real hp
  obtain ⟨qe,qy⟩ := one imag hq
  have triangle' := abs_add_le (v-(p+q)) (p-z.re^2+(q-z.im^2))
  rw [show v-(p+q)+(p-z.re^2+(q-z.im^2)) = v-Complex.normSq z by
    rw [Complex.normSq_apply]; ring] at triangle'
  linarith only [triangle',abs_add_le (p-z.re^2) (q-z.im^2),pe,qe,px,qy,hv,sq_nonneg u]

theorem local_budget {a : Arithmetic} {z d : ℂ} {e : ℤ} (pass : Pass z d e)
    (add : chebyshev (a.reconstruct z d - (z+d)) ≤
      (chebyshev z + chebyshev d + 2^e)/1024)
    (hx : Products (a.reconstruct z d) (a.normSq (a.reconstruct z d)) (2^e))
    (hd : Products d (a.normSq d) (2^e)) : Accuracy a z d (2^e) := by
  obtain ⟨pos,_,_,hi,small⟩ := window pass
  let x := a.reconstruct z d
  have t := triangle (z+d) (x-(z+d))
  rw [add_sub_cancel] at t
  refine ⟨?_,norm_local hx ?_,norm_local hd ?_⟩
  · linarith only [pos,hi,small,add]
  · linarith only [pos,hi,small,add,t,triangle z d]
  · linarith only [pos,small]

/-- Tolerances refer only to the operations the native code would perform
on these four stored pairs. No accuracy of the incoming orbit is assumed. -/
theorem margins {a : Arithmetic} {z d : ℂ} {e : ℤ}
    (pass : Pass z d e) (ok : Accuracy a z d (2^e)) :
    a.normSq (a.reconstruct z d) ≤ 192 ∧
    3 * a.normSq d < 2 * a.normSq (a.reconstruct z d) ∧
    0 < a.normSq (a.reconstruct z d) := by
  let u := (2:ℝ)^e
  let x := a.reconstruct z d
  let err := x-(z+d)
  obtain ⟨hp,hu,hlo,hhi,hd⟩ := window pass
  have he : chebyshev err ≤ u/8 := ok.add
  have neg (v : ℂ) : chebyshev (-v) = chebyshev v := by simp [chebyshev]
  have h₁ := triangle x (-d)
  have h₂ := triangle (x + -d) (-err)
  rw [neg] at h₁
  rw [show x + -d + -err = z by unfold err; ring,neg] at h₂
  have h₃ := triangle (z+d) err
  rw [show z+d+err = x by unfold err; ring] at h₃
  have low : 623*u/1000 ≤ chebyshev x := by linarith only [h₁,h₂,he,hd,hlo]
  have high : chebyshev x ≤ 2377*u/1000 := by linarith only [h₃,he,hd,hhi,triangle z d]
  have hn (y : ℂ) : 0 ≤ chebyshev y := (abs_nonneg _).trans (le_max_left _ _)
  have hl := (pow_le_pow_left₀ (by positivity) low 2).trans (square x).1
  have hh := (square x).2.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (hn _) high 2) (by norm_num))
  have hdd := (square d).2.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (hn _) hd 2) (by norm_num))
  obtain ⟨hxl,hxu⟩ := abs_le.mp ok.mag
  have hdu := (abs_le.mp ok.delta).2
  refine ⟨?_,?_,?_⟩
  · nlinarith only [hh,hxu,pow_le_pow_left₀ hp.le hu 2]
  · nlinarith only [hl,hxl,hdd,hdu,pow_pos hp 2]
  · nlinarith only [hl,hxl,pow_pos hp 2]

/-- The HDR comparison is lexicographic in the exponent, head and tail.
This proof uses a weaker predicate that also covers a tied head. -/
def Before (x y : Component) : Prop := x.exp < y.exp ∨ (x.exp = y.exp ∧ x.head ≤ y.head)

def Normal (x : Component) : Prop := 1 ≤ x.head ∧ x.head ≤ 2 ∧ |x.tail| ≤ 1/2^20

theorem ordered {x y : Component} (hx : Normal x) (hy : Normal y) (h : Before x y) :
    3*x.decode ≤ 4*y.decode := by
  obtain ⟨lx,ux,tx⟩ := hx
  obtain ⟨ly,uy,ty⟩ := hy
  have xt := (abs_le.mp tx).2
  have yt := (abs_le.mp ty).1
  unfold Component.decode
  rcases h with lt|⟨eq,head⟩
  · have gap := zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show x.exp+1 ≤ y.exp by omega)
    rw [zpow_add₀ (by norm_num : (2:ℝ) ≠ 0),zpow_one] at gap
    have first : 3*(x.head+x.tail) ≤ (4*(y.head+y.tail))*2 := by linarith only [ux,xt,ly,yt]
    have last : 0 ≤ 4*(y.head+y.tail) := by linarith only [ly,yt]
    rw [← mul_assoc, ← mul_assoc]
    apply (mul_le_mul_of_nonneg_right first (by positivity : 0 ≤ (2:ℝ)^x.exp)).trans
    rw [mul_assoc, mul_comm (2:ℝ)]
    exact mul_le_mul_of_nonneg_left gap last
  · rw [eq, ← mul_assoc, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right (by linarith only [head,ly,xt,yt]) (by positivity)

theorem decisions {a : Arithmetic} {z d : ℂ} {e : ℤ}
    (pass : Pass z d e) (ok : Accuracy a z d (2^e))
    (m n : Component) (hm : Normal m) (hn : Normal n)
    (mx : m.decode = a.normSq (a.reconstruct z d)) (nd : n.decode = a.normSq d) :
    m.exp < 8 ∧ ¬ Before m n := by
  obtain ⟨cap,ratio,pos⟩ := margins pass ok
  constructor
  · by_contra! atLeast
    have bound := zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2) atLeast
    rw [← mx,Component.decode] at cap
    have l : (99:ℝ)/100 ≤ m.head+m.tail := by
      linarith only [hm.1,(abs_le.mp hm.2.2).1]
    norm_num at bound
    linarith only [cap,mul_le_mul l bound (by norm_num) (by linarith only [l])]
  · intro h
    have order := ordered hm hn h
    rw [mx,nd] at order
    linarith only [order,ratio,pos]

variable {p : Prefix} {a : Arithmetic} {dc : ℂ}

structure Policy (p : Prefix) (a : Arithmetic) (dc : ℂ) where
  take : ScalarRebase.State p → Bool
  proof : ∀ s, take s = true →
    s.cursor.val+1 < p.last ∧ ∃ e : ℤ,
      Pass (p.sample s.cursor.succ) (nextDelta a dc s) e ∧
      Accuracy a (p.sample s.cursor.succ) (nextDelta a dc s) (2^e)

def loop (q : Policy p a dc) : ℕ → ScalarRebase.State p → Result p
  | 0,s => .limit s
  | n+1,s =>
    if h : q.take s = true then
      loop q n ⟨s.iteration+1, ⟨s.cursor.val+1,(q.proof s h).1⟩, nextDelta a dc s⟩
    else if 256 < a.normSq (evaluated a dc s) then .escape s (evaluated a dc s)
    else loop q n (commit a dc s)

/-- Includes an arbitrary handoff after AT and LA, a zero budget, the
last reference, a subsequent reset and escape on the next attempt. -/
theorem identical (q : Policy p a dc) (n : ℕ) (s : ScalarRebase.State p) :
    loop q n s = ScalarRebase.run a dc n s := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    rw [loop, ScalarRebase.run]
    split
    next h =>
      obtain ⟨live,e,test,ok⟩ := q.proof s h
      obtain ⟨cap,gap,pos⟩ := margins test ok
      have hn : ¬shouldRebase a dc s :=
        not_or_intro (not_lt.mpr (by unfold evaluated; linarith only [gap,pos])) live.ne
      have go : ¬a.normSq (evaluated a dc s) > 256 := by
        unfold evaluated
        linarith only [cap]
      rw [ite_eq_right go, ih, commit, dite_eq_right hn]
    next => simp only [ih]

end
end FractalSharkProofs.ReferenceOrbit.LAv3.PairScreen
