module

public import FractalSharkProofs.ReferenceOrbit.LAv3Certificate
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open LAv2Handoff
noncomputable section

/-- Biased signed exponent. The two extreme words denote zero and failure.
A failed decode is never interpreted as zero. -/
abbrev Word := Fin 65536
def decode (w : Word) : Option ℝ :=
  if w.val = 65535 then none else
  if w.val = 0 then some 0 else some ((2:ℝ) ^ ((w.val : ℤ)-32768))

def Encodes (w : Word) (x : ℝ) :=
  (w.val = 0 ∧ x = 0) ∨ (0 < w.val ∧ w.val < 65535 ∧
    let y := (2:ℝ)^((w.val : ℤ)-32768)
    y/2 < x ∧ x ≤ y)

theorem decode_sound {w : Word} {x : ℝ} (h : Encodes w x) :
    ∃ y, decode w = some y ∧ x ≤ y ∧ (x = 0 ∧ y = 0 ∨ y < 2*x) := by
  rcases h with ⟨hw,rfl⟩ | ⟨hl,hu,ha,hb⟩
  · exact ⟨0,by simp [decode,hw], le_rfl,Or.inl ⟨rfl,rfl⟩⟩
  · exact ⟨_,by simp [decode,ne_of_lt hu,ne_of_gt hl],hb,Or.inr (by linarith)⟩

theorem disabled : decode 65535 = none := by simp [decode]

abbrev Packed := Fin 2 → Fin 4 → Word

theorem storage : 2 * 4 * 16 = 2 * 8 * 8 ∧ 44 + 2 * 4 * 16 / 8 = 60 := by decide

structure Codes (f : Form) (w : Fin 4 → Word) : Prop where
  fixed : Encodes (w 0) f.f
  gain : Encodes (w 1) f.g
  prepared : Encodes (w 2) f.u
  offset : Encodes (w 3) f.v

def unpack (w : Fin 4 → Word) : Option Form := do
  return ⟨← decode (w 0), ← decode (w 1), ← decode (w 2), ← decode (w 3)⟩

theorem encoded_le {f : Form} {w : Fin 4 → Word} {x : ℝ} (hx : 0 ≤ x)
    (p q : ℝ) (h : Codes f w) :
    ∃ t, unpack w = some t ∧ f.eval x p q ≤ t.eval x p q := by
  obtain ⟨a,ha,fa,_⟩ := decode_sound h.fixed
  obtain ⟨b,hb,fb,_⟩ := decode_sound h.gain
  obtain ⟨c,hc,fc,_⟩ := decode_sound h.prepared
  obtain ⟨d,hd,fd,_⟩ := decode_sound h.offset
  refine ⟨⟨a,b,c,d⟩, by simp [unpack,ha,hb,hc,hd], ?_⟩
  unfold Form.eval
  gcongr

/-- Abstract cost after forming the two shared squared magnitudes.
Each form consumes three shifts and three additions. -/
def terms (w : Form) (x pp qq : ℝ) : List ℝ := [w.f,w.g*x,w.u*pp,w.v*qq]
theorem cost (w t : Form) (x p q : ℝ) :
    (terms w x (p^2) (q^2)).sum = w.eval x p q ∧
    (terms w x (p^2) (q^2)).length + (terms t x (p^2) (q^2)).length = 8 := by
  simp [terms,Form.eval,add_assoc]

end
end FractalSharkProofs.ReferenceOrbit.LAv3
