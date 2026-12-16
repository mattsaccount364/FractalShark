module

public import FractalSharkProofs.ReferenceOrbit.LAv3Viewport
public import FractalSharkProofs.ReferenceOrbit.LAv3Auto
import Mathlib.Tactic.Ring

/-! Geometry crossover for saved View 14. The decoder covers just the
Windows location header. No assumptions about orbit decompression enter
the independent return calculation. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.SavedGrid

def word (bytes : ByteArray) (pos width : Nat) (little : Bool) : IO Nat := do
  if pos+width > bytes.size then throw (IO.userError "short location")
  let mut n := 0
  for j in [:width] do
    let i := if little then pos+width-1-j else pos+j
    n := (n <<< 8)+bytes[i]!.toNat
  return n

def signed (n w : Nat) : Int :=
  if n < 2^(w-1) then (n : Int) else (n:Int) - 2^w

-- MPIR raw integers have a signed big-endian byte length. The
-- preceding mpf limb exponent in this Windows file is little-endian.
def mpf (bytes : ByteArray) (atByte : Nat) : IO (ℚ × Nat) := do
  let e := signed (← word bytes atByte 4 true) 32
  let n := signed (← word bytes (atByte+4) 4 false) 32
  if n.natAbs > 2097152 || e.natAbs > 262144 then throw (IO.userError "MPIR limits")
  let m := Int.ofNat (← word bytes (atByte+8) n.natAbs false)
  let limbs := (n.natAbs+7)/8
  let value : ℚ := (if n < 0 then -m else m) * (2:ℚ)^(64*(e-(limbs:Int)))
  return (value,atByte+8+n.natAbs)

def read (path : System.FilePath) (double : Bool) : IO (Viewport.Box × Int × Nat) := do
  let bytes ← IO.FS.readBinFile path
  let magic ← word bytes 0 8 true
  if magic != (if double then 0x000a0d56504d49ff else 0x536861726b733a29) then
    throw (IO.userError "Imagina/Sharks signature")
  let start ← word bytes 16 8 true
  let ref ← word bytes 24 8 true
  let mant ← word bytes start 8 true
  let e := signed (← word bytes (start+8) 8 true) 64
  let n ← word bytes (start+16) 8 true
  if mant >>> 52 != 1023 || e.natAbs > 16777216 || n > Auto.limit64 then
    throw (IO.userError "expected a supported positive normalized radius and limit")
  let x : Nat := 2^52 + mant%2^52
  let r : ℚ := (x:ℚ)*2^(e-52)
  let (cx,p) ← mpf bytes (start+24)
  let (cy,endPos) ← mpf bytes p
  if endPos != ref || ref ≥ bytes.size || (Auto.reciprocal true true r).isNone then
    throw (IO.userError "reference offset or reciprocal")
  return (⟨cx,cy,r⟩,e,n)

-- Four combinations of center and radius. The two changes add
-- *exactly* before any finite-precision conversion or orbit dynamics.
def cross (a b : Viewport.Box) : Viewport.Box := ⟨a.x,a.y,b.radius⟩

theorem additive (a b : Viewport.Box) (u v : ℚ) :
    let point := fun x => Viewport.location x u v
    (point a).1 + (point b).1 = (point (cross a b)).1 + (point (cross b a)).1 ∧
    (point a).2 + (point b).2 = (point (cross a b)).2 + (point (cross b a)).2 := by
  simp only [Viewport.location,Viewport.axis,cross]
  constructor <;> ring

-- Equal file colors do not prove equal counts. Distinct colors force
-- different counts under a common deterministic palette and AA1.
theorem distinct {Color : Type} (paint : ℕ → Color) {x y : ℕ}
    (different : paint x ≠ paint y) : x ≠ y :=
  fun h => different (congrArg paint h)

-- If one coordinate alone changes the width of a binary bin,
-- independent comparisons cannot be interpreted as a linear signal.
theorem interaction {α : Type} (f : Viewport.Box → α) (a b : Viewport.Box)
    (sameCenter : f (cross a b) = f a) (sameRadius : f (cross b a) = f a)
    (different : f a ≠ f b) :
    f (cross a b) ≠ f b ∧ f (cross b a) ≠ f b := by
  rw [sameCenter,sameRadius]
  exact ⟨different,different⟩

-- Observed RGB16 equivalence classes on the three distinct 256-square
-- captures. File-center-only and file-radius-only both match the preset.
-- Keep these witnesses separate from all candidate policies and prices.
def presetOnly : List (ℕ × ℕ) := [(144,97),(86,133),(123,157)]
def bothOnly : List (ℕ × ℕ) := [(82,133),(138,158),(123,159)]
def third : List (ℕ × ℕ) :=
  [(154,149),(139,96),(124,98),(112,103),(113,103),(150,105),(152,110),(103,121),
   (97,131),(82,140),(105,146),(109,146),(156,147),(86,152),(127,161)]
def panel := third ++ presetOnly ++ bothOnly

theorem corpus : panel.length = 21 ∧ panel.Nodup ∧ third.length + bothOnly.length = 18 ∧
    third.length + presetOnly.length = 18 ∧ ∀ z ∈ panel, z.1 < 256 ∧ z.2 < 256 := by
  decide +kernel

end FractalSharkProofs.ReferenceOrbit.LAv3.SavedGrid
