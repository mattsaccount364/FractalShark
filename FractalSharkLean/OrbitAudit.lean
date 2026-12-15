import FractalSharkProofs.ReferenceOrbit.GPU.Research.Attribution
import FractalSharkProofs.ReferenceOrbit.GPU.Research.Proposals

/-! Run with lake env lean --run OrbitAudit.lean render.txt or
    ... OrbitAudit.lean mpirNewton.txt gpuNewton.txt <accuracyBits> [--early].
    The native audit stores all MPIR limbs, including guard limbs. -/

open FractalSharkProofs.ReferenceOrbit
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open FractalSharkProofs.DirectPrecision.ReturnMap
open PrecisionEstimate (Parameter)
namespace Audit

local instance : Inhabited Parameter := ⟨⟨0,0⟩⟩

def readHex (s : String) : IO ℤ := do
  let neg := s.startsWith "-"
  let raw := if neg then (s.drop 1).toString else s
  if raw.isEmpty then throw (IO.userError "empty mantissa")
  let mut n : Nat := 0
  for c in raw.toSlice do
    let v := c.toNat
    let digit := if 48 ≤ v && v ≤ 57 then v-48 else if 97 ≤ v && v ≤ 102 then v-87 else 16
    if digit == 16 then throw (IO.userError "invalid hex")
    n := (n <<< 4) + digit
  return if neg then -(n:ℤ) else n

def readValue (e m : String) : IO ℚ := do
  let some k := e.toInt? | throw (IO.userError "invalid exponent")
  let x ← readHex m
  if x == 0 then return 0
  if k.natAbs > 64000000 then throw (IO.userError "unsupported exponent")
  return x * (2:ℚ)^k

structure Row where
  label : String
  i : Nat
  z : Parameter

def row (s : String) : IO Row := do
  let [label,i,a,x,b,y] := s.trimAscii.toString.splitOn " " | throw (IO.userError "expected a pair")
  let some k := i.toNat? | throw (IO.userError "index")
  return ⟨label,k,⟨← readValue a x,← readValue b y⟩⟩

def same (a b : Parameter) := a.x == b.x && a.y == b.y
def digit (p : ℕ) (x : ℚ) : ℚ :=
  if x = 0 then 0 else
  let s := (x.num.natAbs.log2 : ℤ) - x.den.log2 + 1 - p
  let u := (2:ℚ)^s
  (if x < 0 then -1 else 1) * ⌊|x|/u⌋ * u

-- All chopped inputs have dyadic denominators. Full output storage can
-- exceed the active window read by the next transform.
def chop (p : ℕ) (a : Parameter) : Parameter := ⟨digit p a.x,digit p a.y⟩
def exact (c z : Parameter) := add (mul z z) c
def scale (x : ℚ) : String :=
  if x == 0 then "zero" else
  let k := (x.num.natAbs.log2 : ℤ) - x.den.log2
  let l := if |x| < (2:ℚ)^k then k-1 else k
  let t : ℤ := ⌊x/(2:ℚ)^l * 1000000⌋
  s!"{t}e-6*2^{l}"

def describe (x : Parameter) := s!"({scale x.x},{scale x.y})"

def winner (a b : Parameter) (w : Attribution.Ball) :=
  if same a b then "tie" else if Attribution.closer a b w then "device"
  else if Attribution.closer b a w then "host" else "unresolved"

def render (file : String) : IO Unit := do
  let f ← IO.FS.Handle.mk file .read
  let ["render",s,a,n,"1"] := (← f.getLine).trimAscii.toString.splitOn " "
    | throw (IO.userError "need one full audit with MPIR and at most 512 storage limbs")
  let some storage := s.toNat? | throw (IO.userError "storage")
  let some active := a.toNat? | throw (IO.userError "active")
  let some limit := n.toNat? | throw (IO.userError "limit")
  let get := fun (label : String) (index : ℕ) => do
    let r ← row (← f.getLine)
    if r.label != label || r.i != index then throw (IO.userError s!"expected {label} {index}")
    pure r.z
  if active == 0 || storage < active || limit == 0 then throw (IO.userError "invalid dimensions")
  let p := 32*active
  let g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨32*storage+384⟩
  let h ← get "hostInput" 0
  let d ← get "gpuInput" 0
  let c := chop p d
  let mut host := #[h]
  for i in [:limit] do host := host.push (← get "host" (i+1))
  if !same h host[1]! then throw (IO.userError "host origin")
  let mut w := Attribution.advance g View.center Attribution.origin
  let mut x := d
  let mut y := h
  let mut first := if same h d then 0 else 1
  let mut bad := 0
  let mut deviceWins := 0
  let mut hostWins := 0
  let mut ties := 0
  let mut maxGap : ℚ := 0
  let mut maxIndex := 0
  let mut source := sub d h
  let mut gpu : Parameter := ⟨0,0⟩
  let mut cpu := gpu
  let mut shared := chop p d
  let mut unrounded := Attribution.origin
  let mut sameInput := Attribution.origin
  IO.println s!"activeBits={p} input.device={describe (sub c View.center)} input.host={describe (sub h View.center)}"
  for k in [:limit] do
    let i := k+1
    if i > 1 then
      let u ← get "device" i
      let v := host[i]!
      let pred := chop (32*storage) (exact c (chop p x))
      if !same u pred && bad == 0 then bad := i
      if first == 0 && !same u v then first := i
      let t := add x y
      source := g.quantize (add (mul t source) (sub c h))
      gpu := g.quantize (add (mul t gpu) (sub u (exact c x)))
      cpu := g.quantize (add (mul t cpu) (sub v (exact h y)))
      w := Attribution.advance g View.center w
      shared := chop p (exact c shared)
      x := u
      y := v
    unrounded := Attribution.advance g h unrounded
    sameInput := Attribution.advance g c sameInput
    let gap := Attribution.upper (sub x y)
    if gap > maxGap then maxGap := gap; maxIndex := i
    match winner x y w with
    | "device" => deviceWins := deviceWins+1
    | "host" => hostWins := hostWins+1
    | "tie" => ties := ties+1
    | _ => pure ()
    if i == 1 || i == 1000 || i == limit then
      IO.println s!"i={i} closer={winner x y w} witnessRadius={scale w.e} device-target={describe (sub x w.z)} host-target={describe (sub y w.z)}"
      IO.println s!"input={describe source} deviceDefects={describe gpu} hostDefects={describe cpu} closure={describe (sub (sub x y) (sub (add source gpu) cpu))}"
      IO.println s!"device-own={describe (sub x sameInput.z)} host-own={describe (sub y unrounded.z)} activeOnly={describe (sub x shared)}"
      if y.x != 0 && y.y != 0 then
        IO.println s!"component relative errors={describe ⟨(x.x-y.x)/y.x,(x.y-y.y)/y.y⟩}"
  let terminal ← row (← f.getLine)
  let last ← get "hostEnd" terminal.i
  if terminal.label != "device" || !(terminal.i == limit || terminal.i == limit+1) ||
      !(← f.getLine).isEmpty then throw (IO.userError "terminal record")
  if terminal.i == limit && (!same x terminal.z || !same y last) then throw (IO.userError "terminal state")
  if terminal.i == limit+1 && !same terminal.z (chop (32*storage) (exact c (chop p x))) then
    throw (IO.userError "final fused step")
  IO.println s!"firstDifference={first} firstChopMismatch={bad} maxGap={scale maxGap} at={maxIndex} device={deviceWins} host={hostWins} ties={ties} unresolved={limit-deviceWins-hostWins-ties}"
  if !same d (chop (32*storage) h) || bad != 0 then throw (IO.userError "uploaded or fused arithmetic differs")

def root (file expected : String) : IO (ℕ × Parameter × Parameter) := do
  let lines := (← IO.FS.readFile file).trimAscii.toString.splitOn "\n"
  let [kind,_,_,ns,_] := lines.head!.trimAscii.toString.splitOn " " | throw (IO.userError "header")
  let some n := ns.toNat? | throw (IO.userError "period")
  let r ← row lines.getLast!
  if kind != expected || r.label != "candidate" || r.i >= 32 then throw (IO.userError "unconverged solve")
  let initial ← row lines[1]!
  if initial.label != "parameter" || initial.i != 0 then throw (IO.userError "missing initial point")
  let mut param := 0
  for line in lines.tail! do
    let v ← row line
    if v.label == "parameter" then
      if v.i != param then throw (IO.userError "parameter order")
      param := param+1
  if param != r.i+1 then throw (IO.userError "iteration count")
  IO.println s!"{kind} period={n} iterations={param}"
  return (n,initial.z,r.z)

def pair (host gpu : String) (bits : ℕ) (early : Bool) : IO Unit := do
  if bits == 0 then throw (IO.userError "positive accuracy required")
  let (n,a,x) ← root host "mpirNewton"
  let (m,b,y) ← root gpu "gpuNewton"
  if !same a b || Attribution.upper (sub a View.center) > 1/(2:ℚ)^267 then
    throw (IO.userError "initial View 5 parameter")
  if n != View.period || m != n then throw (IO.userError "period")
  let g : FractalSharkProofs.DirectPrecision.ReturnMap.Grid := ⟨bits+384⟩
  let ε := 1/(2:ℚ)^bits
  let ρ := 2*ε
  let start ← IO.monoMsNow
  let some b := Disk.scan g x ρ n n 0 Disk.initial | throw (IO.userError "divisor or disk")
  IO.println s!"correction budget 2^-{bits} difference={describe (sub y x)}"
  if !Disk.acceptPair g x b ρ ε x y then throw (IO.userError "correction rejected")
  let elapsed := (← IO.monoMsNow) - start
  IO.println s!"verified pair, shared isolating disk and least period, scan+checks={elapsed}ms"
  if early then
    let some trial := Proposals.ladder bits 1 .early | throw (IO.userError "no early proposal")
    if !Disk.acceptPair g x b ρ ε x trial.point then
      throw (IO.userError "early proposal rejected in native disk")
    IO.println s!"early candidate verified in native disk passes={trial.passes} difference={describe (sub trial.point x)}"
end Audit

def main (args : List String) : IO Unit := do
  match args with
  | [file] => Audit.render file
  | a::b::n::rest =>
    if !rest.isEmpty && rest != ["--early"] then throw (IO.userError "unknown argument")
    let some bits := n.toNat? | throw (IO.userError "accuracy")
    Audit.pair a b bits (!rest.isEmpty)
  | _ => throw (IO.userError "expected render trace or two Newton traces and accuracy")

