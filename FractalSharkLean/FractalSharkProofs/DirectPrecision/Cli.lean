module

public import Mathlib.Data.Rat.Defs

/-! Shared exact numeric arguments for the direct-precision command line tools. -/

@[expose] public section

namespace FractalSharkProofs.DirectPrecision.Cli

def stripPlus (s : String) : String :=
  if s.startsWith "+" then (s.drop 1).toString else s

def require {α : Type} (value : Option α) (message : String) : Except String α :=
  match value with
  | some value => .ok value
  | none => .error message

def int (s : String) : Except String Int :=
  require (stripPlus s).toInt? s!"invalid integer {s}"

def decimal (s : String) : Except String Rat := do
  let normalized := (s.replace "E" "e").replace "@" "e"
  let (coefficient, exponent) ← match normalized.splitOn "e" with
    | [value] => pure (value, (0 : Int))
    | [value, power] => pure (value, ← int power)
    | _ => throw "invalid scientific notation"
  -- The bound keeps short literals with enormous powers from allocating an
  -- enormous rational. It still allows decimal input far deeper than 1000 digits.
  if exponent.natAbs > 100000 || coefficient.length > 100000 then
    throw "decimal exceeds the 100000-digit input limit"
  let negative := coefficient.startsWith "-"
  let unsigned := if negative then (coefficient.drop 1).toString else stripPlus coefficient
  let (whole, fraction) ← match unsigned.splitOn "." with
    | [value] => pure (value, "")
    | [whole, fraction] => pure (whole, fraction)
    | _ => throw "invalid decimal point"
  let digits := whole ++ fraction
  let natural ← require digits.toNat? "expected decimal digits"
  let value := (natural : Rat) * (10 : Rat) ^ (exponent - fraction.length)
  return if negative then -value else value

def rational (option value : String) : Except String Rat :=
  let parsed := match value.splitOn "/" with
    | [number] => decimal number
    | [num, den] => do
      let numerator ← int num
      let denominator ← int den
      if denominator = 0 then throw "zero denominator"
      else pure ((numerator : Rat) / (denominator : Rat))
    | _ => .error "invalid fraction"
  parsed.mapError fun err => s!"{option} {err}"

def positive (option value : String) : Except String Nat := do
  let n ← require value.toNat? s!"{option} requires a positive integer"
  if n > 0 then pure n else throw s!"{option} requires a positive integer"

def bits (option value : String) (minWidth maxWidth : Nat) : Except String (List Nat) := do
  let widths ← (value.splitOn ",").mapM (positive option)
  unless widths.all (fun w => minWidth ≤ w && w ≤ maxWidth) do
    throw s!"{option} widths must be in [{minWidth}, {maxWidth}]"
  return (widths.eraseDups).mergeSort

end FractalSharkProofs.DirectPrecision.Cli
