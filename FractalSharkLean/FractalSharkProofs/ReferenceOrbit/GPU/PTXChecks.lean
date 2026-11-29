module

import FractalSharkProofs.ReferenceOrbit.GPU.Montgomery

/-! Re-run directly with `lake env lean` after CUDA source edits. The
default Lake build can cache this command's result. -/

namespace FractalSharkProofs.ReferenceOrbit.GPU

private def compact (s : String) : String :=
  String.ofList (s.toList.filter fun c => !c.isWhitespace)

/-- The function uses one instruction per literal. Read only those literals
and retain their operands, predicates, and order. -/
private def statements (source : String) : List String :=
  (source.splitOn "\n").filterMap fun line =>
    let line := line.trimAscii.toString
    if line.startsWith "asm" || line.startsWith "\"" then
      let literal := (line.splitOn "\"")[1]?.getD ""
      if literal.contains ';' then some (compact ((literal.splitOn ";")[0]?.getD "")) else none
    else none

private def expectedStatements : List String :=
  ([
    "mul.lo.u64 %0, %5, %6",
    "mul.hi.u64 %1, %5, %6",
    "mul.lo.u64 %2, %0, %7",
    "mul.lo.u64 %3, %2, %8",
    "mul.hi.u64 %4, %2, %8",
    "add.cc.u64 %0, %3, %4",
    "addc.cc.u64 %1, %5, %6",
    "addc.u64 %2, 0, 0",
    ".reg .pred p_carry, p_ge, p_do",
    "setp.ne.u64 p_carry, %1, 0",
    "setp.ge.u64 p_ge, %0, %2",
    "or.pred p_do, p_carry, p_ge",
    "@p_do sub.u64 %0, %0, %2"
  ] : List String).map compact

private def expectedBindings : List String :=
  [
    ": \"=&l\"(tLo), \"=&l\"(tHi), \"=&l\"(m), \"=&l\"(mpLo), \"=&l\"(mpHi)
     : \"l\"(a), \"l\"(b), \"l\"(SharkNTT::MagicPrimeInv), \"l\"(SharkNTT::MagicPrime));",
    ": \"+l\"(mpLo), \"=&l\"(uHi), \"=&l\"(carry1)
     : \"l\"(tLo), \"l\"(mpLo), \"l\"(tHi), \"l\"(mpHi));",
    ": \"+l\"(r) : \"l\"(carry1), \"l\"(p));"
  ]

#eval show IO Unit from do
  let file ← IO.FS.readFile "../HpSharkFloatLib/KernelHpSharkReferenceOrbit_cu.h"
  let some body := (file.splitOn "\nMontgomeryMul(")[1]?
    | throw (IO.userError "CUDA MontgomeryMul definition was not found")
  let body := (body.splitOn "\nToMontgomery(")[0]?.getD ""
  let ordered := statements body
  unless ordered == expectedStatements do
    throw (IO.userError s!"CUDA MontgomeryMul PTX differs from the proof model: {ordered}")
  let bindings := compact (String.intercalate "" ((body.splitOn "\n").map fun line =>
    (line.splitOn "//")[0]?.getD ""))
  for expected in expectedBindings do
    unless bindings.contains (compact expected) do
      throw (IO.userError "CUDA MontgomeryMul operand bindings differ from the proof model")

end FractalSharkProofs.ReferenceOrbit.GPU
