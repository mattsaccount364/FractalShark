import FractalSharkProofs.ReferenceOrbit.GPU.Research.RowPlan

/-! Read the existing builder captures and the upload observation of
each corresponding table. No pixel timing is spliced in from another
run. Report absolute ceilings in ns and missing per-frame savings. -/
open FractalSharkProofs.ReferenceOrbit.GPU.Research

namespace Rows

def ceilDiv (a b : Nat) := (a+b-1)/b

def report (file : String) : IO Unit := do
  let [dir,label] := file.splitOn "builder-raster-" | throw (IO.userError "builder name")
  let lines := (← IO.FS.readFile file).trimAscii.toString.splitOn "\n"
  -- The released builder emits one construction per version. Older
  -- captures include a second assembly variant and an explicit kind.
  let kinds ← match lines.length with
    | 2 => pure 1
    | 4 => pure 2
    | _ => throw (IO.userError "expected both table versions")
  let mut builds : Array Nat := #[]
  let mut sizes : Array (List Nat) := #[]
  for line in lines, i in [:lines.length] do
    let fields ← (line.trimAscii.toString.splitOn " ").mapM fun f =>
      match f.toNat? with
      | some n => pure n
      | none => throw (IO.userError "non-integer field")
    let data ← match kinds,fields with
      | 1,[v,n,levels,ranges,copies,z,m,c,t] => pure [v,0,n,levels,ranges,copies,z,m,c,t]
      | 2,_ => pure fields
      | _,_ => throw (IO.userError "builder schema")
    let [v,k,n,levels,ranges,copies,z,m,c,t] := data | throw (IO.userError "columns")
    if v ≥ 2 || k ≥ kinds || kinds*v+k != i || n == 0 || levels == 0 || z < m || copies > n then
      throw (IO.userError "accounting")
    let shape := [n,levels,ranges,copies]
    if k == 1 && sizes[i-1]! != shape then throw (IO.userError "different partitions")
    sizes := sizes.push shape
    let fd ← IO.FS.Handle.mk (dir++s!"v{v+2}-raster-"++label) .read
    let ["upload_ns",raw,"entries",_,"limit",_,"AT",_] :=
      (← fd.getLine).trimAscii.toString.splitOn " " | throw (IO.userError "upload header")
    let some u := raw.toNat? | throw (IO.userError "upload")
    let cost := Traversal.build z m c t u
    if cost != RowPlan.price (z+c+t) u 0 0 then throw (IO.userError "merge counted twice")
    builds := builds.push cost
    -- Optimistic limits. Replaying an ordered prefix also requires a
    -- detector, copying, scheduling, and possibly rebuilding dirty pages.
    let clean := z+c+t
    if clean == 0 then throw (IO.userError "empty timer")
    let quota := ceilDiv clean 20
    let parallel := fun (work : Nat) => [2,4,8].map fun w => (work:Int)-ceilDiv work w-quota
    let incremental := [1,2,4,8].map fun divisor => (z-m+c:Int)/divisor-quota
    let compact := ceilDiv n 256
    IO.println s!"{label} v{v+2} k={k} rows={n} build={clean}ns upload={u}ns mergeMaxBP={10000*m/clean} compositionMaxBP={10000*c/clean} pages256={compact} buildExtraNsAt5% detector={parallel (z-m)} composition={parallel c} reuse={incremental} coldUploadOnly={(u:Int)-ceilDiv cost 20}"
  for k in [:kinds] do
    let old := builds[k]!
    let fresh := builds[kinds+k]!
    -- To retain a 5% margin over the entire batch, save an additional
    -- 5% of baseline frame time plus this signed intercept per frame.
    let need := [1,4,16,64].map fun frames =>
      -(((95*old:Int)-100*fresh)/(100*frames))
    IO.println s!"{label} k={k} v3-v2(ns)={(fresh:Int)-old} perFrameInterceptNs={need}"

end Rows

def main (args : List String) : IO Unit := do
  if args.isEmpty then throw (IO.userError "builder-raster-* files expected")
  for file in args do Rows.report file
