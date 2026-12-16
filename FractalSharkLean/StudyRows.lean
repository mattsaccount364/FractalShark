import FractalSharkProofs.ReferenceOrbit.GPU.Research.RepairCosts

/-! Read the existing builder captures and the upload observation of
each corresponding table. No pixel timing is spliced in from another
run. Report absolute ceilings in ns and missing per-frame savings. -/
open FractalSharkProofs.ReferenceOrbit.GPU.Research

namespace Rows

def ceilDiv (a b : Nat) := (a+b-1)/b

-- Price a 256-square raster in ns. Use measured table phases but vary
-- the *same* certified pixel cost on the two sides. The fee is everything
-- extra per issued warp including verification. A repaired warp costs
-- one or ten times its amortized share of the assumed whole frame.
def sensitivity (label : String) (z m c t u : Nat) : IO Unit := do
  let table := z+c+t+u
  if RepairCosts.parallel z m c t u 1 != table then throw (IO.userError "invalid stage timing")
  let groups := 256*256/32
  let cases := [("cold",1,1,1),("split4",1,1,4),("partial",4,2,1),
                ("resident",4,1,1),("resident16",16,1,1),("combined",4,1,4)]
  for (name,frames,misses,workers) in cases do
    let fresh := RepairCosts.parallel z m c t u workers
    for factor in [1,10] do
      let pixel := factor*table
      let total := frames*(table+pixel)
      let batch : RepairCosts.Batch :=
        ⟨0,frames-misses,misses,fresh,0,pixel,groups*frames,0⟩
      let price := ceilDiv pixel groups
      let fee := RepairCosts.ceiling total batch price
      let slow := RepairCosts.retryLimit total batch 0 (10*price)
      let some _ := fee | do
        IO.println s!"{label} {name} frame/table={factor} infeasible"
        continue
      let budget := fee.getD 0
      if 100*batch.time budget price > 95*total || 100*batch.time (budget+1) price ≤ 95*total then
        throw (IO.userError "nonmaximal fee")
      let limit := slow.getD 0
      let stress := {batch with retries := ceilDiv batch.warps 100}
      let stressed := RepairCosts.ceiling total stress (10*price)
      IO.println s!"{label} {name} frame/table={factor} feeNs={budget} tenfoldRetryBP={min 10000 (10000*limit/batch.warps)} feeWith1pctNs={stressed}"

def report (file : String) (costs : Bool) : IO Unit := do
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
    if costs && v == 0 && k == 0 then sensitivity label z m c t u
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
  let costs := args.head? == some "--costs"
  let files := if costs then args.drop 1 else args
  if files.isEmpty then throw (IO.userError "[--costs] builder-raster-* files expected")
  for file in files do Rows.report file costs
