import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnPrices

/-! Replay archived FractalSharkTest Refinement logs and passes1 records.
Each input is a log or a single .passes file. Intervals are in microseconds
for logs and nanoseconds for pass records. Do not add a second diagnostic
check to a solver which already earned a certificate. -/
namespace StudyService
open FractalSharkProofs.ReferenceOrbit.GPU.Research
open ServiceCost

def ensure (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw (IO.userError msg)

def number (s : String) : IO Nat := do
  let some v := s.toNat? | throw (IO.userError s!"expected a natural, got {s}")
  return v

def field (s k : String) : IO Nat := do
  let [_,v] := s.splitOn (" " ++ k ++ "=") | throw (IO.userError s!"missing or repeated {k}")
  number ((v.splitOn " ").headD "")

def split (s : String) := (s.trimAscii.toString.splitOn " ").toArray

structure Evidence where
  period : Nat := 0
  bits : Nat := 0
  verified : Bool := false
  cost : Nat := 0
  failures : Nat := 0
  attempted : Nat := 0
  repaired : Nat := 0
  counters : Bool := false
  deriving Inhabited, BEq

structure Record where
  key : Evidence
  method : Nat
  trial : Nat
  total : Nat
  check : Nat
  deriving Inhabited

def bindKey (p : Evidence) (line : String) : IO Evidence := do
  let period ← field line "period"
  let bits ← field line "bits"
  ensure (period > 0 && bits > 0 && (p.period == 0 || p.period == period && p.bits == bits))
    "mixed refinement keys"
  return {p with period, bits}

def scan (e : Evidence) (line : String) : IO Evidence := do
  let p ← bindKey e line
  if line.contains "Column refinement " then
    let attempted ← field line "guarded"
    let repaired ← field line "repairs"
    ensure (!p.counters && repaired ≤ attempted) "repair counters"
    return {p with attempted, repaired, counters := true}
  let checked ← field line "verified"
  let early := line.contains "Correction period="
  let time ← if early then do
      ensure ((← field line "scans") == 1) "unexpected correction scan count"
      pure ((← field line "scan_ns") / 1000)
    else field line "elapsed_us"
  ensure (checked ≤ 1 && !p.verified) "invalid scan sequence"
  return {p with verified := checked == 1, failures := p.failures + (1-checked), cost := p.cost+time}

def finish (e : Evidence) (trial : Nat) (line : String) : IO Record := do
  let p ← bindKey e line
  let method ← field line "backend"
  let solve ← field line "solver_us"
  let check ← field line "additional_check_us"
  let total ← field line "total_us"
  ensure ((← field line "success") == 1 && method ≤ 5 && solve > 0 &&
    solve+check ≤ total && total ≤ solve+check+1 && p.cost ≤ solve &&
    (p.verified || check > 0) && (!p.counters || method == 0 || method == 4))
    "invalid solver interval or missing certificate"
  -- total_us is truncated only once. Assign the fractional tick to
  -- the external interval when that interval really was required.
  let bill : Whole := ⟨0,solve,0,0,p.verified,total-solve⟩
  return ⟨p,method,trial,bill.total,p.cost+(if p.verified then 0 else total-solve)⟩

def median (v : Array Nat) := (v.qsort (· < ·))[v.size/2]!

def report (g : Array Record) : IO Unit := do
  ensure (g.size == 12) "expected one warm-up and three rotated triples"
  let k := g[0]!.key
  let methods := #[g[0]!.method,2,1]
  ensure (methods[0]! != 2 && methods[0]! != 1) "missing GPU comparison"
  for i in [:12] do
    let r := g[i]!
    ensure (r.key.period == k.period && r.key.bits == k.bits &&
      r.trial == i/3 && r.method == methods[(i/3+i%3)%3]!) "invalid rotation or key"
  for method in methods do
    let a := g.filter (fun r => r.trial > 0 && r.method == method)
    let t := (a.map (·.total)).qsort (· < ·)
    let c := median (a.map (·.check))
    let share := median (a.map (fun r => 10000*r.check/r.total))
    let inSolver := (a.filter (·.key.verified)).size
    let failures := (a.map (·.key.failures)).sum
    let repairs := (a.map (·.key.repaired)).sum
    let attempted := (a.map (·.key.attempted)).sum
    IO.println s!"root {k.period} {k.bits} {method} {t[0]!} {t[1]!} {t[2]!} {c} {share} {inSolver} {failures} {repairs}/{attempted}"

structure Subject where
  period : Nat
  bits : Nat
  method : Nat
  guarded : Bool
  fastest : Nat
  middle : Nat
  slowest : Nat
  cpu : Nat
  deriving Inhabited

def logs (lines : Array String) : IO (Array Subject) := do
  ensure (lines.any (·.contains "RESULT: PASSED")) "incomplete cross-backend verification"
  IO.println "period bits backend min-us verified-us max-us scan-us share-bp internal failed repairs/attempts"
  let mut p : Evidence := {}
  let mut trial := 4
  let mut g := #[]
  let mut subjects := #[]
  for raw in lines do
    let s := raw.trimAscii.toString
    if s.contains "Refinement trial=" then
      ensure (p == {} && g.size%3 == 0) "orphan scan"
      trial ← field s "trial"
      ensure (trial == g.size/3) "unexpected trial order"
    else if s.contains "Newton correcting scan period=" || s.contains "Newton disk check period=" ||
        s.contains "Correction period=" || s.contains "Column refinement period=" then
      p ← scan p s
    else if s.contains "Refinement period=" then
      g := g.push (← finish p trial s)
      p := {}
      if g.size == 12 then
        report g
        let k := g[0]!
        let sample := fun m => g.filter (fun r => r.method == m && r.trial > 0)
        let times := fun m => ((sample m).map (·.total)).qsort (· < ·)
        let gpu := times k.method
        let host := min (median (times 1)) (median (times 2))
        subjects := subjects.push (⟨k.key.period,k.key.bits,k.method,
          (sample k.method).any (·.key.attempted > 0),gpu[0]!,gpu[1]!,gpu[2]!,host⟩ : Subject)
        g := #[]
        trial := 4
  ensure (p == {} && g.isEmpty && !subjects.isEmpty) "truncated or empty refinement log"
  return subjects

structure Track where
  period : Nat
  bits : Nat
  stages : Array (Nat × Bool)
  elapsed : Nat
  direct : Bool

def passes (lines : Array String) : IO Track := do
  ensure (!lines.isEmpty) "empty pass record"
  let header := split lines[0]!
  let legacy := header.size == 4 && header[0]! == "passes1"
  ensure (legacy || (header.size == 5 && header[0]! == "passes2" &&
    ["auto","direct","ntt"].contains header[4]!)) "invalid pass header"
  let mut allDirect := true
  let n ← number header[1]!
  let target ← number header[2]!
  let limb ← number header[3]!
  let stop := split lines.back!
  ensure (stop.size == 2 && stop[0]! == "end" && n > 0 && (limb == 64 || limb == 32)) "end marker"
  let count ← number stop[1]!
  ensure (count > 0 && lines.size == 2+9*count) "misaligned pass records"
  let mut total := 0
  let mut tables := 0
  let mut session := 0
  let mut launch := 0
  let mut progress := 0
  let mut publish := 0
  let mut rest := 0
  let mut axis := 0
  let mut hits := 0
  let mut widths := #[]
  let mut stages := #[]
  for i in [:count] do
    let atLine := 1+i*9
    let row := split lines[atLine]!
    ensure (row.size == 15 && (if legacy then row[0]! == "pass" else
      ["direct","ntt"].contains row[0]! &&
      (header[4]! == "auto" || header[4]! == row[0]!))) "missing or invalid pass"
    allDirect := allDirect && row[0]! == "direct"
    let a ← (row.extract 1 15).mapM number
    let w := a[3]!
    ensure (a[0]! == i && a[1]! > 0 && w == max 129 ((a[1]!+31)/32) &&
      a[2]! ≥ w && a[2]! < 2*w && a[2]! == 2^a[2]!.log2 &&
      a[4]! == 0 && a[5]! == n && a[6]! == chunks n && a[7]! ≤ 1) "pass domain"
    let p : Pass := ⟨a[8]!,a[9]!,a[10]!,a[11]!,a[12]!,a[13]!⟩
    ensure (p.launch > 0 && p.parts ≤ p.elapsed) "overlapping pass charges"
    widths := widths.push w
    hits := hits + a[7]!
    total := total+p.elapsed
    tables := tables+p.tables
    session := session+p.session
    launch := launch+p.launch
    progress := progress+p.progress
    publish := publish+p.publish
    rest := rest+p.other
    -- An exactly real seed at iteration zero entails a real trajectory
    -- for the full pass. Final components provide a same-run cross-check.
    let mut reals := 0
    for j in [:8] do
      let words := split lines[atLine+1+j]!
      ensure (words.size ≥ 2 && words[0]!.toInt?.isSome) "invalid signed exponent"
      if j < 6 then
        let some size := words[1]!.toInt? | throw (IO.userError "bad scalar length")
        ensure (words.size == size.natAbs+2) "truncated scalar"
        if j%2 == 1 && size == 0 then reals := reals+1
        for s in words.extract 2 words.size do
          ensure ((← number s) < 2^limb) "invalid limb"
      else
        ensure (words.size == 2 && (← number words[1]!) < 2^64) "curvature"
    if reals == 3 then axis := axis+1
    stages := stages.push (w,reals == 3)
  ensure (tables+session+launch+progress+publish+rest == total) "pass accounting mismatch"
  IO.println s!"passes {n} {target} widths {widths} real {axis} reuse {hits} chunks {count*chunks n} unobserved {count*(chunks n-1)}"
  IO.println s!"ns total {total} tables {tables} session {session} launch {launch} progress {progress} publish {publish} residual {rest}"
  -- Only legacy records need the historical zero-table-time inference.
  return ⟨n,target,stages,total,(if legacy then tables == 0 else allDirect) &&
    hits == 0 && widths.all (· ≤ 4096)⟩

/-- Distinct render and root workloads need an explicit weighting. Report
the mean of the normalized costs in each track, with one vote per case.
Also test every combination and the pessimistic (max / min) envelope.
These are sensitivity checks, not paired observations across two metrics. -/
structure Comparison where
  candidate : Nat
  reference : Nat
  upper : Nat
  lower : Nat
  deriving Inhabited

def ratio (x : Comparison) : ℚ := (x.candidate:ℚ)/x.reference

def render (file : System.FilePath) (guarded : Bool) : IO (Array Comparison) := do
  let fileLines ← IO.FS.lines file
  ensure (!fileLines.isEmpty && fileLines[0]!.startsWith "view requested trial rank") "orbit header"
  let rows := (fileLines.extract 1 fileLines.size).map split
  let mut keys := #[]
  for r in rows do
    ensure ((r.size == 17 || r.size == 18) && r[14]! == "0" && r[16]! == "0" && (← number r[15]!) > 0)
      "failed publication, decoded mismatch or nonpositive time"
    let key := (r[0]!,r[1]!,r[6]!)
    if !keys.contains key then keys := keys.push key
  let mut estimates := #[]
  for k in keys do
    let g := rows.filter (fun r => (r[0]!,r[1]!,r[6]!) == k)
    let narrow := (← number k.2.2) ≤ 4096*32
    let archived := g[0]!.size == 18
    ensure (g.all (fun r => r.size == g[0]!.size) && (!guarded || archived))
      "guarded comparisons require archived columns"
    let methods := if !narrow then #["st","mt3","mt9","ntt"]
      else if archived then #["st","mt3","mt9","ntt","direct","guarded"]
      else #["st","mt3","mt9","ntt","direct"]
    let n := methods.size
    ensure (g.size == n*(n+1)) "incomplete rotation"
    for i in [:g.size] do
      let r := g[i]!
      ensure (r[7]! == (g[0]!)[7]! && r[8]! == (g[0]!)[8]! &&
        r[2]! == toString (i/n) && r[3]! == toString (i%n) && r[4]! == methods[(i/n+i%n)%n]!)
        "incorrect publication length, period, rotation or trial"
    if !narrow then continue
    let mut arms := #[]
    for name in methods do
      let values ← (g.filter (fun r => r[2]! != "0" && r[4]! == name)).mapM (fun r => number r[15]!)
      arms := arms.push (values.qsort (· < ·))
    -- Twice the median preserves the half-nanosecond in even panels.
    let m := fun i => ((arms[i]!)[(n-1)/2]!+(arms[i]!)[n/2]! : Nat)
    let a := if guarded then 5 else 4
    let b := a-1
    let v : Comparison := ⟨m a,m b,2*(arms[a]!).back!,2*(arms[b]!)[0]!⟩
    estimates := estimates.push v
    let cpu := min (m 0) (min (m 1) (m 2))
    IO.println s!"orbit view {k.1} limit {k.2.1} bits {k.2.2} us {m a/2000}/{m b/2000} CPU {cpu/2000}"
  ensure (!estimates.isEmpty) "no competing orbit methods"
  return estimates

def mean (a : Array Comparison) := (a.map ratio).sum / (a.size:ℚ)

def accepted (a b x y : Nat) : Bool :=
  decide (100*a ≤ 102*x ∧ 100*b ≤ 102*y ∧ 100*(a*y+b*x) ≤ 190*x*y)

theorem accepted_iff (a b x y : Nat) :
    accepted a b x y = true ↔ promote a b x y := by
  simp only [accepted,decide_eq_true_eq]
  rfl

def paired (orbit x y : String) (guarded : Bool) : IO Unit := do
  let r ← render orbit guarded
  let a ← logs (← IO.FS.lines x)
  let b ← logs (← IO.FS.lines y)
  ensure (a.size == b.size) "different numbers of root cases"
  let mut newton := #[]
  let mut seen := #[]
  for i in [:a.size] do
    let v := a[i]!
    let w := b[i]!
    let key := (v.period,v.bits)
    ensure (!seen.contains key && key == (w.period,w.bits) && !w.guarded &&
      v.guarded == guarded && ((guarded && v.method == 0 && w.method == 0) ||
      (!guarded && v.method == 4 && w.method == 5))) "mismatched root subjects or comparison"
    seen := seen.push key
    newton := newton.push (⟨v.middle,w.middle,v.slowest,w.fastest⟩ : Comparison)
    IO.println s!"verified period {v.period} bits {v.bits} us {v.middle}/{w.middle} CPU {v.cpu}/{w.cpu}"
  let mut pass := 0
  let mut strong := 0
  for u in r do
    for v in newton do
      if accepted u.candidate v.candidate u.reference v.reference then pass := pass+1
      if accepted u.upper v.upper u.lower v.lower then strong := strong+1
  let nr := mean newton
  let ref := mean r
  let n := r.size*newton.size
  IO.println s!"cost bp orbit {⌊10000*ref⌋} root {⌊10000*nr⌋} equal {⌊5000*(ref+nr)⌋}, gates {pass}/{n} envelope {strong}/{n}"

/-- Reprice the whole width sequence, crediting all eligible steps,
with zero added cost for differences or imbalance. The non-guarded
profile and the verified-root benchmark are independent runs. Report
both denominators, never add or subtract their measured intervals. -/
def budget (price : Nat) (solver : String) (files : List String) : IO Unit := do
  ensure (price > 0 && !files.isEmpty) "provide product fs, direct log and pass records"
  let verified ← logs (← IO.FS.lines solver)
  let mut seen := #[]
  for file in files do
    let track ← passes (← IO.FS.lines file)
    let key := (track.period,track.bits)
    let matchesKey := verified.filter (fun s => (s.period,s.bits) == key)
    ensure (matchesKey.size == 1 && !seen.contains key && track.direct)
      "missing, duplicate or non-column workload"
    seen := seen.push key
    let root := matchesKey[0]!
    ensure ((root.method == 4 || root.method == 0) && !root.guarded) "expected complete direct solve"
    let ns := root.middle*1000
    let count := fun useReal => track.period*
      (track.stages.map (fun p => ColumnPrices.removable (useReal && p.2) p.1)).sum
    for useReal in [false,true] do
      if useReal && !track.stages.any (·.2) then continue
      let removed := count useReal
      let minimum := ColumnPrices.minimumPrice ns 0 removed
      ensure (removed > 0 && minimum > 0 && (minimum-1)*removed < ns*50000 &&
        ns*50000 ≤ minimum*removed) "threshold rounding"
      let fs := removed*price
      let method := if useReal then "with-real" else "three"
      IO.println s!"budget {root.period}/{root.bits} {method} products {removed} gross-ns {fs/1000000} pass-bp {fs/(100*track.elapsed)} solve-bp {fs/(100*ns)} minimum-fs {minimum}"
  IO.println s!"compared {seen.size} of {verified.size} measured subjects at {price} fs per product"

end StudyService

def main (args : List String) : IO Unit := do
  if let "--budget" :: fs :: solver :: files := args then
    return ← StudyService.budget (← StudyService.number fs) solver files
  if let ["--paired",mode,orbit,x,y] := args then
    StudyService.ensure (mode == "direct" || mode == "guarded") "expected direct or guarded"
    return ← StudyService.paired orbit x y (mode == "guarded")
  StudyService.ensure (!args.isEmpty) "provide refinement log or passes1 evidence"
  for path in args do
    let lines ← IO.FS.lines path
    StudyService.ensure (!lines.isEmpty) "empty input"
    IO.println path
    if lines[0]!.startsWith "passes1 " || lines[0]!.startsWith "passes2 " then
      discard <| StudyService.passes lines
    else discard <| StudyService.logs lines
