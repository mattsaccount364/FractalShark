import LAv3NativeCheck
import FractalSharkProofs.ReferenceOrbit.CycleEvidence
import FractalSharkProofs.ReferenceOrbit.ResetCycle

import FractalSharkProofs.ReferenceOrbit.LAv3Construction
import FractalSharkProofs.ReferenceOrbit.LAv3ScreenCost

open FractalSharkProofs.ReferenceOrbit.LAv3
open FractalSharkProofs.ReferenceOrbit.LAv3.Construction

/-! Offline native table comparison. Source arithmetic, table emission,
and AT/LA telemetry are trusted test inputs. Recompute scalar pass groups,
censoring, endpoint discrepancies and the handoff ceiling from lane data.
Training decisions use only training costs. The separate oracle uses holdout prices. -/
namespace ConstructionCheck

structure Record where
  view : Nat
  fmt : String
  aa : Nat
  name : String
  split : String
  bytes : Nat
  warps : Nat
  pixels : Nat
  returns : Nat
  la : SIMT.Traversal
  pt : Nat
  ws : Nat
  attempts : Nat
  resets : Nat
  handoff : Nat
  changed : Nat
  flipped : Nat
  diff : Nat
  unfinished : Nat
  unknown : Nat
  upper : Nat
  gain : Nat
  loss : Nat
  sectors : Nat := 0
  -- Under a common end iteration, the slowest lane must save at least
  -- the minimum handoff gain in that warp (possibly negative).
  guaranteed : Int := 0
  endpoints : Array Nat := #[]
  conflicts : Nat := 0
  projected : Nat := 0
  projectedSum : Nat := 0
  errorFloor : Nat := 0
  deriving Inhabited, Repr, BEq

def require (ok : Bool) (msg : String) : IO Unit := do
  unless ok do throw (IO.userError msg)

def number (s : String) : IO Nat := do
  let some n := s.toNat? | throw (IO.userError s!"invalid natural {s}")
  return n

def fields (s : String) := (s.trimAscii.toString.splitOn " ").toArray

def parse (s : String) : IO Record := do
  let f := fields s
  require (f.size == 30) s
  let a ← (Array.range f.size).mapM fun i =>
    if [1,3,4].contains i then pure 0 else number f[i]!
  let la := (⟨a[12]!,a[13]!,a[14]!,a[15]!,a[16]!⟩ : SIMT.Traversal)
  require (a[5]! > a[7]! && a[7]! > 0 && a[6]! > 0 && a[8]! > 0 &&
    la.deliveries ≤ la.prepares && la.prepares ≤ la.gates && la.fallbacks ≤ la.gates) s
  return ⟨a[0]!,f[1]!,a[2]!,f[3]!,f[4]!,a[5]!*a[6]!+a[7]!*a[8]!,a[9]!,a[10]!,a[11]!,
    la,a[17]!,a[18]!,a[19]!,a[20]!,a[21]!,a[22]!,a[23]!,a[24]!,a[25]!,a[26]!,a[27]!,
    a[28]!,a[29]!,0,0,#[],0,0,0,0⟩

def limit (v : Nat) := match v with
  | 5 => 4718592 | 14 => 2147483646 | 25 => 1100100100 | _ => 1658880000

-- Reproduce the jittered 32 by 16 sampling grid for the wide captures.
-- A clipped tile has two incomplete scan lines.
def lanesInWarp (r : Record) (w : Nat) : Nat :=
  let seed := (1664525*(w+1)+1013904223)%2^32
  let x := (1664525*seed+1013904223)%2^32
  let width := (if r.view == 28 then 768 else 1080)*r.aa
  let col := (w%32*2^32+x)*((width+15)/16)/(32*2^32)
  if r.split == "legacy" || r.split == "cycles" then 2 * min 16 (width-16*col) else 32

-- Count+1 encodes a completed lane. Zero denotes a right-censored tail.
def checkLanes (r : Record) (a base : Array Nat) (tailLimit : Nat := 1000000) : IO Record := do
  require (a.size ≥ 4*r.pixels && base.size ≥ 4*r.pixels) "lane extent"
  let cap := limit r.view
  let mut off := 0
  let mut refOff := 0
  let mut sectors := 0
  let mut guaranteed : Int := 0
  let mut endpoints := #[]
  let mut conflicts := 0
  let mut projected := 0
  let mut projectedSum := 0
  let mut t := {r with pt := 0, upper := 0, ws := 0, attempts := 0, resets := 0}
  t := {t with handoff := 0, changed := 0, flipped := 0, diff := 0}
  t := {t with unfinished := 0, unknown := 0, gain := 0, loss := 0}
  for w in [:r.warps] do
    let mut resets : Std.HashSet Nat := {}
    let mut paths : Array Native.Replay.Trace := #[]
    let mut passes := 0
    let mut upper := 0
    let mut gain := 0
    let mut loss := 0
    let mut floor : Int := cap
    let mut projectedPeak := 0
    for _ in [:lanesInWarp r w] do
      require (off+4 ≤ a.size && refOff+4 ≤ base.size) "truncated lane header"
      let n := a[off]!
      let start := a[off+1]!
      endpoints := endpoints.push n
      let b := base[refOff]!
      let old := base[refOff+1]!
      refOff := refOff+4+base[refOff+3]!
      let mut cursor := a[off+2]!
      let nr := a[off+3]!
      off := off+4
      require (start ≤ cap && n ≤ cap+1 && (n == 0 || n > start)) "bad endpoint"
      let p := if n == 0 then tailLimit else min n cap - start
      require (p ≤ cap-start) "bad scalar prefix"
      let mut elapsed := 0
      let mut runs : Array Native.Replay.Run := #[]
      require (off+nr ≤ a.size) "truncated reset stream"
      for j in [:nr] do
        let stop := a[off+j]!
        require (elapsed < stop && stop ≤ p) "bad reset offset"
        runs := runs.push ⟨cursor,stop-elapsed⟩
        elapsed := stop
        cursor := 0
        resets := resets.insert stop
      off := off+nr
      if p > elapsed then runs := runs.push ⟨cursor,p-elapsed⟩
      paths := paths.push {runs}
      t := {t with resets := t.resets+nr}
      projectedPeak := max projectedPeak (start+p-old)
      projectedSum := projectedSum + (start+p-old)
      passes := max passes p
      upper := max upper (if n == 0 then cap-start else p)
      floor := min floor ((start : Int)-old)
      gain := max gain (start-old)
      loss := max loss (old-start)
      t := {t with handoff := t.handoff+start, attempts := t.attempts+p}
      if (n == 0 && b != 0 && b-1 < start+p) ||
          (b == 0 && n != 0 && n-1 < old+tailLimit) then
        conflicts := conflicts+1
      if n == 0 then t := {t with unfinished := t.unfinished+1}
      if n == 0 || b == 0 then t := {t with unknown := t.unknown+1}
      else if n != b then
        t := {t with changed := t.changed+1, diff := max t.diff (max b n - min b n)}
        if n == cap+1 || b == cap+1 then t := {t with flipped := t.flipped+1}
    projected := projected + projectedPeak
    guaranteed := guaranteed + floor
    let hdr := r.fmt.startsWith "hdr"
    let entries := if r.fmt == "hdr64" then 1 else if r.fmt == "fp32" then 4 else 2
    sectors := sectors + Native.Replay.successorSectors paths #[] false entries (if hdr then 4 else 2)
    t := {t with pt := t.pt+passes, upper := t.upper+upper, gain := t.gain+gain, loss := t.loss+loss}
    t := {t with ws := t.ws+resets.size+(if passes > 0 then 1 else 0)}
  require (off == a.size && refOff == base.size && r == t) s!"warp mismatch {repr r} vs {repr t}"
  return {r with sectors, guaranteed, endpoints, conflicts, projected, projectedSum}

/-- Independently captured full-tail totals are available for one panel.
Check the native signature first. Use no holdout data during training.
For other panels a completed baseline is its own witness. -/
def audit (signature : Bool) (b r : Record) : Record :=
  let full := signature && b.view == 25 && b.aa == 1 && b.fmt == "hdr32" &&
    b.bytes == 235006*60+6*16 && b.pixels == (if b.split == "train" then 96 else 128) &&
    b.handoff == (if b.split == "train" then 75838848 else 107198464)
  let (passes,attempts) :=
    if full then (if b.split == "train" then (1115466779,35347562080) else (2211793727,43715691242))
    else (b.upper, if b.unfinished == 0 then b.attempts else b.pixels*limit b.view)
  let floor := max ((r.projected-passes+r.warps-1)/r.warps)
    ((r.projectedSum-attempts+r.pixels-1)/r.pixels)
  {r with errorFloor := floor}

structure Pair where
  train : Record
  test : Record
  deriving Inhabited

structure Panel where
  base : Pair
  rows : Array Pair
  deriving Inhabited

def views := #[5,14,25,28]

-- Native files use little-endian uint32 indices. Inspect the concrete
-- strides before reading a field. Ignore ABI padding in HDR64 values.
def u32 (data : ByteArray) (i : Nat) : Nat :=
  data[i]!.toNat + 256*(data[i+1]!.toNat + 256*(data[i+2]!.toNat + 256*data[i+3]!.toNat))

def equalBytes (data : ByteArray) (a b count : Nat) : Bool := Id.run do
  for i in [:count] do
    if data[a+i]! != data[b+i]! then return false
  return true

/-- Validate the native partitions independently of the C++ emitter.
Reconstruct each stage's raw cuts, including the sentinel. A parent
must point to a real child at exactly the same cut with the same Ref.
The real and imaginary parts of an HDR orbit sample have independent
exponents until construction, so do not compare those raw bytes as
though they were a shared-exponent row. -/
def nativeLayout (root : System.FilePath) (file : String) (v : Nat) (fmt : String) :
    IO (Nat × Bool) := do
  let metadata ← IO.FS.lines (root / (file++".txt"))
  require (!metadata.isEmpty) "missing native metadata"
  let head := fields metadata[0]!
  require (head.size == 7 && head[0]! == toString v && head[1]! == fmt &&
    head[2]! == toString (limit v)) "native view mismatch"
  let length ← number head[3]!
  let rowCount ← number head[5]!
  let levels ← number head[6]!
  let period := match v with
    | 5 => 16045 | 14 => 116694 | 25 => 900000 | _ => 898520
  let step := if v == 28 then 16045 else period
  require (length == period+1 && levels > 0 && rowCount > levels &&
    metadata.contains "DetectionMethod: 1" && metadata.contains "LAThresholdScale(exp2): -24" &&
    metadata.contains "LAThresholdCScale(exp2): -24" &&
    metadata.contains "Stage0PeriodDetectionThreshold2(exp2): -6" &&
    metadata.contains "PeriodDetectionThreshold2(exp2): -3" &&
    (if v == 25 then metadata.contains "UseAT(bool): 0" else
      metadata.contains "UseAT(bool): 1" && metadata.contains s!"StepLength: {step}"))
    s!"native settings mismatch {file}"
  let data ← IO.FS.readBinFile (root / (file++".bin"))
  let hdr := fmt.startsWith "hdr"
  let word := if fmt.endsWith "32" then 4 else 8
  let exponent := if hdr then 4 else 0
  let scalar := if hdr then 2*word else word
  let descriptor := 8+scalar
  let stride := 3*(2*word+(if hdr then word else 0))+2*scalar+8
  let stages := length*2*scalar
  let rows := stages + levels*descriptor
  let bytes := levels*descriptor+rowCount*stride
  require (data.size == stages+bytes) s!"native extent {file}"
  let mut previous := 0
  let mut fine : Array Nat := #[]
  let mut next := 0
  for s in [:levels] do
    let desc := stages+s*descriptor
    let first := u32 data desc
    let count := u32 data (desc+4)
    require (first == next && count > 0 && first+count < rowCount) "invalid stage bounds"
    require (equalBytes data (desc+8) (rows+(first+1)*stride-8-scalar) (word+exponent))
      "origin gate differs from first row"
    let mut raw := 0
    let mut cuts := #[]
    for j in [:count] do
      let pos := rows+(first+j)*stride
      let span := u32 data (pos+stride-8)
      let child := u32 data (pos+stride-4)
      require (span > 0 && raw+span ≤ period) "bad step length"
      if s == 0 then
        require (child == raw) "bad stage zero fallback"
        if !hdr then
          require (equalBytes data pos (2*scalar*raw) (2*word)) "raw reference mismatch"
      else
        require (child < fine.size && fine[child]! == raw &&
          equalBytes data pos (rows+(previous+child)*stride) (2*word+exponent))
          "bad composed fallback"
      cuts := cuts.push raw
      raw := raw+span
    require (raw == period) "incomplete partition"
    fine := cuts
    previous := first
    next := first+count+1
  require (next == rowCount) "unclaimed rows"
  return (bytes, v == 25 && fmt == "hdr32" && hash data == 6520966957858627019)

def readPanels (root : System.FilePath) : IO (Array Panel) := do
  let mut result := #[]
  for v in views do
    for fmt in (if v == 25 then #["hdr32","hdr64","fp32","fp64"] else #["hdr32","hdr64"]) do
      let file := s!"construction-{v}-{fmt}"
      let records ← IO.FS.lines (root / (file++".dat"))
      let counts ← IO.FS.lines (root / (file++".counts"))
      let expected := if v == 14 then 488 else if v == 5 then 245 else 244
      require (records.size == counts.size && records.size == expected)
        s!"{file} incomplete capture, expected {expected} records"
      -- Restrict the frozen uncensored observation to the matching
      -- build-local reference, row bytes and per-lane startup traces.
      -- An unfamiliar capture can still use its own conservative bounds.
      let (bytes,binaryMatches) ← nativeLayout root file v fmt
      let mut rows := #[]
      let mut trainBase := #[]
      let mut testBase := #[]
      for i in [:records.size] do
        let r ← parse records[i]!
        let nums := fields counts[i]!
        require (r.view == v && r.fmt == fmt && r.warps > 0 && r.pixels > 0 &&
          nums.extract 0 3 == #[toString r.aa,r.name,r.split]) "misaligned capture"
        let a ← (nums.extract 3 nums.size).mapM number
        if r.name == "native" then
          if r.split == "train" then trainBase := a
          if r.split == "test" then testBase := a
        let ref := if r.split == "legacy" then a else if r.split == "train" then trainBase else testBase
        let r ← checkLanes r a ref
        if r.split == "legacy" then
          let p : SIMT.Phases := ⟨r.warps,r.pt,r.ws,0,0,r.la,default⟩
          IO.println s!"View 5 {fmt} legacy {p.instructions}, attempts {r.attempts}"
        else rows := rows.push r
      for aa in (if v == 14 then #[1,4] else #[1]) do
        let rs := rows.filter (·.aa == aa)
        let trainMatch := binaryMatches && hash trainBase == 4645747184085163911
        let testMatch := binaryMatches && hash testBase == 11348542227216416071
        if v == 25 && fmt == "hdr32" then
          IO.println s!"View 25 full-tail fingerprint match train {trainMatch}, test {testMatch}"
        require (rs.size % 2 == 0 && rs.size > 0) "missing pairs"
        let mut pairs := #[]
        for i in [:rs.size/2] do
          let a := rs[2*i]!
          let b := rs[2*i+1]!
          require (a.name == b.name && a.split == "train" && b.split == "test" &&
            a.bytes == b.bytes && a.warps == 3 && b.warps == 4) "invalid split"
          pairs := pairs.push (⟨audit trainMatch rs[0]! a,audit testMatch rs[1]! b⟩ : Pair)
        let base := pairs[0]!
        require (base.train.name == "native" && base.train.bytes == bytes &&
          pairs.any (fun p => p.train.name == "grid-6-3" &&
          {p.train with name := "native"} == base.train && {p.test with name := "native"} == base.test))
          "default rebuild mismatch"
        result := result.push (⟨base,pairs⟩ : Panel)
  let names := result[0]!.rows.map (·.train.name)
  require (names.toList.eraseDups.length == names.size && names.size == 122 &&
    result.all (fun p => p.rows.map (·.train.name) == names)) "incomplete candidate grid"
  return result

-- The existing PT and traversal prices are calibrated for HDR. AT
-- returns are now explicit, so only fixed initialization and output
-- remain in the intercept. FP prices are a sensitivity scenario.
structure Prices where
  atHDR : Nat := 64
  atFP : Nat := 16
  plainPT : Nat := 48
  sector : Nat := 576
  dep : Nat := 1
  occupancy : Nat := 1
  paired : Bool := false
  deriving Inhabited

def rowInstructions (r : Record) : Nat :=
  let t := r.la
  if r.fmt.startsWith "hdr" then t.instructions else
    12*t.stages + 14*t.gates + 12*t.prepares + 18*t.deliveries + 6*t.fallbacks

def price (r : Record) (model : Prices) (upper : Bool) : Nat :=
  let hdr := r.fmt.startsWith "hdr"
  let pt := if upper then r.upper else r.pt
  let t := r.la
  let body := rowInstructions r
  let work := 450*r.warps + 11*r.ws + body +
    (if hdr then SIMT.ptPrice else model.plainPT)*pt +
    (if hdr then model.atHDR else model.atFP)*r.returns
  -- Deskewed HDR successor loads are known. Sweep the coalescing
  -- assumptions for LA, workspace and unobserved tail loads only.
  let fields := if hdr then 4 else 2
  let reads := fields*(pt-r.pt+r.ws)+t.loads
  SIMT.exposed work (r.sectors+reads*model.occupancy) (t.gates+t.stages+r.ws)
    model.sector 1 model.dep

def ppm := 1000000
def ratio (x y : Nat) := ppm*x/y
def feasible (p : Panel) (i budget : Nat) : Bool :=
  100*p.rows[i]!.train.bytes ≤ budget*p.base.train.bytes

-- When the scalar suffix is unfinished, the observed prefix alone
-- can charge hundreds of millions of LA rounds against a fraction
-- of the replaced PT. Use a separate signed, common-endpoint bound.
-- Assume equal workspace and reference-load overhead outside the
-- inclusive PT price. Never use this as an accuracy test.
def pairedCost (b r : Record) (m : Prices) : Nat :=
  let localBill := fun x : Record =>
    price {x with pt := 0, upper := 0, ws := 0, sectors := 0} m false
  let old := localBill b
  let unitPrice := 10000*(if b.fmt.startsWith "hdr" then SIMT.ptPrice else m.plainPT)
  let delta := (localBill r : Int) - old - unitPrice*r.guaranteed
  let denom := old + unitPrice*(if delta ≤ 0 then b.upper else b.pt)
  -- Round a ceiling upward. The theorem is about the unrounded bill.
  (ppm*(denom+delta).toNat+denom-1)/denom

def cost (p : Panel) (i : Nat) (m : Prices) (train upper : Bool) : Nat :=
  let get := fun x : Pair => if train then x.train else x.test
  let r := get p.rows[i]!
  let b := get p.base
  if m.paired && r.unknown > 0 then
    if r.changed+r.conflicts+r.errorFloor > 0 then ratio (price r m true) (price b m false)
    else pairedCost b r m
  else ratio (price r m upper) (price b m upper)

-- The finite minimum is also evaluated as a one-edge path problem
-- with exact table bytes. A missing feasible path is never priced as zero.
def select (p : Panel) (budget : Nat) (m : Prices) (train : Bool) : Option Nat := Id.run do
  let mut best : Option Nat := none
  for i in [:p.rows.size] do
    if feasible p i budget then
      match best with
      | none => best := some i
      | some j =>
        if cost p i m train false < cost p j m train false then best := some i
  return best

def checkMinimum (p : Panel) (budget : Nat) (m : Prices) : IO Unit := do
  let edges := (List.range p.rows.size).map fun i =>
    (⟨1,100*p.rows[i]!.train.bytes,cost p i m true false⟩ : Edge)
  let cutoff := 1 + edges.foldl (fun n e => max n e.price) 0
  let dp := solve (fun _ => edges) 1 cutoff 1 0 (budget*p.base.train.bytes)
  let direct := ((select p budget m true).map (fun i => cost p i m true false)).getD cutoff
  require (dp == direct) "DP disagreement"

abbrev Policy := Panel → Nat

def scores (ps : Array Panel) (f : Policy) (m : Prices) (train upper : Bool) :=
  views.map fun v =>
    let subset := ps.filter (·.base.train.view == v)
    (subset.foldl (fun s p => s + cost p (f p) m train upper) 0)/subset.size

def product (xs : Array Nat) (exclude : Nat) :=
  (Array.range xs.size).foldl (fun s i => if views[i]! == exclude then s else s*xs[i]!) 1

def fixed (ps : Array Panel) (budget : Nat) (m : Prices) (exclude : Nat)
    (family : String) : Option Nat := Id.run do
  let mut best : Option Nat := none
  let mut low := 0
  for i in [:ps[0]!.rows.size] do
    let candidate := ps[0]!.rows[i]!.train.name
    if candidate.startsWith family && ps.all (fun p => feasible p i budget) then
      let value := product (scores ps (fun _ => i) m true false) exclude
      if best.isNone || value < low then
        low := value
        best := some i
  return best

def report (ps : Array Panel) (label : String) (f : Policy) (m : Prices) : IO Unit := do
  let xs := scores ps f m false false
  let geo := (product xs 0).toFloat.sqrt.sqrt / 10000
  let worst := xs.foldl max 0
  let wins := (xs.filter (· < ppm)).size
  let rs := ps.map fun p => p.rows[f p]!.test
  let sum := fun (field : Record → Nat) => rs.foldl (fun n r => n + field r) 0
  let floor := rs.foldl (fun n r => max r.errorFloor n) 0
  if m.paired && rs.any (fun r => r.unknown > 0 && r.changed+r.conflicts+r.errorFloor > 0) then
    IO.println s!"{label} common endpoints refuted, projection floor {floor}, no aggregate"
    return
  IO.println s!"{label} ppm {xs}, geo {geo}%, worst {worst}, wins {wins}, changed {sum (·.changed)}, cap {sum (·.flipped)}, unknown {sum (·.unknown)} conflicts {sum (·.conflicts)} projection floor {floor}"

def compare (ps : Array Panel) (budget : Nat) (m : Prices) (detail : Bool) : IO Unit := do
  let name := fun (i : Nat) => ps[0]!.rows[i]!.train.name
  for p in ps do checkMinimum p budget m
  let adaptive := fun (p : Panel) => (select p budget m true).getD 0
  if ps.any (fun p => (select p budget m true).isNone) then
    IO.println s!"{budget}% no feasible table in at least one panel"
    return
  if let some i := fixed ps budget m 0 "" then
    report ps s!"{budget}% fixed {name i}" (fun _ => i) m
    let folds := views.map fun v => (fixed ps budget m v "").getD i
    let rotated := fun (p : Panel) => folds[views.idxOf p.base.train.view]!
    report ps s!"{budget}% rotate {folds.map name}" rotated m
  else IO.println s!"{budget}% no common fixed table"
  report ps s!"{budget}% adaptive" adaptive m
  report ps s!"{budget}% test oracle" (fun p => (select p budget m false).getD 0) m
  if detail then
    -- Exclude variants with any changed or unresolved endpoint during
    -- training. The unchanged native table remains the fallback.
    let guarded := fun (p : Panel) => (Array.range p.rows.size).foldl (fun best i =>
      let r := p.rows[i]!.train
      if feasible p i budget && r.changed == 0 && r.unknown == 0 &&
         cost p i m true false < cost p best m true false then i else best) 0
    report ps "matched training" guarded m
    -- A complete training set can reject cap flips without excluding
    -- smaller displacement changes. Fall back to native on open tails.
    let resolved := fun (p : Panel) => (Array.range p.rows.size).foldl (fun best i =>
      let r := p.rows[i]!.train
      if feasible p i budget && r.flipped == 0 && r.unknown == 0 &&
         cost p i m true false < cost p best m true false then i else best) 0
    report ps "resolved cap screen" resolved m
    let paired := {m with paired := true}
    let chosen := fun (p : Panel) => (select p budget paired true).getD 0
    for p in ps do checkMinimum p budget paired
    report ps "conditional on common endpoints for open tails" chosen paired
    let screened := fun (p : Panel) => (Array.range p.rows.size).foldl (fun best i =>
      let r := p.rows[i]!.train
      if feasible p i budget && r.flipped == 0 && r.conflicts == 0 &&
         (r.unknown == 0 || r.errorFloor == 0) &&
         cost p i paired true false < cost p best paired true false then i else best) 0
    report ps "conditional cap screen" screened paired
    for p in ps do
      let i := screened p
      let r := p.rows[i]!.test
      let invalid := r.unknown > 0 && r.changed+r.conflicts+r.errorFloor > 0
      let bill := if invalid then "refuted" else s!"{cost p i paired false false} ppm"
      IO.println s!"  {r.view} {r.fmt} AA{r.aa} {r.name} {bill} bytes {r.bytes} changed {r.changed} flips {r.flipped} unresolved {r.unknown} count error at least {r.errorFloor}"
    for p in ps do
      let i := chosen p
      let r := p.rows[i]!.test
      if r.unknown > 0 && r.changed+r.conflicts+r.errorFloor == 0 then
        IO.println s!"  {r.view} {r.fmt} {r.name} bytes {r.bytes} uniform {r.guaranteed} ppm {cost p i paired false false} open {r.unfinished}/{r.pixels}"
    for key in ["raw5","grid-3-3","grid-3-6","grid-3-6-fixed"] do
      if let some i := ps[0]!.rows.findIdx? (fun p => p.train.name == key) then
        report ps s!"{key} (unrestricted, conditional)" (fun _ => i) paired
        for p in ps do
          let r := p.rows[i]!.test
          if r.unknown > 0 then
            IO.println s!"  {r.view} {r.fmt} {key} PT projection {r.projected} error floor {r.errorFloor}"
    for family in #["grid","move","local","exchange","drop","fan","raw","partial"] do
      if let some j := fixed ps budget m 0 family then report ps (name j) (fun _ => j) m
    for p in ps do
      let r := p.rows[adaptive p]!.test
      let b := p.base.test
      let gain := p.rows.foldl (fun n x =>
        if 100*x.test.bytes ≤ budget*b.bytes then max n x.test.gain else n) 0
      IO.println s!"{b.view} {b.fmt} AA{b.aa} {r.name} bytes {b.bytes}->{r.bytes} PT {b.pt}->{r.pt} AT {b.returns}->{r.returns} LA {b.la.deliveries}->{r.la.deliveries} changed {r.changed} max {r.diff} unknown {r.unknown} max matched PT gain {gain}"
      -- Test whether a later handoff holds across the entire warp,
      -- including lanes that can become critical after the regrouping.
      let best := p.rows.foldl (fun top row =>
        if 100*row.test.bytes ≤ budget*b.bytes && row.test.guaranteed > top.guaranteed
        then row.test else top) b
      IO.println s!"  largest uniform PT saving {best.name} {best.guaranteed} passes"
    IO.println s!"adaptive cap-tail scenario {scores ps adaptive m false true}"
    for model in #[{m with sector := 0, dep := 0}, {m with sector := 2880,dep := 4,occupancy := 32},
        {m with atHDR := 32, plainPT := 24}, {m with atHDR := 128, plainPT := 96}] do
      IO.println s!"adaptive sensitivity {scores ps adaptive model false false}"
      IO.println s!"resolved screen sensitivity {scores ps resolved model false false}"
      IO.println s!"matched training sensitivity {scores ps guarded model false false}"

-- Read cross-precision counts only after the training decisions. A
-- disagreement is a warning, with no presumption that FP64 is correct.
def precision (ps : Array Panel) : IO Unit := do
  for p in ps do
    let r := p.base.test
    if !r.fmt.endsWith "32" then continue
    let wide := if r.fmt == "fp32" then "fp64" else "hdr64"
    let some q := ps.find? (fun q => q.base.test.view == r.view &&
      q.base.test.aa == r.aa && q.base.test.fmt == wide) | throw (IO.userError "missing pair")
    for which in ["native","adaptive"] do
      let pick := fun (s : Panel) => if which == "native" then s.base.test else
        s.rows[(select s 100 {} true).getD 0]!.test
      let a := (pick p).endpoints
      let b := (pick q).endpoints
      let mut changed := 0
      let mut flips := 0
      let mut openCount := 0
      for i in [:a.size] do
        if a[i]! == 0 || b[i]! == 0 then openCount := openCount+1
        else if a[i]! != b[i]! then
          changed := changed+1
          if max a[i]! b[i]! == limit r.view+1 then flips := flips+1
      IO.println s!"precision {r.view} {r.fmt} AA{r.aa} {which} changed {changed} cap {flips} unknown {openCount}"

/-! Completed, fixed-AT comparisons. The four previously inspected warps
are a separate diagnostic. Only the 16 new warps enter the view score.
No byte limit is imposed, and setup is reported as break-even headroom. -/
namespace Coverage

def candidates := #["native", "grid-3-6-fixed", "split2", "split4", "selective",
  "fallback2", "fallback4", "fallback8"]

def splits := #["repeat", "edge", "interior"]

def scenarios : Array (String × Prices) := #[
  ("central", {}), ("cached", {sector := 0, dep := 0}),
  ("scattered", {sector := 2880, dep := 4, occupancy := 32}),
  ("cheap-AT-PT", {atHDR := 32, atFP := 8, plainPT := 24}),
  ("expensive-AT-PT", {atHDR := 128, atFP := 32, plainPT := 96})]

abbrev Witnesses := Std.HashMap (Nat × Nat) Nat

-- An independent full-length witness is admitted only after agreement
-- at both precisions on the same sample. Zero remains inconclusive.
def anchors (path : System.FilePath) : IO Witnesses := do
  let lines ← IO.FS.lines path
  require (lines.size == 38) "incomplete View 25 MPIR anchors"
  let mut result : Witnesses := {}
  for i in [:19] do
    let a ← (fields lines[i]!).mapM number
    let b ← (fields lines[i+19]!).mapM number
    require (a.size == 4 && b.size == 4 && a[0]! == 256 && b[0]! == 448 &&
      a[1]! == b[1]! && a[2]! == b[2]! && a[3]! > 0 && b[3]! > 0 &&
      max a[3]! b[3]! ≤ limit 25 + 1 && !result.contains (a[1]!,a[2]!)) "bad anchor pair"
    result := result.insert (a[1]!,a[2]!) (if a[3]! == b[3]! then a[3]! else 0)
  IO.println s!"View 25 paired MPIR witnesses {result.toList.filter (·.2 != 0) |>.length}/19"
  return result

structure Audit where
  positions : Array (Nat × Nat) := #[]
  starts : Array Nat := #[]
  improved : Nat := 0
  regressed : Nat := 0
  tied : Nat := 0
  unresolved : Nat := 0
  wrongCap : Nat := 0
  worstOld : Nat := 0
  worstNew : Nat := 0
  -- Largest witness uncertainty (in updates) for which at least one
  -- strict preference of the indicated sign survives.
  betterMargin : Nat := 0
  worseMargin : Nat := 0
  first : Nat := 0
  fromSpan : Nat := 0
  toSpan : Nat := 0
  resets : Nat := 0
  cycles : Nat := 0
  saved : Nat := 0
  beyond : Nat := 0
  protectedPT : Nat := 0
  deriving Inhabited

structure Sample where
  r : Record
  audit : Audit
  deriving Inhabited

-- Check sample coordinates, first differing accepted jumps and AT loop
-- maxima. A shortened trajectory gets no credit for the missing PT
-- attempts to the old count. This diagnostic does not infer a valid orbit.
def evidence (r b : Record) (a e reference : Array Nat) (known : Witnesses) :
    IO Audit := do
  let mut s : Audit := {}
  let mut off := 0
  let mut returns := 0
  let cap := limit r.view
  let width := (if r.view == 28 then 768 else 1080)*r.aa
  let height := (if r.view == 28 then 320 else 1080)*r.aa
  let mut seen : Std.HashSet (Nat × Nat) := {}
  for w in [:r.warps] do
    let mut atPeak := 0
    let mut after := 0
    let mut pt := 0
    for j in [:32] do
      let i := w*32+j
      let k := i*9
      let x := e[k]!
      let y := e[k+1]!
      let loops := e[k+3]!
      let saved := e[k+4]!
      let first := e[k+5]!
      let u := e[k+6]!
      let v := e[k+7]!
      let start := a[off+1]!
      off := off+4+a[off+3]!
      let n := r.endpoints[i]!
      let old := b.endpoints[i]!
      require (x == reference[k]! && y == reference[k+1]! && loops == reference[k+3]! &&
        saved == reference[k+4]! && saved ≤ loops && x < width && y < height &&
        x%16 == j%16 && y%2 == j/16 && x == e[9*w*32]!+j%16 && y == e[9*w*32+1]!+j/16 &&
        !seen.contains (x,y)) "changed or malformed warp"
      seen := seen.insert (x,y)
      s := {s with positions := s.positions.push (x,y), starts := s.starts.push start}
      require (first == 0 && u+v == 0 || first > 0 && u+v > 0 &&
        first-1+u < old && first-1+v ≤ start) "bad divergent jump"
      if r.name.startsWith "fallback" then
        require (first == 0 || u == 0) "new level changed an old accepted jump"
      if first != 0 && (s.first == 0 || first < s.first) then
        s := {s with first, fromSpan := u, toSpan := v}
      if saved > 0 then s := {s with cycles := s.cycles+1}
      atPeak := max atPeak loops
      after := max after (loops-saved)
      pt := max pt (min (max n old) cap-start)
      s := {s with resets := s.resets+e[k+8]!}
      if start ≥ old then s := {s with beyond := s.beyond+1}
      let witness := known.getD (x,y) 0
      let direct := e[k+2]!
      require (direct ≤ cap+1 && (witness == 0 || direct == 0 || witness == direct))
        "inconsistent direct witnesses"
      if n != old then
        let truth := max direct witness
        if truth == 0 then
          s := {s with unresolved := s.unresolved+1}
        else
          let before := countGap old truth
          let now := countGap n truth
          s := {s with worstOld := max s.worstOld before, worstNew := max s.worstNew now}
          if before < now then
            s := {s with
              regressed := s.regressed+1
              worseMargin := max s.worseMargin ((now-before-1)/2)}
          else if now < before then
            s := {s with
              improved := s.improved+1
              betterMargin := max s.betterMargin ((before-now-1)/2)}
          else s := {s with tied := s.tied+1}
          if (n == cap+1) != (truth == cap+1) then s := {s with wrongCap := s.wrongCap+1}
    returns := returns+atPeak
    s := {s with saved := s.saved+atPeak-after, protectedPT := s.protectedPT+pt}
  require (returns == r.returns && s.protectedPT ≥ r.pt &&
    s.regressed+s.improved+s.tied+s.unresolved == r.changed) "bad AT or endpoint accounting"
  return s

def payload (line : String) (r : Record) : IO (Array Nat) := do
  let f := fields line
  require (f.extract 0 3 == #[toString r.aa,r.name,r.split]) "misaligned evidence"
  (f.extract 3 f.size).mapM number

-- A second, wider screen measures the original table only. Split the AT
-- loop after a fixed warm-up. Reconverge once before executing remainders,
-- so main and remainder maxima may belong to different lanes.
def cycleScreen (r : Record) (e : Array Nat) (nativeStep : Option Nat := none) : IO CycleLedger := do
  require ((nativeStep.isSome || (r.warps == 512 && r.unknown == 0)) && e.size == 1+3*r.pixels && e[0]! == 256)
    "incomplete delayed AT screen"
  let warm := e[0]!
  let step := nativeStep.getD (if r.view == 5 || r.view == 28 then 16045 else 116694)
  let mut off := 1
  let mut old := 0
  let mut new := 0
  let mut probes := 0
  let mut checkpoints := 0
  let mut hits := 0
  let mut hitWarps := 0
  let mut faster := 0
  for w in [:r.warps] do
    let mut peak := 0
    let mut body := 0
    let mut rest := 0
    let mut hit := false
    for _ in [:lanesInWarp r w] do
      let n := e[off]!
      let i := e[off+1]!
      let p := e[off+2]!
      off := off+3
      require (n ≤ limit r.view / step) "AT fuel overrun"
      peak := max peak n
      if i == 0 then
        require (p == 0) "missing detection point"
        body := max body n
      else
        let mark := i-p
        require (p > 0 && warm ≤ mark && mark == 2^mark.log2 && i ≤ 2*mark &&
          i ≤ n && n == limit r.view / step) "bad guarded AT cycle"
        let tail := (n-i)%p
        require (i+((n-i)/p)*p+tail == n) "AT count changed"
        body := max body i
        rest := max rest tail
        hits := hits+1
        hit := true
    old := old+peak
    new := new+body+rest
    probes := probes+(body-warm)
    if body > warm then checkpoints := checkpoints+(body.log2-warm.log2+1)
    if hit then hitWarps := hitWarps+1
    if body+rest < peak then faster := faster+1
  require (off == e.size && old == r.returns) "AT warp count mismatch"
  let label := s!"{r.view}/{r.fmt}/AA{r.aa}"
  let ledger : CycleLedger := ⟨old,new,probes,checkpoints,hitWarps⟩
  let fixed := price {r with returns := 0} {} false
  IO.println s!"cycle {label} non-AT work in 1/10000 units {fixed}"
  IO.println s!"cycle {label} {r.pixels} lanes, hits {hits} in {hitWarps} warps, cheaper warps {faster}, AT {old}->{new}, probes {probes}, checkpoints {checkpoints}"
  -- Assumed instruction equivalents. Include a loop split in every
  -- warp and a remainder division once per warp containing a match.
  let hdr := r.fmt.startsWith "hdr"
  for (labelCost,atPrice,testPrice) in #[("central",if hdr then 64 else 16,12),
      ("stress",if hdr then 32 else 8,24)] do
    let model : Prices := {atHDR := atPrice,atFP := atPrice}
    let before := ledger.before fixed atPrice
    let after := ledger.after r.warps fixed atPrice testPrice
    require (before == price r model false) "AT charge mismatch"
    IO.println s!"cycle {label} {labelCost} whole-work ppm {ratio after before}, setup headroom ppm {ratio (before-after) before}"
  return ledger

structure Wide where
  base : Record
  lanes : Array Nat
  ledger : CycleLedger

def read (root : System.FilePath) (v : Nat) (fmt : String) (known : Witnesses) :
    IO (Array Sample × Array Wide) := do
  let file := s!"construction-{v}-{fmt}"
  let records ← IO.FS.lines (root / (file++".dat"))
  let counts ← IO.FS.lines (root / (file++".counts"))
  let details ← IO.FS.lines (root / (file++".evidence"))
  let expected := (splits.size*candidates.size + (if v == 25 then 0 else 1)) *
    (if v == 14 then 2 else 1)
  require (records.size == expected && details.size == expected && counts.size == expected)
    s!"{file} expected {expected} completed records"
  let (bytes,_) ← nativeLayout root file v fmt
  let mut out := #[]
  let mut matched : Std.HashSet (Nat × Nat) := {}
  let mut wide := #[]
  let mut position := 0
  for aa in (if v == 14 then #[1,4] else #[1]) do
    let mut refCounts := #[]
    let mut refEvidence := #[]
    let mut seen : Std.HashSet (Nat × Nat) := {}
    let first := out.size
    for name in candidates do
      for j in [:splits.size] do
        let i := position
        position := position+1
        let r ← parse records[i]!
        require (r.view == v && r.fmt == fmt && r.aa == aa && r.name == name &&
          r.split == splits[j]! && r.warps == (if j == 1 then 12 else 4) &&
          r.pixels == r.warps*32 && r.unknown == 0 && r.unfinished == 0) "incomplete panel"
        let a ← payload counts[i]! r
        let e ← payload details[i]! r
        require (e.size == 9*r.pixels) "bad evidence length"
        if name == "native" then
          require (r.bytes == bytes) "native size mismatch"
          refCounts := refCounts.push a
          refEvidence := refEvidence.push e
          for k in [:r.pixels] do
            let point := (e[9*k]!,e[9*k+1]!)
            require (!seen.contains point) "overlapping validation samples"
            seen := seen.insert point
            if known.contains point then matched := matched.insert point
        let r ← checkLanes r a refCounts[j]!
        let b := if name == "native" then r else (out[first+j]! : Sample).r
        let audit ← evidence r b a e refEvidence[j]! known
        out := out.push ⟨r,audit⟩
    if v != 25 then
      let r ← parse records[position]!
      require (r.view == v && r.fmt == fmt && r.aa == aa && r.name == "native" &&
        r.split == "cycles" && r.bytes == bytes) "wrong delayed AT panel"
      let a ← payload counts[position]! r
      let base ← checkLanes r a a
      let ledger ← cycleScreen base (← payload details[position]! r)
      wide := wide.push (⟨base,a,ledger⟩ : Wide)
      position := position+1
  require (matched.size == known.size) "unmatched anchor"
  return (out,wide)

def bill (s : Sample) (m : Prices) (protect : Bool) :=
  price {s.r with upper := s.audit.protectedPT} m protect

def total (xs : Array Sample) (f : Sample → Nat) := xs.foldl (fun n x => n + f x) 0

def combined (xs : Array Sample) (name : String) (m : Prices) (protect : Bool) :=
  total (xs.filter (·.r.name == name)) (fun s => bill s m protect)

def panelRatio (xs : Array Sample) (name : String) (m : Prices) (protect : Bool) :=
  ratio (combined xs name m protect) (combined xs "native" m false)

-- Report the cost of restoring missing PT passes as a sensitivity check.
def reportPanel (xs : Array Sample) : IO Unit := do
  let b := xs[0]!.r
  let label := s!"{b.view}/{b.fmt}/AA{b.aa}"
  let fresh := xs.filter (·.r.split != "repeat")
  let base := fresh.filter (·.r.name == "native")
  let old := combined fresh "native" {} false
  let prior := xs[0]!
  IO.println s!"{label} prior AT {prior.r.returns} cycle lanes {prior.audit.cycles} removable rounds {prior.audit.saved} before overhead"
  let fixed := total base fun s =>
    10000*(450*s.r.warps + (if b.fmt.startsWith "hdr" then 64 else 16)*s.r.returns)
  IO.println s!"{label} fixed-AT ceiling ppm {ppm-ratio fixed old}, AT warp returns {total base (·.r.returns)}, cycle lanes {total base (·.audit.cycles)}, removable rounds {total base (·.audit.saved)}"
  for name in candidates do
    let rs := fresh.filter (·.r.name == name)
    let rep := (xs.filter (fun s => s.r.split == "repeat" && s.r.name == name))[0]!
    let charges := splits.map fun split =>
      panelRatio (xs.filter (·.r.split == split)) name {} false
    let s := rs[0]!
    let a := s.audit
    let divergence := if a.first == 0 then "none" else
      s!"iteration {a.first-1}, spans {a.fromSpan}->{a.toSpan}"
    IO.println s!"  {name} bytes {s.r.bytes} repeat/edge/interior ppm {charges} combined {panelRatio fresh name {} false} protected {panelRatio fresh name {} true} PT {total rs (·.r.pt)} LA {total rs (·.r.la.deliveries)} LA resets {total rs (·.audit.resets)} first edge divergence {divergence}"
    IO.println s!"    repeat changed {rep.r.changed} max {rep.r.diff} cap {rep.r.flipped} | fresh changed {total rs (·.r.changed)} cap {total rs (·.r.flipped)} max {rs.foldl (fun n t => max n t.r.diff) 0} improved {total rs (·.audit.improved)} regressed {total rs (·.audit.regressed)} tied {total rs (·.audit.tied)} unresolved {total rs (·.audit.unresolved)} past native exit {total rs (·.audit.beyond)}"
    if name != "native" then
      let worst := fun (f : Audit → Nat) => rs.foldl (fun n t => max n (f t.audit)) 0
      IO.println s!"    equivalent {512-total rs (·.r.changed)} wrong caps {total rs (·.audit.wrongCap)} largest better/worse witness radii {worst Audit.betterMargin}/{worst Audit.worseMargin}"
      IO.println s!"    max checked error {worst Audit.worstOld}->{worst Audit.worstNew}, repeat better/worse/unknown {rep.audit.improved}/{rep.audit.regressed}/{rep.audit.unresolved}, setup allowance in modeled instructions per 16 warps {(old-combined fresh name {} true)/10000}"

def score (panels : Array (Array Sample)) (name : String) (m : Prices) (protect : Bool) :=
  views.map fun v =>
    let xs := panels.filter (fun xs => xs[0]!.r.view == v)
    (xs.foldl (fun n xs => n+panelRatio xs name m protect) 0)/xs.size

def reportAll (allPanels : Array (Array Sample)) : IO Unit := do
  let panels := allPanels.map fun xs => xs.filter (·.r.split != "repeat")
  IO.println "Equal views [5,14,25,28], cost ppm. Diagnostics include changed counts."
  for name in candidates do
    let mut general := true
    let mut best := Array.replicate views.size 0
    for (scenario,m) in scenarios do
      let actual := score panels name m false
      let guarded := score panels name m true
      let geo := (product guarded 0).toFloat.sqrt.sqrt / 10000
      IO.println s!"{name} {scenario} observed {actual} protected {guarded} protected geo {geo}%"
      general := general && product guarded 0 ≤ 950000^4 && guarded.all (· ≤ 1020000)
      best := (Array.range views.size).map fun j => max best[j]! guarded[j]!
    let specialized := (Array.range views.size).filter (fun j => best[j]! ≤ 900000)
    IO.println s!"{name} cost only, general {general}, specialized {specialized.map (fun i => views[i]!)}. Use --accuracy for numerical comparisons."
  -- FP64 is a diagnostic peer. Agreement is not evidence of correctness.
  for xs in panels do
    let p := xs[0]!.r
    if !p.fmt.endsWith "32" then continue
    let peer := if p.fmt == "hdr32" then "hdr64" else "fp64"
    let some ys := panels.find? (fun ys => ys[0]!.r.view == p.view && ys[0]!.r.aa == p.aa &&
      ys[0]!.r.fmt == peer) | throw (IO.userError "missing precision peer")
    for name in candidates do
      let keys := fun (zs : Array Sample) =>
        (zs.filter (·.r.name == name)).flatMap (·.r.endpoints)
      let pairs := (keys xs).zip (keys ys)
      let changed := pairs.filter (fun (a,b) => a != b)
      let flips := changed.filter (fun (a,b) => max a b == limit p.view+1)
      IO.println s!"precision {p.view}/{p.fmt}/AA{p.aa} {name} changed {changed.size} cap {flips.size}"

def run (root : System.FilePath) (anchorFile : Option System.FilePath)
    (only : Option (Nat × String)) : IO Unit := do
  let known ← match anchorFile with
    | none => pure ({} : Witnesses)
    | some f => anchors f
  let mut panels := #[]
  for v in views do
    for fmt in (if v == 25 then #["hdr32","hdr64","fp32","fp64"] else #["hdr32","hdr64"]) do
      if only.isSome && only != some (v,fmt) then continue
      let (ss,_) ← read root v fmt (if v == 25 then known else {})
      for aa in (if v == 14 then #[1,4] else #[1]) do
        let xs := ss.filter (·.r.aa == aa)
        reportPanel xs
        panels := panels.push xs
  require (!panels.isEmpty) "unknown coverage panel"
  if only.isNone then reportAll panels

end Coverage

namespace Accuracy

open Coverage

-- Raw completed counts are stored plus one throughout the trace files.
-- The fixed validation set precedes the lines, which can overlap it.
structure Direct where
  positions : Array (Nat × Nat)
  truth : Array (Option Nat)
  lengths : Array Nat
  scan : Array (Option Nat)

def direct (root : System.FilePath) (v aa : Nat) : IO Direct := do
  let rows ← IO.FS.lines (root / s!"accuracy-{v}.txt")
  require (rows.size == (if v == 14 then 4 else 2)) "missing direct replay"
  let i := if aa == 1 then 0 else 2
  let a ← (fields rows[i]!).mapM number
  let b ← (fields rows[i+1]!).mapM number
  let cap := limit v
  let stop := if v == 14 then 1024 else if v == 28 then 32768 else cap
  require (a.size ≥ 5 && b.size == a.size && a[0]! == aa && a[1]! == cap &&
    a[2]! == stop && a[3]! ≥ 256 && b[3]! == a[3]!+192 &&
    a.extract 0 3 == b.extract 0 3) "bad direct precisions or fuel"
  let lines := a[4]!
  let head := 5+4*lines
  require (lines == (if v == 28 then 4 else 2) && head ≤ a.size &&
    a.extract 4 head == b.extract 4 head) "scan layout mismatch"
  if v == 28 then
    require (a.extract 5 head == #[256,160,256,0,256,158,256,0,384,32,256,1,414,32,256,1])
      "expected the horizontal and vertical View 28 translation pairs"
  let mut lengths := #[]
  let mut path := #[]
  for j in [:lines] do
    let k := 5+4*j
    let len := a[k+2]!
    let vert := a[k+3]!
    require (vert ≤ 1 && len > 1 && len ≤ 1080*aa) "bad scan"
    lengths := lengths.push len
    for t in [:len] do
      path := path.push (a[k]!+(1-vert)*t,a[k+1]!+vert*t)
  require (a.size == head + 3*(512+path.size)) "direct length"
  let mut pos := #[]
  let mut truth := #[]
  let mut conflicts := 0
  let mut seen : Std.HashMap (Nat × Nat) (Nat × Nat) := {}
  for j in [:512+path.size] do
    let k := head+3*j
    let p := (a[k]!,a[k+1]!)
    let pair := (a[k+2]!,b[k+2]!)
    require (p == (b[k]!,b[k+1]!) && (j < 512 || p == path[j-512]!) &&
      p.1 < (if v == 28 then 768 else 1080)*aa && p.2 < (if v == 28 then 320 else 1080)*aa &&
      seen.getD p pair == pair) "misaligned direct coordinates"
    seen := seen.insert p pair
    for n in #[pair.1,pair.2] do
      require (if stop == cap then n > 0 && n ≤ cap+1 else n ≤ stop) "invalid direct endpoint"
    if pair.1 != pair.2 then conflicts := conflicts+1
    pos := pos.push p
    truth := truth.push (pairedCount pair.1 pair.2)
  let sample := truth.extract 0 512
  let scan := truth.extract 512 truth.size
  IO.println s!"direct {v}/AA{aa} bits {a[3]!}/{b[3]!} fuel {stop} resolved {(sample.filter Option.isSome).size}/512 scan {(scan.filter Option.isSome).size}/{scan.size} precision conflicts {conflicts}"
  return ⟨pos.extract 0 512,sample,lengths,scan⟩

-- Read scan lines separately. They are not physical warps and must never
-- contribute to the cost ledger. Cross-check the fresh native and wide
-- captures before transferring the delayed-cycle costs to another table.
def scanCounts (a : Array Nat) (r : Record) : IO (Array Nat) := do
  let mut off := 0
  let mut result := #[]
  for _ in [:r.pixels] do
    require (off+4 ≤ a.size && a[off+1]! < a[off]! && a[off]! ≤ limit r.view + 1)
      "malformed scan counts"
    result := result.push (a[off]!-1)
    off := off+4+a[off+3]!
  require (off == a.size) "scan length mismatch"
  return result

def combinations (wide : Wide) (row : Record) : IO Unit := do
  let b := wide.base
  require (row.returns == b.returns && row.unknown == 0 && row.warps == b.warps &&
    row.pixels == b.pixels && (row.name != "native" || row == b)) "different AT baseline"
  for (tag,atPrice,probe) in #[("central",64,12),("stress",32,24)] do
    let m : Prices := {atHDR := atPrice}
    let fixed := fun (r : Record) => price {r with returns := 0} m false
    let base := wide.ledger.before (fixed b) atPrice
    let cycle := wide.ledger.after b.warps (fixed b) atPrice probe
    let both := wide.ledger.after b.warps (fixed row) atPrice probe
    require (base == price b m false && wide.ledger.before (fixed row) atPrice == price row m false)
      "nonadditive AT charge"
    IO.println s!"wide {b.view}/{b.fmt}/AA{b.aa} {row.name} {tag} table/cycle/both/relative-to-cycle ppm {ratio (price row m false) base}/{ratio cycle base}/{ratio both base}/{ratio both cycle} changed {row.changed} cap {row.flipped} max gap {row.diff}"

def spatial (root : System.FilePath) (xs : Array Sample) (ws : Array Wide) (d : Direct) :
    IO (Array (Array Nat)) := do
  let b := xs[0]!.r
  let file := s!"spatial-{b.view}-{b.fmt}"
  let rows ← IO.FS.lines (root / (file++".dat"))
  let counts ← IO.FS.lines (root / (file++".counts"))
  let per := candidates.size + (if b.view == 25 then 0 else 3)
  require (rows.size == per*(if b.view == 14 then 2 else 1) && counts.size == rows.size)
    "incomplete spatial export"
  let mut i := if b.aa == 1 then 0 else per
  let mut scans := #[]
  for name in candidates do
    let some s := xs.find? (·.r.name == name) | throw (IO.userError "missing candidate")
    let r ← parse rows[i]!
    require (r.name == name && r.view == b.view && r.fmt == b.fmt && r.aa == b.aa &&
      r.split == "scan" && r.warps == d.lengths.size && r.bytes == s.r.bytes &&
      r.pixels == d.scan.size && r.unknown == 0) "scan configuration mismatch"
    scans := scans.push (← scanCounts (← payload counts[i]! r) r)
    i := i+1
    if b.view != 25 && #["native","grid-3-6-fixed","fallback2"].contains name then
      let some wide := ws.find? (·.base.aa == b.aa) | throw (IO.userError "missing AT ledger")
      let w ← parse rows[i]!
      require (w.name == name && w.view == b.view && w.fmt == b.fmt && w.aa == b.aa &&
        w.split == "cycles" && w.bytes == s.r.bytes) "cycle configuration mismatch"
      let a ← payload counts[i]! w
      require (name != "native" || a == wide.lanes) "wide lane stream changed"
      combinations wide (← checkLanes w a wide.lanes)
      i := i+1
  return scans

-- The scalar evidence is kept as counts. Division and the noninferiority
-- decision use exact rationals. Only printed relative errors are rounded.
def ranks := #[50,95,99,100]

def quantiles (values : Array ℚ) : IO (Array ℚ) := do
  if values.isEmpty then return #[]
  let sorted := values.qsort (· < ·)
  ranks.mapM fun p => do
    let k := rankNeeded p values.size
    let q := sorted[k-1]!
    require ((values.filter (· < q)).size < k && k ≤ (values.filter (· ≤ q)).size)
      "invalid nearest rank"
    return q

-- Default depth 8, no rotation or auxiliary shift, before AA averaging.
-- Palette phase can amplify a tiny count change or hide a large one.
def color (cap n : Nat) : Array Nat := Id.run do
  if n == cap then return #[0,0,0]
  let stops : Array (Array Nat) := #[#[0,0,0],#[1,0,0],#[1,1,0],#[0,1,0],
    #[0,1,1],#[0,0,1],#[1,0,1],#[0,0,0]]
  let i := n/256%7
  let t := n%256+1
  return (Array.range 3).map fun c =>
    ((256-t)*(stops[i]!)[c]! + t*(stops[i+1]!)[c]!)*65535/65536

def colorGap (cap x y : Nat) :=
  ((color cap x).zip (color cap y)).foldl (fun n (a,b) => max n (countGap a b)) 0

structure Stats where
  absolute : Array ℚ
  relative : Array ℚ
  adjusted : Array ℚ
  wrongCap : Nat
  report : String
  deriving Inhabited

def metrics (cap : Nat) (pairs : Array (Nat × Nat)) : IO Stats := do
  let errors := pairs.map fun (n,t) => countGap n t
  let relative := fun (allowance : Nat) => pairs.map fun (n,t) =>
    ((countGap n t - allowance : Nat) : ℚ) / (max 1 t : Nat)
  let a ← quantiles (errors.map (fun n => (n : ℚ)))
  let r ← quantiles (relative 0)
  let adjusted ← quantiles (relative 1)
  let wrong := (pairs.filter (fun (n,t) => (n == cap) != (t == cap))).size
  let tails := #[1,10,100].map fun p =>
    (pairs.filter fun (n,t) => decide (exceedsPercent p n t)).size
  let rgb ← quantiles (pairs.map fun (n,t) => (colorGap cap n t : ℚ))
  let ppb := r.map fun x => (x.num.toNat*1000000000)/x.den
  let text := s!"n {pairs.size} abs {a} rel-ppb {ppb} >1/10/100% {tails} wrong-cap {wrong} RGB8 {rgb}"
  return ⟨a,r,adjusted,wrong,text⟩

-- Compare medians and both upper quantiles. The maximum and tail counts
-- remain visible even when they do not determine the classification.
def close (base candidate : Stats) (margin : Nat) : Bool :=
  !base.absolute.isEmpty && candidate.wrongCap ≤ base.wrongCap &&
    (Array.range 3).all fun i =>
      decide (withinMargin base.absolute[i]! (candidate.absolute[i]!-1) margin) &&
      decide (withinMargin base.relative[i]! candidate.adjusted[i]! margin)

-- A binary pass/fail can conceal a small miss or an attractive tradeoff.
-- Solve each quantile inequality in exact arithmetic and report the
-- smallest whole percentage, independently of caps and scan geometry.
def requiredMargin (b c : Stats) : IO String := do
  let mut needed := 0
  let mut binding := "none"
  for i in [:3] do
    for (tag,q,t) in #[("abs",b.absolute[i]!,c.absolute[i]!-1),
        ("relative",b.relative[i]!,c.adjusted[i]!)] do
      if t ≤ q then continue
      let key := s!"{tag}-p{ranks[i]!}"
      if q == 0 then return s!"unbounded ({key})"
      let increase := 100*(t-q)/q
      let m := (increase.num.toNat+increase.den-1)/increase.den
      require (decide (withinMargin q t m) && !decide (withinMargin q t (m-1)))
        "incorrect minimum margin"
      if needed < m then
        needed := m
        binding := key
  return s!"{needed}% ({binding})"

structure Distances where
  matched : Array Nat := #[]
  missing : Nat := 0
  worst : Nat := 0
  deriving Inhabited

-- Compare directed crossings at the same level on the same scan line.
-- Use both directions to detect lost and spurious features. A level
-- missing on one side has no finite distance and is recorded separately.
def directed (a b : Array Nat) (s : Distances) : Distances := Id.run do
  if b.isEmpty then return {s with missing := s.missing+a.size}
  let mut out := s
  for x in a do
    let d := b.foldl (fun best y => min best (countGap x y)) (countGap x b[0]!)
    out := {out with matched := out.matched.push d, worst := max out.worst d}
  return out

def crossings (a : Array Nat) (level : Nat) (rising : Bool) :=
  (Array.range (a.size-1)).filter fun i =>
    (a[i]! < level) == rising && (a[i+1]! ≥ level) == rising

def scanDistance (cap : Nat) (lengths base row : Array Nat) : Distances := Id.run do
  let levels := ((Array.range (cap.log2+1)).map (fun k => 2^k)).push cap
  let mut offset := 0
  let mut s := {}
  for n in lengths do
    let a := base.extract offset (offset+n)
    let b := row.extract offset (offset+n)
    offset := offset+n
    for k in levels do
      for up in #[false,true] do
        let old := crossings a k up
        let new := crossings b k up
        s := directed old new (directed new old s)
  return s

def summarize (s : Distances) : IO String := do
  let q ← quantiles (s.matched.map fun (n : Nat) => (n : ℚ))
  return s!"crossings {s.matched.size} sample-dist {q} unmatched {s.missing}"

def margins := #[0,5,10,25]

-- Project the PT body onto common independent endpoints. Reset and sector
-- telemetry stays as observed. Once a jump crosses the direct escape, a
-- suffix alone cannot repair it. Deny *all* PT savings for that warp.
structure Projection where
  rounds : Nat := 0
  unguarded : Nat := 0
  worstOverrun : Nat := 0
  late : Nat := 0
  unsafeWarps : Nat := 0

def project (cap : Nat) (truth old starts : Array Nat) : Projection := Id.run do
  let mut s : Projection := {}
  for w in [:truth.size/32] do
    let mut baseline := 0
    let mut peak := 0
    let mut late := 0
    for i in [32*w:32*w+32] do
      let stop := min cap (truth[i]!+1)
      baseline := max baseline (stop-old[i]!)
      peak := max peak (stop-starts[i]!)
      if starts[i]! > truth[i]! then
        late := late+1
        s := {s with worstOverrun := max s.worstOverrun (starts[i]!-truth[i]!)}
    if late > 0 then
      s := {s with late := s.late+late, unsafeWarps := s.unsafeWarps+1}
    s := {s with rounds := s.rounds+guardedRounds baseline peak late, unguarded := s.unguarded+peak}
  return s

def projectedBill (xs : Array Sample) (m : Prices) (p : Projection) :=
  let per := if xs[0]!.r.fmt.startsWith "hdr" then SIMT.ptPrice else m.plainPT
  let fixed := total xs fun s => price {s.r with pt := 0} m false
  fixed + 10000 * per * p.rounds

def counts (xs : Array Sample) := xs.flatMap fun s => s.r.endpoints.map (·-1)

-- Report the disputed pixels, including those from the earlier holdout,
-- without allowing their discrepancy-based selection to bias the ranks.
def stress (known : Witnesses) (xs : Array Sample) : IO Unit := do
  if known.isEmpty then return
  let mut pairs := #[]
  for s in xs do
    for (p,n) in s.audit.positions.zip s.r.endpoints do
      let t := known.getD p 0
      if t > 0 then pairs := pairs.push (n-1,t-1)
  let st ← metrics (limit 25) pairs
  IO.println s!"  disputed-only {st.report}"

structure Result where
  label : String
  view : Nat
  name : String
  costs : Array Nat
  decisions : Array Bool
  known : Bool
  deriving Inhabited

def evaluate (xs : Array Sample) (known : Witnesses) (d : Direct) (scans : Array (Array Nat)) :
    IO (Array Result) := do
  let b := xs[0]!.r
  let cap := limit b.view
  let label := s!"{b.view}/{b.fmt}/AA{b.aa}"
  let fresh := xs.filter (·.r.split != "repeat")
  let base := fresh.filter (·.r.name == "native")
  require (base.flatMap (·.audit.positions) == d.positions) "different direct samples"
  for (p,t) in d.positions.zip d.truth do
    let w := known.getD p 0
    require (w == 0 || t == some (w-1)) "anchor disagreement"
  let independent := d.truth.all Option.isSome
  let independentScan := d.scan.all Option.isSome
  -- A baseline proxy can diagnose differences on deep views. It can
  -- never turn an unresolved discrepancy into a validated improvement.
  let old := counts base
  let target := if independent then d.truth.filterMap id else old
  let reference := if independentScan then d.scan.filterMap id else scans[0]!
  let kind := if independent then "direct" else "native proxy"
  let source := if independentScan then "direct" else "native proxy"
  let prev ← metrics cap (old.zip target)
  let before := scanDistance cap d.lengths reference scans[0]!
  let starts := base.flatMap (·.audit.starts)
  let native := project cap target starts starts
  let mut results := #[]
  for i in [:candidates.size] do
    let name := candidates[i]!
    let rows := xs.filter (·.r.name == name)
    let ss := rows.filter (·.r.split != "repeat")
    let actual := counts ss
    let profile ← metrics cap (actual.zip target)
    let dist := scanDistance cap d.lengths reference scans[i]!
    let spatialOK := dist.missing ≤ before.missing && decide (withinPixel b.aa before.worst dist.worst)
    let equal := actual == old && scans[i]! == scans[0]!
    let tested := independent && independentScan
    let decisions := margins.map fun m =>
      if tested then spatialOK && close prev profile m else equal
    let projection := project cap target starts (ss.flatMap (·.audit.starts))
    let common := scenarios.map fun (_,m) =>
      ratio (projectedBill ss m projection) (projectedBill base m native)
    let observed := scenarios.map fun (_,m) => panelRatio fresh name m false
    let protectedCosts := scenarios.map fun (_,m) => panelRatio fresh name m true
    let costs := (Array.range scenarios.size).map fun j =>
      max protectedCosts[j]! (if independent then common[j]! else observed[j]!)
    let worst := costs.foldl max 0
    let status :=
      if !tested && !equal then "insufficient evidence"
      else if !decisions[2]! then "outside tolerance"
      else if worst ≤ 900000 then "specialized"
      else if costs[0]! ≤ 900000 then "price-sensitive"
      else "limited saving"
    let improved := ((old.zip actual).zip target).filter fun ((x,y),t) => countGap y t < countGap x t
    let worse := ((old.zip actual).zip target).filter fun ((x,y),t) => countGap x t < countGap y t
    let screen := if tested then s!"margins {decisions}" else if equal then
      "native equivalent" else "unresolved"
    IO.println s!"result {label} {name} {status} {screen} cost ppm observed {observed[0]!} protected {protectedCosts[0]!} common {common[0]!} worst {worst} bytes {ss[0]!.r.bytes}"
    IO.println s!"  {kind} {profile.report} changed {total ss (·.r.changed)}"
    let gap := ss.foldl (fun n s => max n s.r.diff) 0
    require (gap == ((old.zip actual).foldl (fun n (x,y) => max n (countGap x y)) 0))
      "incorrect rank transfer bound"
    IO.println s!"  absolute error quantile change ≤ {gap} updates for any common truth"
    if independent then
      let raw := ratio (projectedBill ss {} {projection with rounds := projection.unguarded})
        (projectedBill base {} native)
      IO.println s!"  improved/worse {improved.size}/{worse.size} minimum count margin {← requiredMargin prev profile} unguarded ppm {raw} late lanes/warps {projection.late}/{projection.unsafeWarps} worst overrun {projection.worstOverrun} PT rounds {projection.rounds}"
    let edge := panelRatio (fresh.filter (·.r.split == "edge")) name {} false
    let interior := panelRatio (fresh.filter (·.r.split == "interior")) name {} false
    IO.println s!"  scan {source} {← summarize dist} pixel-test {spatialOK} repeat changes {rows[0]!.r.changed} edge/interior observed {edge}/{interior}"
    stress known rows
    results := results.push ⟨label,b.view,name,costs,decisions,tested || equal⟩
  return results

-- Match captures without comparing uninitialized alignment bytes after
-- the four-byte exponents in the x64 HDR64 ABI. Other formats are packed.
def sameNative (root extra : System.FilePath) (v : Nat) (fmt : String) : IO Unit := do
  let old := root / s!"construction-{v}-{fmt}"
  let new := extra / s!"spatial-{v}-{fmt}"
  let a ← IO.FS.readBinFile (old.addExtension "bin")
  let b ← IO.FS.readBinFile (new.addExtension "bin")
  require (a.size == b.size && (← IO.FS.readFile (old.addExtension "train")) ==
    (← IO.FS.readFile (new.addExtension "train"))) "different training run"
  if fmt != "hdr64" then
    require (a == b) "different native tables"
    return
  let head := fields (← IO.FS.lines (old.addExtension "txt"))[0]!
  let stages := 32 * (← number head[3]!)
  let rows := stages + 24 * (← number head[6]!)
  for i in [:a.size] do
    if a[i]! == b[i]! then continue
    let k := (i-rows)%112
    -- Orbit entries pair a left-ordered x with a right-ordered y.
    -- Their exponent offsets in each 32-byte entry are 8 and 16.
    let padding := if i < stages then (i%32)/4 == 3 || (i%32)/4 == 5 else if i < rows then
      (i-stages)%24 ≥ 20 else if k < 72 then k%24 ≥ 20 else k < 104 && (k-72)%16 ≥ 12
    require padding s!"different native HDR64 field {i}"

-- The View 28 AT witness predicts an integer translation (+30,-2).
-- Compare the same cap masks on their common domain, once in place
-- and once with that predetermined translation, without fitting a shift.
def control (single dbl : Array Nat) : IO Unit := do
  require (single.size == 1024 && dbl.size == 1024) "View 28 control extent"
  let mut original := 0
  let mut translated := 0
  for (axis,start,moved,dx,dy) in #[("x",0,256,30,0),("y",512,768,0,2)] do
    let cap := limit 28
    let mask := fun (n : Nat) => n == cap
    let samples := Array.range (256-dx-dy)
    let differences := fun (pos : Nat) => (samples.filter fun i =>
      mask dbl[start+i+dy]! != mask single[pos+i]!).size
    let active := (samples.filter fun i => mask dbl[start+i+dy]!).size
    let before := differences (start+dy)
    let after := differences (moved+dx)
    original := original+before
    translated := translated+after
    IO.println s!"View 28 {axis} control cap {active}/{samples.size} disagreement in-place/shifted {before}/{after}"
  require (translated < original) "View 28 control failed, check the viewport pitch and AT initialization"

def overall (results : Array Result) : IO Unit := do
  for name in candidates do
    let rs := results.filter (·.name == name)
    require (rs.size == 12) "missing accuracy panel"
    let mut viable := true
    for j in [:scenarios.size] do
      let costs := views.map fun v =>
        let parts := rs.filter (·.view == v)
        (parts.foldl (fun n r => n+r.costs[j]!) 0)/parts.size
      viable := viable && costs.all (· ≤ 1020000) && product costs 0 ≤ 950000^4
      IO.println s!"overall {name} {scenarios[j]!.1} [5,14,25,28] {costs} geo {(product costs 0).toFloat.sqrt.sqrt/10000}%"
    let pending := rs.filter (fun r => !r.known)
    let robust := rs.filter (fun r => r.decisions[2]! && r.costs.all (· ≤ 900000))
    IO.println s!"decision {name} general {viable && rs.all (·.decisions[2]!)} specialized {robust.map (·.label)} unresolved {pending.map (·.label)}"

def run (root extra anchorsFile : System.FilePath) : IO Unit := do
  let anchors25 ← anchors anchorsFile
  IO.println "Nearest ranks [50,95,99,100], tolerance margins [0,5,10,25]%, lower cost ppm is better."
  let mut results := #[]
  let mut control32 := #[]
  for v in #[5,25,14,28] do
    let known := if v == 25 then anchors25 else {}
    for fmt in (if v == 25 then #["hdr32","hdr64","fp32","fp64"] else #["hdr32","hdr64"]) do
      let (ss,ws) ← read root v fmt known
      sameNative root extra v fmt
      for aa in (if v == 14 then #[1,4] else #[1]) do
        let xs := ss.filter (·.r.aa == aa)
        let d ← direct extra v aa
        let scans ← spatial extra xs ws d
        if v == 28 then
          if fmt == "hdr32" then control32 := scans[0]! else control control32 scans[0]!
        results := results ++ (← evaluate xs known d scans)
  overall results

end Accuracy

namespace Trade

open Coverage Accuracy

-- Training is always the original 16 warps. The second grid offsets the
-- samples within each cell. Keep center stress warps outside both grids.
def tiles (split : String) : Array (Nat × Nat) := Id.run do
  if split == "center" then return #[(528,538),(544,540)]
  let mut a := #[]
  for outer in #[true,false] do
    for j in [:4] do
      for i in [:4] do
        if (i == 0 || i == 3 || j == 0 || j == 3) == outer then
          let tile := fun (k size : Nat) =>
            if split == "sample" then (2*k+1)*size/8 else (4*k+1+2*(k%2))*size/16
          a := a.push (16*tile i 67,2*tile j 540)
  return a

def positions (split : String) :=
  (tiles split).flatMap fun (x,y) => (Array.range 32).map fun i => (x+i%16,y+i/16)

-- The direct file contains both grids of interest for independent
-- validation (16 viewport warps, two center warps) then four lines.
def reference (root : System.FilePath) (split : String) : IO Direct := do
  if split == "sample" then
    let d ← direct root 25 1
    require (d.positions == positions split) "unexpected discovery sample"
    return d
  let lines ← IO.FS.lines (root / "validation-25.txt")
  require (lines.size == 2) "expected two direct runs"
  let a ← (fields lines[0]!).mapM number
  let b ← (fields lines[1]!).mapM number
  let loc := positions "holdout" ++ positions "center"
  let mut points := loc
  for (x,y,vertical) in #[(524,540,false),(540,524,true),(256,136,false),(810,796,true)] do
    for i in [:32] do
      points := points.push (if vertical then (x,y+i) else (x+i,y))
  require (a.size == 2+3*points.size && b.size == a.size && a[0]! == 256 && b[0]! == 448 &&
    a[1]! == limit 25 && b[1]! == limit 25) "wrong validation extent or cap"
  let mut seen : Std.HashMap (Nat × Nat) (Nat × Nat) := {}
  let mut truth := #[]
  for i in [:points.size] do
    let k := 2+3*i
    let p := points[i]!
    let pair := (a[k+2]!,b[k+2]!)
    require (p == (a[k]!,a[k+1]!) && p == (b[k]!,b[k+1]!) &&
      seen.getD p pair == pair && max pair.1 pair.2 ≤ limit 25+1) "invalid direct pair"
    if i < loc.size then
      require (!seen.contains p && !(positions "sample").contains p) "validation overlap"
    seen := seen.insert p pair
    truth := truth.push (pairedCount pair.1 pair.2)
  let first := if split == "holdout" then 0 else 512
  let last := if split == "holdout" then 512 else 576
  return ⟨loc.extract first last, truth.extract first last, #[32,32,32,32],
    truth.extract 576 truth.size⟩

structure Observation where
  row : Record
  starts : Array Nat
  resets : Nat
  scan : Array Nat
  deriving Inhabited

def settings : Array String := Id.run do
  let mut result := #["native"]
  for first in #[3,2,4] do
    for upper in #[6,5,4,3,2,1] do
      for scale in #[24,25,26,28,30] do
        result := result.push s!"g-{first}-{upper}-{scale}-{scale}"
  return result

def readStudy (mode fmt split : String) (root : System.FilePath) (d : Direct) :
    IO (Array Observation) := do
  let file := s!"{mode}-25-{fmt}"
  let (bytes,_) ← nativeLayout root file 25 fmt
  let rows ← IO.FS.lines (root / (file++".dat"))
  let counts ← IO.FS.lines (root / (file++".counts"))
  let details ← IO.FS.lines (root / (file++".resets"))
  let width := if mode == "validate" then 3 else 2
  require (rows.size == counts.size && rows.size == width*details.size && details.size > 1 &&
    (mode != "search" || settings.size == details.size)) "incomplete View 25 study"
  let mut base := #[]
  let mut out := #[]
  let mut seen : Std.HashSet String := {}
  for j in [:details.size] do
    let i := width*j + (if split == "center" then 1 else 0)
    let recData ← parse rows[i]!
    let key := recData.name
    let rs := fields details[j]!
    let check := fun (r : Record) => r.view == 25 && r.fmt == fmt && r.aa == 1 &&
      r.name == key && r.returns == 0 && r.unknown == 0 && r.unfinished == 0
    require (check recData && recData.split == split && recData.pixels == d.truth.size &&
      recData.warps*32 == recData.pixels && rs.size == width && rs[0]! == key &&
      !seen.contains key && (mode != "search" || key == settings[j]!)) "unpaired study row"
    seen := seen.insert key
    let a ← payload counts[i]! recData
    if j == 0 then
      require (key == "native" && recData.bytes == bytes) "missing native cost"
      base := a
    let r ← checkLanes recData a base
    let mut off := 0
    let mut starts := #[]
    for _ in [:r.pixels] do
      starts := starts.push a[off+1]!
      off := off+4+a[off+3]!
    let s := width*(j+1)-1
    let scan ← parse rows[s]!
    require (check scan && scan.split == "scan" && scan.pixels == d.scan.size &&
      scan.bytes == r.bytes && scan.warps == d.lengths.size) "misaligned scan"
    let sc ← scanCounts (← payload counts[s]! scan) scan
    let resets ← number rs[if split == "center" then 2 else 1]!
    out := out.push (⟨r,starts,resets,sc⟩ : Observation)
  return out

-- Compute measured, common-endpoint and guarded common-endpoint bills
-- in the same units. Record the withheld rounds separately by warp.
def costAt (o : Observation) (m : Prices) (rounds : Nat) :=
  price {o.row with pt := 0} m false + 10000 * SIMT.ptPrice * rounds

structure Point where
  name : String
  measured : Nat
  common : Nat
  charged : Nat
  worst : Nat
  count10 : Bool
  spatial : Bool
  missing : Nat
  distance : Nat
  stats : Stats
  late : Nat
  deriving Inhabited

def values (a : Array Nat) (d : Array (Option Nat)) : Array (Nat × Nat) :=
  (a.zip d).filterMap (fun (n,t) => t.map fun q => (n,q))

def numbers (o : Observation) := o.row.endpoints.map (·-1)

-- TSV is the native checker's detailed output, preserving dominated
-- candidates and the higher-cost scenarios. Costs are ratios in ppm.
def evaluateOne (fmt split : String) (d : Direct) (b o : Observation)
    (old : Stats) (before : Distances) (out : IO.FS.Handle) : IO Point := do
  let r := o.row
  let key := r.name
  let actual := numbers o
  let s ← metrics (limit 25) (values actual d.truth)
  let known := d.truth.all Option.isSome
  let knownScan := d.scan.all Option.isSome
  let countsOK := known && (Array.range 3).all (fun i =>
    decide (withinMargin old.absolute[i]! (s.absolute[i]!-1) 10) &&
    decide (withinMargin old.relative[i]! s.adjusted[i]! 10))
  let dist := scanDistance (limit 25) d.lengths
    (if knownScan then d.scan.filterMap id else b.scan) o.scan
  let spatial := known && knownScan && s.wrongCap ≤ old.wrongCap && dist.missing ≤ before.missing &&
    decide (withinPixel 1 before.worst dist.worst)
  let truth := if known then d.truth.filterMap id else numbers b
  let native := project (limit 25) truth b.starts b.starts
  let p := project (limit 25) truth b.starts o.starts
  let bills := scenarios.map fun (_,m) =>
    let common := costAt b m native.rounds
    (ratio (price r m false) (price b.row m false),
     ratio (costAt o m p.unguarded) common, ratio (costAt o m p.rounds) common)
  let (raw,free,charge) := bills[0]!
  let worst := bills.foldl (fun v a => max v a.2.2) 0
  let mut withheld := #[]
  let mut without := #[]
  for w in [:r.warps] do
    let cut := fun (a : Array Nat) => a.extract (w*32) (w*32+32)
    let x := project (limit 25) (cut truth) (cut b.starts) (cut o.starts)
    withheld := withheld.push (x.rounds-x.unguarded)
    without := without.push (ratio (costAt o {} (p.rounds-(x.rounds-x.unguarded)))
      (costAt b {} native.rounds))
  require (withheld.foldl (·+·) 0 == p.rounds-p.unguarded &&
    costAt o {} r.pt == price r {} false) "inconsistent guarded charge"
  let minimum ← if known then requiredMargin old s else pure "incomplete"
  let mark := fun (resolved pass : Bool) => if resolved then toString pass else "unknown"
  let row := [fmt,split,key,toString raw,toString free,toString charge,toString worst,
    mark known countsOK,minimum,mark (known && knownScan) spatial,
    toString ((d.truth.filter Option.isSome).size),toString ((d.scan.filter Option.isSome).size),
    s.report,← summarize dist,toString r.bytes,toString r.la.deliveries,toString r.pt,
    toString o.resets,toString r.resets,toString p.late,toString p.unsafeWarps,
    toString p.worstOverrun,toString withheld,toString without,toString bills]
  out.putStrLn (String.intercalate "\t" row)
  return ⟨key,raw,free,charge,worst,countsOK,spatial,dist.missing,dist.worst,s,p.late⟩

def rankBy (points : List Point) (metric : Point → ℚ) : List Point :=
  points.mergeSort fun a b =>
    if metric a != metric b then metric a < metric b
    else if a.charged != b.charged then a.charged < b.charged else a.name ≤ b.name

def pareto (points : List Point) (err : Point → ℚ) :=
  rankBy (frontier (fun x => ⟨x.charged,err x⟩) points) (fun x => x.charged)

-- Select independently on training data. Use complementary objectives,
-- then the fastest remaining settings if two minima coincide. A setting
-- with exactly the same measured trajectory does not consume two slots.
def representatives (xs : List Point) : List Point := Id.run do
  let mut result : List Point := []
  let mut pool := xs.filter (·.name != "native")
  let objectives : List (Point → ℚ) := [
    fun x => x.charged, fun x => x.measured, fun x => x.stats.relative[2]!,
    fun x => x.stats.absolute[1]!, fun x => x.missing * 1024 + x.distance,
    fun x => x.worst]
  for f in objectives do
    let some best := (rankBy pool f).head? | break
    result := result ++ [best]
    pool := pool.filter fun p => p.name != best.name &&
      !(p.charged == best.charged && p.measured == best.measured &&
        p.stats.absolute == best.stats.absolute && p.stats.relative == best.stats.relative &&
        p.missing == best.missing && p.distance == best.distance)
  return result

def magnitude (s : String) : IO ℚ := do
  let a := (s.splitOn "e").toArray
  let m := (a[0]!.splitOn ".").toArray
  require (a.size ≤ 2 && m.size ≤ 2) "bad decimal"
  let exponent := if a.size == 1 then "0" else a[1]!.replace "+" ""
  let some e := exponent.toInt? | throw (IO.userError "invalid exponent")
  require (e.natAbs ≤ 400) "non-finite magnitude"
  let f := m[1]?.getD ""
  let n ← number (m[0]!++f)
  return (n : ℚ)*10^e.toNat/10^((-e).toNat+f.length)

-- The validation set is frozen before reading any of its counts.
-- Include the leaders of the requested subgroups as well as the
-- unconditional speed leaders, retaining candidates that miss 10%.
def finalists (ps : List Point) : List Point := Id.run do
  let xs := ps.filter (·.name != "native")
  let metric := fun (p : Point) => (p.charged : ℚ)
  let cost := rankBy xs metric
  let subsets := [cost,rankBy xs (fun p => p.measured),
    cost.filter (·.count10),cost.filter (·.spatial),
    cost.filter (fun p => p.spatial && p.count10),
    cost.filter (fun p => p.spatial && !p.count10)]
  let short := subsets.filterMap List.head? ++ representatives ps ++ cost
  let mut choices : List Point := []
  for p in short do
    if choices.length == 6 then break
    if choices.any (fun q => p.charged == q.charged && p.measured == q.measured &&
      p.stats.absolute == q.stats.absolute && p.stats.relative == q.stats.relative &&
      p.missing == q.missing && p.distance == q.distance) then continue
    choices := choices ++ [p]
  return choices

-- Explain how much of the precision gap is associated with the
-- first row decision that differs. Records are in paired order.
def explain (path : System.FilePath) : IO Unit := do
  let rows ← IO.FS.lines (path / "rounding-25.txt")
  let out ← IO.FS.Handle.mk (path / "rounding-25.tsv") .write
  out.putStrLn (String.intercalate "\t" ["x","y","direct_count","target","group",
    "handoff32","handoff64","first_difference_index","bits","jump_index","begin","stage",
    "slot","reference_start","length","rebase","z_margin","c_margin","delta_in","delta_out",
    "incoming","propagated","omission","reference_and_offset","coefficients","evaluation",
    "total","largest_contribution"])
  let mut pair := #[]
  let mut formats : Std.HashSet String := {}
  let mut pairs := 0
  let mut rowsSeen := 0
  let mut first := 0
  let mut target := false
  let mut small := false
  let mut late := false
  let mut stamp := ""
  let mut seen : Std.HashSet (Nat × Nat × Nat) := {}
  let mut counters : Std.HashMap String Nat := {}
  let mut change := #[]
  let mut errors := 0
  for line in rows do
    let f := fields line
    let key := f[0]!
    if key == "pair" then
      require (f.size == 11) "incomplete path pair"
      let x ← number f[1]!
      let y ← number f[2]!
      let t ← number f[3]!
      let u ← number f[6]!
      let v ← number f[7]!
      first ← number f[10]!
      let index ← number f[5]!
      require (index == pairs%2 && x < 1080 && y < 1080 && !seen.contains (x,y,index) &&
        (pairs == 0 || formats.size == 2) && (index == 0 || pair.extract 1 5 == f.extract 1 5))
        "duplicate or unpaired diagnostic"
      pair := f
      formats := {}
      seen := seen.insert (x,y,index)
      pairs := pairs+1
      target := f[4]! == "1"
      small := index == 1
      late := u > t || v > t
      stamp := (if small then "grid" else "native") ++
        (if late then "/overrun" else if target then "/disputed" else "/controls")
      change := #[]
      for label in #["samples", if u == v then "same handoff" else "different handoff",
                     if first == 18446744073709551615 then "same decisions" else "changed decisions"] do
        let k := stamp ++ " " ++ label
        counters := counters.insert k (counters.getD k 0+1)
    else
      require (pairs > 0 && (f[1]! == "32" || f[1]! == "64")) "missing diagnostic pair"
      if key == "deny" || key == "skip" then
        require (f.size == (if key == "skip" then 5 else 9)) "gate detail"
        if (← number f[2]!) == first then
          let k := stamp ++ " first divergence " ++ f[1]! ++ " " ++
            (if key == "deny" then f[6]! else "skip")
          counters := counters.insert k (counters.getD k 0+1)
        continue
      require (key == "row" && f.size == 21) "bad checkpoint extent"
      let narrow := f[1]! == "32"
      require (f[2]! == pair[if narrow then 6 else 7]! &&
        (← number f[3]!) < (← number pair[if narrow then 8 else 9]!)) "inconsistent replay"
      formats := formats.insert f[1]!
      rowsSeen := rowsSeen+1
      let j ← number f[3]!
      if j == first then
        if !change.isEmpty && change[4]! == f[4]! && change[5]! == f[5]! &&
            change[6]! == f[6]! && change[8]! == f[8]! && change[9]! != f[9]! then
          let k := stamp ++ " first divergence reset"
          counters := counters.insert k (counters.getD k 0+1)
        change := f
      -- Blank residuals are unavailable after escape. A blank index
      -- denotes identical accepted paths in the two formats.
      let columns := pair.extract 1 5 ++ #[stamp,pair[6]!,pair[7]!,
        if first == 18446744073709551615 then "" else pair[10]!,f[1]!] ++
        (f.extract 3 21).map fun value => if value == "-1" then "" else value
      if f[15]! == "-1" then
        out.putStrLn (String.intercalate "\t" (columns.push "unavailable").toList)
        continue
      -- The MPIR diagnostics are rounded to binary64 for printing. Parse
      -- their decimal strings as rationals before comparing magnitudes.
      let parts ← (f.extract 14 21).mapM magnitude
      let sum := (parts.extract 1 6).foldl (·+·) 0
      require (parts[6]! * 1000000 ≤ 1000001 * sum + 1/(10:ℚ)^110)
        "component envelope mismatch"
      let labels := #["incoming","omitted","reference","coefficient","evaluation"]
      let best := (Array.range 5).foldl (fun i k =>
        if parts[i+1]! < parts[k+1]! then k else i) 0
      out.putStrLn (String.intercalate "\t" (columns.push labels[best]!).toList)
      if j == 0 || (j+1 == first && first > 1) then
        let group := if j == 0 then " initial " else " before divergence "
        let k := stamp ++ group ++ f[1]! ++ " " ++ labels[best]!
        counters := counters.insert k (counters.getD k 0+1)
      errors := errors+1
  require (pairs > 0 && pairs%4 == 0 && formats.size == 2 && errors > 0)
    "empty or incomplete precision replay"
  out.flush
  IO.println s!"{pairs/2} pixels, {rowsSeen} checkpoints, {errors} finite comparisons"
  for k in counters.keys.toArray.qsort (· < ·) do IO.println s!"{k} {counters.getD k 0}"

def analyze (mode fmt split : String) (root oracle : System.FilePath)
    (grid : Option System.FilePath) : IO Unit := do
  let d ← reference oracle split
  let data ← readStudy mode fmt split root d
  let base := data[0]!
  let mut allRows := data
  if let some path := grid then
    let initial ← readStudy "search" fmt split path d
    require (initial[0]!.row == base.row && initial[0]!.starts == base.starts &&
      initial[0]!.scan == base.scan) "native trajectory changed during refinement"
    allRows := initial ++ data.extract 1 data.size
  let file := s!"{mode}-{fmt}-{split}"
  let complete := d.truth.all Option.isSome && d.scan.all Option.isSome
  let observed ← metrics (limit 25) (values (numbers base) d.truth)
  let refScan := if d.scan.all Option.isSome then d.scan.filterMap id else base.scan
  let before := scanDistance (limit 25) d.lengths refScan base.scan
  let mut results := #[]
  let out ← IO.FS.Handle.mk (root / (file++".tsv")) .write
  out.putStrLn (String.intercalate "\t" ["format","sample","table","observed_ppm","common_ppm",
    "guarded_ppm","worst_guarded_ppm","count10","minimum_margin","spatial","known",
    "known_scan","errors_p50_p95_p99_max","crossings","bytes","LA_warp_jumps","PT_warp_rounds",
    "LA_lane_resets","PT_lane_resets","late_lanes","late_warps","worst_overrun","held_rounds_by_warp",
    "guarded_ppm_waiving_one_warp","scenarios_observed_common_guarded"])
  for o in allRows do
    results := results.push (← evaluateOne fmt split d base o observed before out)
  out.flush
  IO.println s!"{file} {results.size} observations, complete {complete}, scenario order {scenarios.map Prod.fst}"
  if !complete then
    IO.println "Unresolved witnesses. Projections use native endpoints for incomplete panels. No ranking."
    return
  let ps := results.toList
  let relative := pareto ps (fun p => p.stats.relative[2]!)
  let absolute := pareto ps (fun p => p.stats.absolute[1]!)
  let spatial := pareto ps (fun p => p.missing * 1024 + p.distance)
  let front ← IO.FS.Handle.mk (root / (file++".frontier.tsv")) .write
  front.putStrLn "axis\ttable\tguarded_ppm\tobserved_ppm\tabs95\trel99_ppb\tmissing\tmax_pixels\tcount10\tspatial"
  for (tag,curve) in [("relative99",relative),("absolute95",absolute),("location",spatial)] do
    IO.println s!"{tag} frontier {curve.map (·.name)}"
    for p in curve do
      let r := p.stats.relative[2]!
      front.putStrLn s!"{tag}\t{p.name}\t{p.charged}\t{p.measured}\t{p.stats.absolute[1]!}\t{r.num.toNat * 1000000000/r.den}\t{p.missing}\t{p.distance}\t{p.count10}\t{p.spatial}"
  let tested := ps.filter (·.name != "native")
  let exceptions := tested.filter (fun p => p.spatial && !p.count10)
  for (tag,group) in [("all",tested),("count10",tested.filter (·.count10)),
      ("spatial",tested.filter (·.spatial)),("spatial exceptions",exceptions)] do
    let fastest := (rankBy group (fun p => p.measured)).head?.map (·.name)
    let ordered := rankBy group (fun p => p.charged)
    IO.println s!"{tag} n={group.length} fastest observed {fastest} guarded {(ordered.take 3).map (fun p => (p.name,p.charged))}"
  IO.FS.writeFile (root / (file++".exceptions.txt"))
    (String.intercalate "\n" ((rankBy exceptions (fun p => p.charged)).map (·.name)) ++ "\n")
  if split == "sample" then
    let six := if mode == "refine" then finalists ps else representatives ps
    require (six.length == 6) "insufficient independent settings"
    IO.println s!"selected {six.map (·.name)}"
    IO.FS.writeFile (root / (file++".choices")) (String.intercalate "\n" (six.map (·.name)) ++ "\n")

def run (mode fmt : String) (root oracle : System.FilePath) (grid : Option System.FilePath) :
    IO Unit := do
  require (#["hdr32","hdr64"].contains fmt && #["search","refine","validate"].contains mode &&
    grid.isSome == (mode == "refine")) "bad View 25 tradeoff command"
  for split in (if mode == "validate" then #["holdout","center"] else #["sample"]) do
    analyze mode fmt split root oracle grid

-- Freeze the union of missed exits and discrepancy-selected anchors.
-- Keep an equally large, evenly spaced control sample disjoint.
def probeList (single dbl oracle output : System.FilePath) : IO Unit := do
  let d ← reference oracle "sample"
  let mut targets ← anchors (oracle / "anchors-25.txt")
  let mut controls := #[]
  let mut stream := #[]
  for (fmt,path) in #[("hdr32",single),("hdr64",dbl)] do
    let file := path / s!"search-25-{fmt}.counts"
    let rows ← IO.FS.lines file
    require (rows.size == 182) "incomplete search"
    let a := fields rows[2]!
    require (a.extract 0 3 == #["1","g-3-6-24-24","sample"]) "missing reference setting"
    let starts ← (a.extract 3 a.size).mapM number
    let mut i := 0
    for j in [:512] do
      let some t := d.truth[j]! | throw (IO.userError "unresolved probe")
      if starts[i+1]! > t then targets := targets.insert d.positions[j]! (t+1)
      i := i+4+starts[i+3]!
    require (i == starts.size) "probe stream mismatch"
  for ((x,y),n) in targets.toList do
    require (n > 0) "missing anchor"
    stream := stream.push s!"{x} {y} {n-1} 1"
  for j in [:512] do
    if targets.contains d.positions[j]! then continue
    let (x,y) := d.positions[j]!
    let some n := d.truth[j]! | throw (IO.userError "missing control")
    controls := controls.push s!"{x} {y} {n} 0"
  for i in [:targets.size] do
    stream := stream.push controls[i*controls.size/targets.size]!
  IO.println s!"{targets.size} target pixels and {targets.size} controls"
  IO.FS.writeFile (output / "probes-25.txt") (String.intercalate "\n" stream.toList ++ "\n")

-- Bundle all comparisons in one offline, sortable plot. Never promote
-- incomplete projections into the interactive ranking.
def report (r32 r64 v32 v64 output : System.FilePath) : IO Unit := do
  let mut rows := #[]
  -- The renderer consumes copies of the selected names. Require identical
  -- unions in all four held-out panels, even when the selectors overlap.
  let mut expected := #["native","g-3-6-24-24"]
  for (fmt,r) in #[("hdr32",r32),("hdr64",r64)] do
    let choices ← IO.FS.lines (r / s!"refine-{fmt}-sample.choices")
    require (choices.size == 6 && choices.toList.eraseDups.length == 6) "invalid shortlist"
    for name in choices do
      if !expected.contains name then expected := expected.push name
  for (fmt,r,v) in #[("hdr32",r32,v32),("hdr64",r64,v64)] do
    for (mode,split,path) in #[("refine","sample",r),("validate","holdout",v),
                               ("validate","center",v)] do
      let lines ← IO.FS.lines (path / s!"{mode}-{fmt}-{split}.tsv")
      require (lines.size > 2) "empty comparison"
      let mut names := #[]
      for line in lines.extract 1 lines.size do
        let a := (line.splitOn "\t").toArray
        require (a.size == 25 && a[0]! == fmt && a[1]! == split && a[7]! != "unknown" &&
          a[9]! != "unknown") "incomplete panel"
        names := names.push a[2]!
        rows := rows.push ((line.replace "&" "&amp;").replace "<" "&lt;")
      require (names[0]! == "native" && names.toList.eraseDups.length == names.size &&
        (split == "sample" || names == expected)) "unpaired finalists"
  let layout := include_str "View25Trade.html"
  IO.FS.writeFile output (layout.replace "__LA_ROWS__" (String.intercalate "\n" rows.toList))
  IO.println s!"{rows.size} comparisons in {output}"

/-- Power-of-two contours can all miss the sampled detail. Choose three
levels per line from the direct counts only. Flat lines contribute no
locations. Compare both directions without joining adjacent lines. -/
def localDistance (lengths truth row : Array Nat) : Nat × Distances := Id.run do
  let mut start := 0
  let mut s : Distances := {}
  let mut lines := 0
  for n in lengths do
    let a := truth.extract start (start+n)
    let b := row.extract start (start+n)
    start := start+n
    let sorted := a.qsort (· < ·)
    if n < 2 || sorted[0]! == sorted[n-1]! then continue
    lines := lines+1
    let mut last := sorted[0]!
    for k in [1:4] do
      let threshold := sorted[n*k/4]!
      if threshold == last then continue
      last := threshold
      for up in #[true,false] do
        let x := crossings a threshold up
        let y := crossings b threshold up
        s := directed x y (directed y x s)
  return (lines,s)

/-- Explore one fixed table with a uniform LA iteration cap per 16 by 2
tile. Select by coordinates only. The direct counts are used for scoring.
A scan line can cross several physical tiles. -/
def capped (radius : Nat) (pos : Nat × Nat) : Bool :=
  decide (radius ≤ FastTail.distance pos.1 pos.2)

def scanLocations : Array (Nat × Nat) := Id.run do
  let mut a := #[]
  for (x,y,vertical) in #[(524,540,false),(540,524,true),(256,136,false),(810,796,true)] do
    for i in [:32] do
      a := a.push (if vertical then (x,y+i) else (x+i,y))
  return a

def routing (fmt : String) (root oracle : System.FilePath) : IO Unit := do
  for split in #["holdout","center"] do
    let d ← reference oracle split
    require (d.truth.all Option.isSome && d.scan.all Option.isSome) "unresolved routing witness"
    let obs ← readStudy "validate" fmt split root d
    let b := obs[0]!
    let get := fun (name : String) => do
      let some o := obs.find? (fun x => x.row.name == name)
        | throw (IO.userError s!"missing routing observation {name}")
      pure o
    let full ← get "g-2-5-24-24"
    let short ← get "g-2-5-24-24cap10"
    require (full.row.bytes == short.row.bytes && scanLocations.size == d.scan.size)
      "routing layout mismatch"
    let cap := limit 25
    let truth := d.truth.filterMap id
    let old ← metrics cap (values (numbers b) d.truth)
    let before := scanDistance cap d.lengths (d.scan.filterMap id) b.scan
    let base := project cap truth b.starts b.starts
    let (lines,localBase) := localDistance d.lengths (d.scan.filterMap id) b.scan
    IO.println s!"{fmt} {split} native {old.report} {← summarize before}"
    IO.println s!"quartiles nonflat {lines} {← summarize localBase}"
    for radius in #[0,96,256,416,544] do
      let route := capped radius
      let mix := fun (pos : Array (Nat × Nat)) (f : Observation → Array Nat) =>
        let x := f full
        let y := f short
        (Array.range pos.size).map fun i => if route pos[i]! then y[i]! else x[i]!
      let count := (d.positions.filter route).size
      for w in [:b.row.warps] do
        let loc := d.positions.extract (32*w) (32*w+32)
        require (loc.all (fun p => route p == route loc[0]!)) "nonuniform vote"
      let stats ← metrics cap (values (mix d.positions numbers) d.truth)
      let dist := scanDistance cap d.lengths (d.scan.filterMap id) (mix scanLocations (·.scan))
      let spatial := stats.wrongCap ≤ old.wrongCap && dist.missing ≤ before.missing &&
        decide (withinPixel 1 before.worst dist.worst)
      let p := project cap truth b.starts (mix d.positions (·.starts))
      -- Only aggregate LA and reset/sector totals were captured. For a
      -- mixed grid charge both complete fixed bills as an upper bound.
      -- The lower bound retains only PT. Neither predicts device time.
      let estimates := scenarios.map fun (_,m) =>
        let control := costAt b m base.rounds
        let mixed := 0 < count && count < truth.size
        let fixed := (if count < truth.size then costAt full m 0 else 0) +
          (if count > 0 then costAt short m 0 else 0)
        let body := 10000*SIMT.ptPrice*p.rounds
        let upper := ratio (fixed+body) control
        (if mixed then ratio body control else upper,upper)
      let margin ← requiredMargin old stats
      let worst := estimates.foldl (fun x t => max x t.2) 0
      let label := s!"{fmt} {split} radius {radius} capped {count/32} of {b.row.warps}"
      let work := s!"guarded {estimates[0]!} worst {worst} late {p.late}"
      let tag := if dist.matched.isEmpty then "unresolved" else toString spatial
      let (_,detail) := localDistance d.lengths (d.scan.filterMap id) (mix scanLocations (·.scan))
      IO.println s!"{label} {work} ok {close old stats 10} {margin} spatial {tag} {stats.report} {← summarize dist}"
      IO.println s!"quartiles {← summarize detail}"

end Trade

namespace Screening
open Coverage

/-- First and second HDR components have opposite storage orders. Decode
the IEEE bin as well as the signed explicit exponent. A zero has no bin.
Native dumps are little endian. Reject infinities and subnormal mantissas. -/
def bin (data : ByteArray) (i : Nat) (wide hdr second : Bool) : IO Int := do
  let bytes := if wide then 8 else 4
  let m := if hdr && second then i+bytes else i
  let high := u32 data (m+bytes-4) % 2^31
  if high == 0 && (!wide || u32 data m == 0) then return -2^32
  let raw : Nat := high / (if wide then 2^20 else 2^23)
  let bias : Nat := if wide then 1023 else 127
  require (raw > 0 && raw ≤ 2*bias) "unsupported reference mantissa"
  let extra := if hdr then u32 data (if second then i else i+bytes) else 0
  let exp : Int := if extra < 2^31 then extra else (extra : Int)-2^32
  return exp + raw - bias

/-- Count excluded successors in any half-open run by two prefix
reads. Precompute once per orbit and assumed upper bound on delta. -/
def excluded (data : ByteArray) (period : Nat) (fmt : String) (floor : Int) :
    IO (Array Nat) := do
  let wide := fmt.endsWith "64"
  let hdr := fmt.startsWith "hdr"
  let width := (if wide then 8 else 4)*(if hdr then 2 else 1)
  let mut a := #[0]
  let mut n := 0
  for j in [1:period+1] do
    let i := j*2*width
    let e := max (← bin data i wide hdr false) (← bin data (i+width) wide hdr true)
    if e < floor || e > 2 || j == period then n := n+1
    a := a.push n
  return a

/-- Charge the union bound over active lanes. Reserve every reset and
each final attempt for the original evaluator. Count no event twice
within one lane. A pass count here is conditional on the delta window
and local arithmetic assumptions, never a measured hit rate. -/
def hits (r : Record) (a pref : Array Nat) : IO Nat := do
  let mut off := 0
  let mut total := 0
  let mut rounds := 0
  for w in [:r.warps] do
    let mut losses := 0
    let mut peak := 0
    for _ in [:lanesInWarp r w] do
      let n := a[off]!
      let count := if n == 0 then 1000000 else min (limit r.view) n - a[off+1]!
      let mut cursor := a[off+2]!
      let nr := a[off+3]!
      off := off+4
      peak := max peak count
      let mut elapsed := 0
      for j in [:nr+1] do
        let stop := if j == nr then count else a[off+j]!
        if stop > elapsed then
          let last := cursor + (stop-elapsed)
          require (last < pref.size) "reference interval overrun"
          losses := losses + (pref[last-1]! - pref[cursor]!) + 1
        elapsed := stop
        cursor := 0
      off := off+nr
    rounds := rounds+peak
    total := total+(peak-losses)
  require (rounds == r.pt && off == a.size) "screening clock mismatch"
  return total

/-- Keep observed memory traffic, AT, LA and reset costs fixed. Gross
savings must cover the check even on a miss. Prices are in 1/10000 of
one issue. The required fraction may exceed one (infeasible). -/
def sensitivity (r : Record) (passes : Nat) (m : Prices) (removed check : Nat) :
    Nat × Nat × Nat := Id.run do
  let per := if r.fmt.startsWith "hdr" then SIMT.ptPrice else m.plainPT
  let fixed := price {r with pt := 0} m false
  let before := FastTail.before fixed r.pt per
  let after := FastTail.after fixed r.pt passes per check removed
  let target := fun (pct : Nat) =>
    let denom := 100*10000*removed*r.pt
    (ppm*(before*pct+100*10000*r.pt*check)+denom-1)/denom
  return (ratio after before,target 10,target 20)

def panel (root : System.FilePath) (file fmt : String) (v : Nat) (trade : Bool) : IO Unit := do
  let (bytes,_) ← nativeLayout root file v fmt
  let data ← IO.FS.readBinFile (root / (file++".bin"))
  let header ← IO.FS.lines (root / (file++".txt"))
  let period := (← number (fields header[0]!)[3]!)-1
  let rows ← IO.FS.lines (root / (file++".dat"))
  let counts ← IO.FS.lines (root / (file++".counts"))
  require (rows.size == counts.size) "screening extent"
  let mut tests := #[]
  let mut base := #[]
  for i in [:rows.size] do
    let r ← parse rows[i]!
    if trade then
      if !#["native","g-2-5-24-24","g-2-5-24-24cap10"].contains r.name ||
          !#["holdout","center"].contains r.split then continue
    else if r.name != "native" || !#["test","legacy"].contains r.split then continue
    require (r.fmt == fmt && r.view == v && (r.name != "native" || r.bytes == bytes))
      "screening metadata"
    let a ← payload counts[i]! r
    if r.name == "native" then base := base.push (r.split,r.aa,a)
    let some (_,_,b) := base.find? (fun (s,aa,_) => s == r.split && aa == r.aa)
      | throw (IO.userError "missing matching native row")
    tests := tests.push (← checkLanes r a b,a)
  require (!tests.isEmpty) "empty screening panel"
  IO.println "view format aa split table floor passes unfinished hits hit-ppm bill-ppm needed10-ppm needed20-ppm scenarios-ppm break-even-gross"
  for floor in #[-6,-18,-40] do
    let pref ← excluded data period fmt floor
    for (r,a) in tests do
      let h ← hits r a pref
      let key := s!"{v} {fmt} {r.aa} {r.split} {r.name} {floor}"
      if r.pt == 0 then
        IO.println s!"{key} no scalar passes"
        continue
      let hdr := fmt.startsWith "hdr"
      let gross := if hdr then 64 else 12
      let fee := 8
      for (_,m) in scenarios do
        let per := if hdr then SIMT.ptPrice else m.plainPT
        require (gross ≤ per && h ≤ r.pt &&
          FastTail.before (price {r with pt := 0} m false) r.pt per == price r m false)
          "screening cost decomposition mismatch"
      let (central,t10,t20) := sensitivity r h {} gross fee
      let costs := (scenarios.extract 0 3).map fun (_,m) => (sensitivity r h m gross fee).1
      let minGross := if h == 0 then "infeasible" else toString (r.pt*fee/h + 1)
      IO.println s!"{key} {r.pt} {r.unfinished} {h} {ratio h r.pt} {central} {t10} {t20} {costs} {minGross}"

def study (root : System.FilePath) : IO Unit := do
  for v in views do
    for fmt in (if v == 25 then #["hdr32","hdr64","fp32","fp64"] else #["hdr32","hdr64"]) do
      panel root s!"construction-{v}-{fmt}" fmt v false

/-- Direct successor observations, limited to 4096 scalar attempts after
the full-budget handoff. A mixed round retains the entire slow branch.
Columns are version, tile, x, y, handoff, attempts, hits, rounds, unanimous,
mixed, terminal, unsupported, range, large, close, resets, escapes, open,
runs, longest run and hits on the three-bit boundary. -/
def windows (root : System.FilePath) : IO Unit := do
  IO.println "view format LA attempts hits rounds unanimous mixed open escapes resets longest gap3 misses[terminal,format,range,large,close] min-gross@36+4mixed PT-ppm[8/64,36/32,36/64,36/96] mixed4-ppm@36/64"
  for v in views do
    for fmt in (if v == 25 then #["hdr32","hdr64","fp32","fp64"] else #["hdr32","hdr64"]) do
      let lines ← IO.FS.lines (root / s!"windows-{v}-{fmt}.txt")
      require (lines.size == 32) "expected paired captures of sixteen warps"
      let rows ← lines.mapM fun line => (fields line).mapM number
      for ver in #[2,3] do
        let mut totals := Array.replicate 21 0
        for i in [:16] do
          let row := rows[(ver-2)*16+i]!
          require (row.size == 21 && row[0]! == ver && row[1]! == i &&
            row[2]! % 16 == 0 && row[3]! % 2 == 0 &&
            row[2]! == (rows[i]!)[2]! && row[3]! == (rows[i]!)[3]!) "unpaired tile"
          let a := row[5]!
          let h := row[6]!
          let p := row[7]!
          let u := row[8]!
          let m := row[9]!
          require (p ≤ 4096 && p ≤ a && a ≤ 32*p && u+m ≤ p &&
            u+m ≤ h && h ≤ 32*u + 31*m && p-u ≤ a-h &&
            h + (row.extract 10 15).sum == a && row[15]! + row[16]! ≤ a-h &&
            row[16]! + row[17]! ≤ 32 && (row[17]! == 0 || p == 4096) &&
            row[18]! ≤ h && h ≤ row[18]! * row[19]! && row[19]! ≤ p && row[20]! ≤ h &&
            (fmt.startsWith "hdr" || h == 0)) s!"invalid scalar accounting {row}"
          totals := (Array.range 21).map fun j =>
            if j == 19 then max totals[j]! row[j]! else totals[j]! + row[j]!
        let p := totals[7]!
        let h := totals[8]!
        let counts := (totals.extract 5 10).toList.map toString
        let label := s!"{v} {fmt} {ver} {String.intercalate " " counts} {totals[17]!} {totals[16]!} {totals[15]!} {totals[19]!} {totals[20]!} {totals.extract 10 15}"
        if p == 0 || !fmt.startsWith "hdr" then
          IO.println s!"{label} n/a"
        else
          -- 36 instruction slots on the full successful path in the
          -- inspected 32-bit counter, uncompressed Release kernels. The
          -- removable work and extra cost of mixed paths are sensitivities.
          let prices := #[(8,64),(36,32),(36,64),(36,96)]
          let costs := prices.map fun (fee,gross) =>
            ratio (FastTail.after 0 p h SIMT.ptPrice fee gross) (FastTail.before 0 p SIMT.ptPrice)
          let mixed := totals[9]!
          let need := if h == 0 then "infeasible" else toString ((36*p + 4*mixed)/h + 1)
          let bill := FastTail.splitBill 0 p h mixed SIMT.ptPrice 36 64 4
          IO.println s!"{label} {need} {costs} {ratio bill (FastTail.before 0 p SIMT.ptPrice)}"

end Screening

namespace Quadratic

/-- Count the extra complex products, additions, reductions and payload reads
per issued delivery. Selective uses a conservative all-level charge. The AT
correction is paid once per warp; it changes no loop-body operations. -/
def extra (r : Record) (m : Prices) (factor : Nat) : Nat :=
  let hdr := r.fmt.startsWith "hdr"
  let transform := r.name == "qat"
  let full := ["qa","qa16","qa20","selective"].contains r.name
  let single := ["u","v","w"].contains r.name
  let issued := if transform then r.warps else r.la.deliveries
  let fields := if full then 3 else if single then 1 else if transform then 2 else 0
  let words := if hdr then 4 else 2
  let ops := if transform then (if hdr then 420 else 88)
    else if full then (if hdr then 240 else 43)
    else if single then (if hdr then 102 else 18) else 0
  SIMT.exposed (issued*ops*factor/100) (fields*words*issued*m.occupancy)
    (if fields > 0 then issued else 0) m.sector 1 m.dep

-- Only candidates starting with the same native AT can inherit the
-- baseline repeat evidence. An alternate transform pays for all its returns.
def sharesTransform (name : String) :=
  !(["v2","v2at","upper","stage0","qat","shortAT"].contains name)

def bill (ledger : CycleLedger) (r : Record) (m : Prices) (upper : Bool) :=
  if !sharesTransform r.name || ledger.original == 0 then price r m upper
  else ledger.after r.warps (price {r with returns := 0} m upper)
    (if r.fmt.startsWith "hdr" then m.atHDR else m.atFP) 12

def run (path : String) : IO Unit := do
  let rows ← IO.FS.lines (path ++ ".dat")
  let counts ← IO.FS.lines (path ++ ".counts")
  let cycles ← IO.FS.lines (path ++ ".cycles")
  let mut history : CycleLedger := ⟨0,0,0,0,0⟩
  let mut shortlist : Array (Nat × String) := #[]
  let grid ← IO.FS.lines (path ++ ".wide")
  let mut screen := 0
  require (rows.size == counts.size && !rows.isEmpty) "missing QA counts"
  let mut baseline := #[]
  let mut b : Record := default
  let mut group := 0
  for i in [:rows.size] do
    let raw ← parse rows[i]!
    let a ← Coverage.payload counts[i]! raw
    if raw.name == "v3" then
      baseline := a
      b ← checkLanes raw a a 8192
      require (group < cycles.size) "missing cycle evidence"
      let data ← Coverage.payload cycles[group]! raw
      require (data.size == 2+raw.pixels*3 && data[0]! > 0) "bad AT descriptor"
      history ← Coverage.cycleScreen b (data.extract 1 data.size) (some data[0]!)
      group := group+1
      if b.split == "sample" then
        require (screen < grid.size) "missing transform grid"
        let key : Record := {(default : Record) with view := b.view, fmt := b.fmt, aa := b.aa, name := "v3", split := "cycles", warps := 512}
        let wide ← Coverage.payload grid[screen]! key
        require (wide.size ≥ 4 && wide[2]! == data[0]! &&
          wide[0]! == ((List.range 512).map (lanesInWarp key)).sum) "bad transform grid"
        let t := {key with pixels := wide[0]!, returns := wide[1]!}
        let ledger ← Coverage.cycleScreen t (wide.extract 3 wide.size) (some wide[2]!)
        let rate := if b.fmt.startsWith "hdr" then 64 else 16
        let work := ledger.before 0 rate
        let bill := ledger.after 512 0 rate 12
        let cost := if work == 0 then "n/a" else toString (ratio bill work)
        IO.println s!"grid {b.view} {b.fmt} AA{b.aa} AT-only ppm {cost} returns {ledger.original} retained {ledger.retained} hit-warps {ledger.hitWarps}"
        screen := screen+1
    require (b.aa == raw.aa && b.view == raw.view && b.fmt == raw.fmt &&
      b.split == raw.split && b.pixels == raw.pixels && b.warps == raw.warps) "mispaired QA input"
    let r ← checkLanes raw a baseline 8192
    require (!sharesTransform r.name || history.original == r.returns) "changed native transform"
    let mut bad := 0
    for j in [:r.pixels] do
      let x := b.endpoints[j]!
      let y := r.endpoints[j]!
      if x > 0 && y > 0 && 10*(max x y-min x y) > x-1 then bad := bad+1
    let mut lower := 1000000000
    let mut upper := 0
    let mut robust := true
    for (_,m) in Coverage.scenarios do
      for factor in #[50,100,200] do
        let fee := extra r m factor
        let cost := ratio (bill history r m false + fee) (bill history b m false)
        lower := min lower cost
        upper := max upper cost
        if bill history r m true + fee ≥ bill history b m false then robust := false
    let central := bill history r {} false + extra r {} 100
    let original := bill history b {} false
    -- Freeze the training decision before reading the independent tiles.
    -- This predicts only a work reduction on the sampled prefix. Neither
    -- agreement with v3 nor the assumed prices certify GPU performance.
    let eligible := robust && bad == 0 && r.flipped == 0 && r.unknown == 0
    if r.split == "sample" && eligible then shortlist := shortlist.push (r.aa,r.name)
    let selected := shortlist.contains (r.aa,r.name)
    let tag := s!"{r.view} {r.fmt} AA{r.aa} {r.split} {r.name}"
    IO.println s!"qa {tag} observed-ppm {ratio central original} range {lower} {upper} robust {robust} AT {r.returns} LA {r.la.deliveries} PT {r.pt} changed {r.changed} over10 {bad} cap {r.flipped} unresolved {r.unknown} setup-headroom {(original-central)/10000} trained {selected} eligible {eligible}"
  require (group == cycles.size && screen == grid.size) "extra cycle evidence"

-- Compare the same physical tiles across precisions. An agreement between
-- two HDR32 trajectories does not establish their agreement with HDR64.
-- The latter is also a computed endpoint, never an accuracy oracle.
def rowsForPair (path : String) : IO (Array Record) := do
  let rows ← IO.FS.lines (path ++ ".dat")
  let counts ← IO.FS.lines (path ++ ".counts")
  require (!rows.isEmpty && rows.size == counts.size) "missing paired data"
  let mut results := #[]
  let mut base := #[]
  let mut key : Record := default
  for i in [:rows.size] do
    let raw ← parse rows[i]!
    let data ← Coverage.payload counts[i]! raw
    if raw.name == "v3" then
      key := raw
      base := data
    require (key.view == raw.view && key.fmt == raw.fmt && key.aa == raw.aa &&
      key.split == raw.split && raw.pixels == key.pixels && raw.pixels == 32*raw.warps)
      "misaligned native baseline"
    results := results.push (← checkLanes raw data base 8192)
  return results

def pair (narrow wide : String) : IO Unit := do
  let xs ← rowsForPair narrow
  let ys ← rowsForPair wide
  for x in xs do
    let matchesTile := fun (y : Record) => x.view == y.view && x.aa == y.aa &&
      x.split == y.split && x.pixels == y.pixels &&
      ((x.fmt == "hdr32" && y.fmt == "hdr64") || (x.fmt == "fp32" && y.fmt == "fp64"))
    let refs := ys.filter fun y => matchesTile y && y.name == "v3"
    require (refs.size == 1) "missing or ambiguous high precision panel"
    let ref := refs[0]!
    let valid := (x.endpoints.zip ref.endpoints).filter fun (a,b) => a != 0 && b != 0
    let label := s!"pair {x.view} {x.fmt} AA{x.aa} {x.split} {x.name} vs {ref.fmt} v3"
    if valid.isEmpty then
      IO.println s!"{label} unresolved {x.pixels}"
    else
      let stats ← Accuracy.metrics (limit x.view) (valid.map fun (a,b) => (a-1,b-1))
      IO.println s!"{label} unresolved {x.pixels-valid.size} {stats.report}"

end Quadratic

namespace LinearStudy

/-- Test only later power-of-two checkpoints. A first hit at an earlier
checkpoint gives a guarded period at the new one by CycleEvidence.rotate.
Assumes finite words at the delayed checkpoint and first-hit telemetry. -/
def warmups (key : Record) (wide : Array Nat) : IO Unit := do
  require (wide.size ≥ 4 && wide[2]! > 0 && wide[3]! == 256 &&
    wide[0]! == ((List.range 512).map (lanesInWarp key)).sum &&
    wide.size == 4+3*wide[0]!) "bad checkpoint grid"
  let step := wide[2]!
  let rate := if key.fmt.startsWith "hdr" then 64 else 16
  for warm in #[256,512,1024] do
    let mut off := 4
    let mut s : CycleLedger := ⟨0,0,0,0,0⟩
    for w in [:512] do
      let mut peak := 0
      let mut body := 0
      let mut rest := 0
      let mut hit := false
      for _ in [:lanesInWarp key w] do
        let n := wide[off]!
        let i := wide[off+1]!
        let p := wide[off+2]!
        off := off+3
        let mark := i-p
        require (n ≤ limit key.view / step && ((i == 0 && p == 0) ||
          (p > 0 && 256 ≤ mark && mark == 2^mark.log2 && p ≤ mark &&
            i ≤ n && n == limit key.view / step))) "bad delayed hit"
        let later := CycleEvidence.laterHit warm n i p
        require (warm > 256 || later == i) "warmup mismatch"
        peak := max peak n
        if later == 0 then body := max body n
        else
          body := max body later
          rest := max rest ((n-later)%p)
          hit := true
      -- The source saves a checkpoint even on the final accepted update.
      let saved := if body ≥ warm then body.log2-warm.log2+1 else 0
      s := ⟨s.original+peak,s.retained+body+rest,s.comparisons+(body-warm),
        s.checkpoints+saved,s.hitWarps+(if hit then 1 else 0)⟩
    require (off == wide.size && s.original == wide[1]!) "bad AT ledger"
    let old := s.before 0 rate
    let costs := if old == 0 then "off" else
      toString (#[6,12,24].map fun fee => ratio (s.after 512 0 rate fee) old)
    IO.println s!"delay {key.view} {key.fmt} AA{key.aa} {warm} original {s.original} retained {s.retained} hits {s.hitWarps} probes {s.comparisons} ATppm {costs}"

/-- Change handoff only, keeping each old observed end fixed. At an
unresolved lane that end is a lower bound. A handoff already beyond an
observed escape is separately reported. Work in warp rounds, not lane sums. -/
def decomposition (b r : Record) (base row : Array Nat) : IO Unit := do
  let cap := limit r.view
  let mut i := 0
  let mut j := 0
  let mut projected := 0
  let mut beyond := 0
  let mut more := 0
  let mut less := 0
  let mut sameCursor := 0
  let mut over := 0
  let mut wins := 0
  let mut losses := 0
  let mut saved := 0
  for _ in [:r.warps] do
    let mut peak := 0
    let mut before := 0
    let mut after := 0
    for _ in [:32] do
      let oldCount := base[i]!
      let newCount := row[j]!
      let old := base[i+1]!
      let start := row[j+1]!
      let stop := if oldCount == 0 then old+8192 else min oldCount cap
      if start > old then more := more+1
      if start < old then less := less+1
      if start == old && base[i+2]! == row[j+2]! then sameCursor := sameCursor+1
      if oldCount != 0 && start ≥ oldCount then beyond := beyond+1
      if oldCount != 0 && newCount != 0 &&
          10*(max oldCount newCount-min oldCount newCount) > oldCount-1 then over := over+1
      peak := max peak (stop-start)
      before := max before (stop-old)
      after := max after (if newCount == 0 then 8192 else min newCount cap-start)
      i := i+4+base[i+3]!
      j := j+4+row[j+3]!
    projected := projected+peak
    if after < before then wins := wins+1
    if before < after then losses := losses+1
    saved := saved + (before-after)
  require (i == base.size && j == row.size) "unpaired scalar decomposition"
  let label := s!"{r.view} {r.fmt} AA{r.aa} {r.split} {r.name}"
  IO.println s!"tail {label} rounds {b.pt} {projected} {r.pt} later {more} earlier {less} sameCursor {sameCursor} past {beyond} warpWL {wins} {losses} positive {saved} changed {r.changed} over10 {over} flips {r.flipped} unknown {r.unknown}"

/-- Freeze one work-only policy per format, view and AA using the sample
tiles. Display all alternatives, including unresolved and losing cases. -/
def run (path : String) : IO Unit := do
  let rows ← IO.FS.lines (path ++ ".dat")
  let counts ← IO.FS.lines (path ++ ".counts")
  let cycles ← IO.FS.lines (path ++ ".cycles")
  let grid ← IO.FS.lines (path ++ ".wide")
  require (rows.size == counts.size && !rows.isEmpty) "missing native comparison"
  let mut history : CycleLedger := ⟨0,0,0,0,0⟩
  let mut b : Record := default
  let mut base := #[]
  let mut trained : Array (Nat × String × Nat) := #[]
  let mut group := 0
  let mut screen := 0
  for k in [:rows.size] do
    let raw ← parse rows[k]!
    unless #["v3","v2","v2rows","v2at","stage0","upper","linear20","linear16"].contains raw.name do
      continue
    let data ← Coverage.payload counts[k]! raw
    if raw.name == "v3" then
      b ← checkLanes raw data data 8192
      base := data
      require (group < cycles.size) "missing cycles"
      let cy ← Coverage.payload cycles[group]! b
      require (cy.size == 2+b.pixels*3 && cy[0]! > 0) "bad cycle header"
      history ← Coverage.cycleScreen b (cy.extract 1 cy.size) (some cy[0]!)
      group := group+1
      if b.split == "sample" then
        require (screen < grid.size) "missing AT grid"
        let key := {b with split := "cycles", warps := 512}
        let wide ← Coverage.payload grid[screen]! key
        require (wide.size ≥ 4 && wide[2]! == cy[0]!) "AT length changed"
        warmups key wide
        screen := screen+1
    require (b.view == raw.view && b.aa == raw.aa && b.fmt == raw.fmt &&
      b.split == raw.split && b.pixels == raw.pixels && raw.pixels == 32*raw.warps &&
      b.warps == raw.warps) "different sample grids"
    let r ← checkLanes raw data base 8192
    let policy := #["v3","linear20","linear16"].contains r.name
    if policy then require (r.returns == b.returns && r.bytes == b.bytes) "changed transform or size"
    let original := Quadratic.bill history b {} false
    let cost := Quadratic.bill history r {} false
    if r.split == "sample" && policy then trained := trained.push (r.aa,r.name,cost)
    let mut pick := "v3"
    let mut best := 0
    let mut n := 0
    for (aa,name,bill) in trained do
      if aa == r.aa then
        if n == 0 || bill < best then
          pick := name
          best := bill
        n := n+1
    if r.split == "holdout" then require (n == 3) "missing training controls"
    let label := s!"{r.view} {r.fmt} AA{r.aa} {r.split} {r.name}"
    let range : Array Nat := Coverage.scenarios.map fun (_,m) =>
      ratio (Quadratic.bill history r m false) (Quadratic.bill history b m false)
    let noPT := Quadratic.bill history {r with pt := 0, ws := 0, sectors := 0} {} false
    IO.println s!"linear {label} ppm {ratio cost original} sweep {range.foldl min range[0]!} {range.foldl max 0} fixed-ppm {ratio noPT original} chosen {r.split == "holdout" && pick == r.name} bytes {r.bytes} gates {r.la.gates} prep {r.la.prepares} delivered {r.la.deliveries} fallback {r.la.fallbacks} resets {r.resets} unknown {r.unknown}"
    if r.name != "v3" then decomposition b r base data
  require (group == cycles.size && screen == grid.size) "unexpected cycle panel"

end LinearStudy

namespace Balance

/-- Count each scalar warp round once. LA v2 pays for all AT returns and
the full scalar body. LA v3 uses the cycle and screen evidence of this run. -/
structure Panel where
  r : Record
  xy : Array (Nat × Nat)
  starts : Array Nat
  retained : Nat
  probes : Nat
  saves : Nat
  hits : Nat
  unanimous : Nat
  mixed : Nat
  runs : Nat
  chunks : Array Nat
  checks : Nat
  repeats : Nat
  transformSpan : Nat
  residual : String
  deriving Inhabited

def isV2 (name : String) :=
  name == "v2" || ["key2-", "row2-", "at2-"].any (fun s => name.startsWith s)

def cost (p : Panel) (m : Prices) (upper : Bool) (fee gross : Nat) : Nat :=
  let r := p.r
  if isV2 r.name then price r m upper else
  let fixed := price {r with returns := 0} m upper
  let hdr := r.fmt.startsWith "hdr"
  let ledger : CycleLedger := ⟨r.returns,p.retained,p.probes,p.saves,p.hits⟩
  let raw := if r.returns == 0 then fixed else
    ledger.after r.warps fixed (if hdr then m.atHDR else m.atFP) 12
  -- The reset experiment pays a branch on every delivery and a
  -- deliberately uncoalesced comparison/save charge per probing lane.
  let extra := if r.name == "cycle" then 2*r.la.deliveries+20*p.checks+80*p.repeats
    else if r.name.startsWith "factor" && r.returns > 0 then 102*r.warps else 0
  let charges := if hdr then fee*(if upper then r.upper else r.pt)+4*p.mixed else 0
  raw + 10000*(charges+extra) - 10000*(p.unanimous*gross)

-- Reconstruct the union of reset rounds and successor sectors from ordered
-- cursor runs. The first-hit checkpoint determines the guarded remainder.
def decode (v tail size : Nat) (fmt : String) (line : String) : IO Panel := do
  let f := fields line
  require (f.size ≥ 6) "short header"
  let a ← (Array.range f.size).mapM fun j =>
    if j == 1 || j == 2 then pure 0 else number f[j]!
  let step := a[4]!
  let cap := limit v
  let mut r := { (default : Record) with
    view := v, fmt := fmt, aa := a[0]!, name := f[1]!,
    split := f[2]!, bytes := a[3]!, warps := a[5]!, pixels := 32*a[5]! }
  let mut s := { (default : Panel) with chunks := #[0,0,0], transformSpan := step }
  require (r.bytes > 0 && r.warps > 0 && step < size && [1,4].contains r.aa) "bad geometry"
  let mut i := 6
  for _ in [:r.warps] do
    require (i+13 ≤ a.size) "missing warp"
    let t := r.la
    let la : SIMT.Traversal := ⟨t.stages+a[i+2]!,t.gates+a[i+3]!,t.prepares+a[i+4]!,
      t.deliveries+a[i+5]!,t.fallbacks+a[i+6]!⟩
    require (a[i+5]! ≤ a[i+4]! && a[i+4]! ≤ a[i+3]! && a[i+6]! ≤ a[i+3]!) "LA work"
    let all := a[i+7]!
    let mixed := a[i+8]!
    require (a[i+9]! ≤ all && 2*a[i+10]! ≤ all && 2*a[i+11]! ≤ a[i+10]! &&
      2*a[i+12]! ≤ a[i+11]!) "screen run"
    s := {s with
      xy := s.xy.push (a[i]!,a[i+1]!), unanimous := s.unanimous+all,
      mixed := s.mixed+mixed, runs := s.runs+a[i+9]!,
      chunks := (Array.range 3).map fun j => s.chunks[j]!+a[i+10+j]!}
    i := i+13
    let mut paths : Array Native.Replay.Trace := #[]
    let mut events : Std.HashSet Nat := {}
    let mut peak := 0
    let mut first := 0
    let mut rest := 0
    let mut hit := false
    let mut passes := 0
    let mut upper := 0
    for _ in [:32] do
      require (i+11 ≤ a.size) "short lane"
      let endWord := a[i]!
      let start := a[i+1]!
      let mut cursor := a[i+2]!
      let n := a[i+3]!
      let j := a[i+4]!
      let period := a[i+5]!
      let laHit := a[i+8]!
      let length := a[i+9]!
      let count := a[i+10]!
      require ((n == 0 || step > 0) && n*step ≤ start && start ≤ cap &&
        (endWord == 0 || (start < endWord && endWord ≤ cap+1)) &&
        a[i+7]! ≤ a[i+6]! && ((laHit == 0 && length == 0) ||
          (length > 0 && length ≤ laHit && laHit ≤ start))) "fuel or reset mismatch"
      peak := max peak n
      if j == 0 then
        require (period == 0) "spurious AT period"
        first := max first n
      else
        let mark := j-period
        require (mark ≥ 256 && mark == 2^mark.log2 && period > 0 && period ≤ mark &&
          j ≤ n && n == cap/step) "invalid AT repeat"
        first := max first j
        rest := max rest ((n-j)%period)
        hit := true
      s := {s with
        starts := s.starts.push start, checks := s.checks+a[i+7]!,
        repeats := s.repeats + (if laHit > 0 && length ≤ cap-laHit then 1 else 0)}
      i := i+11
      let attempts := if endWord == 0 then tail else min cap endWord-start
      require (attempts ≤ cap-start && attempts ≤ tail && i+count ≤ a.size) "bad attempts"
      let mut runs : Array Native.Replay.Run := #[]
      let mut prev := 0
      for k in [:count] do
        let x := a[i+k]!
        require (prev < x && x ≤ attempts && cursor+(x-prev) < size) "invalid reset"
        runs := runs.push ⟨cursor,x-prev⟩
        events := events.insert x
        cursor := 0
        prev := x
      i := i+count
      if attempts > prev then
        require (cursor+(attempts-prev) < size) "invalid cursor"
        runs := runs.push ⟨cursor,attempts-prev⟩
      paths := paths.push {runs}
      passes := max passes attempts
      upper := max upper (if endWord == 0 then cap-start else attempts)
      r := {r with
        endpoints := r.endpoints.push endWord,
        unfinished := r.unfinished + (if endWord == 0 then 1 else 0)}
    require (all+mixed ≤ passes && (fmt.startsWith "hdr" || all+mixed == 0)) "screen coverage"
    let per := if fmt == "hdr64" then 1 else if fmt == "fp32" then 4 else 2
    let sectors := Native.Replay.successorSectors paths #[] false per (if fmt.startsWith "hdr" then 4 else 2)
    r := {r with
      la, pt := r.pt+passes, upper := r.upper+upper, returns := r.returns+peak,
      sectors := r.sectors+sectors, ws := r.ws+events.size+(if passes > 0 then 1 else 0)}
    s := {s with
      retained := s.retained+first+rest, probes := s.probes+(first-256),
      hits := s.hits+(if hit then 1 else 0),
      saves := s.saves+(if first ≥ 256 then first.log2-7 else 0)}
  require (i == a.size) "unexpected lane data"
  return {s with r}

-- Native serializers widen every mantissa losslessly to binary64. Avoid
-- a fixed-point grid here because View 14 uses very large HDR exponents.
def hexWords (line : String) : IO (Array Nat) := do
  let mut result := #[]
  for item in (line.splitOn "0x").drop 1 do
    let mut v := 0
    for c in item.toList do
      if c == ' ' then break
      let some digit := "0123456789abcdef".toList.idxOf? c | throw (IO.userError "raw word")
      v := 16*v+digit
    result := result.push v
  return result

def dyad (v exp : Nat) : IO ℚ := do
  let m : Nat := v%2^52
  let k := v/2^52%2048
  require (v < 2^64 && k < 2047 && exp < 2^64) "nonfinite witness"
  if k == 0 && m == 0 then return 0
  let e := Native.signed exp 64 + (max k 1 : Nat) - 1075
  require (e.natAbs < 1000000) "invalid scale"
  let z : ℚ := if k == 0 then (m : ℚ) else ((2^52+m : Nat) : ℚ)
  return (if v ≥ 2^63 then -z else z) * 2^e

def witness (line : String) : IO String := do
  if line == "w 0" then return "none"
  let f := fields line
  let words ← hexWords line
  require (f.size == 48 && f[0]! == "w" && words.size == 22) "bad witness"
  let span ← number f[1]!
  require (span > 0 && (← number f[3]!) == 0) "first accepted row is not at origin"
  let pair := fun (i : Nat) => do
    let x ← dyad words[i]! words[i+2]!
    let y ← dyad words[i+1]! words[i+2]!
    pure (x,y)
  let q ← pair 0
  let d ← pair 3
  let p ← pair 6
  let tz ← dyad words[9]! words[10]!
  let tc ← dyad words[11]! words[12]!
  let a ← pair 13
  let b ← pair 16
  let out ← pair 19
  let norm := fun (z : ℚ × ℚ) => max |z.1| |z.2|
  let mul := fun (z w : ℚ × ℚ) => (z.1*w.1-z.2*w.2, z.1*w.2+z.2*w.1)
  let sub := fun (z w : ℚ × ℚ) => (z.1-w.1,z.2-w.2)
  require (norm p < tz && norm q < tc) "first row outside stored box"
  -- Report an upper binary exponent of the actual delivery residual.
  let bits := fun (x : ℚ) =>
    if x == 0 then "exact" else toString ((x.num.natAbs.log2 : Int)+1-x.den.log2)
  return s!"{span}/{bits (norm (sub p (mul d d)))}/{bits (norm (sub (sub out (mul p a)) (mul q b)))}"

def read (file : String) : IO (Array Panel) := do
  let lines ← IO.FS.lines file
  require (lines.size > 1 && lines.size%2 == 1) "incomplete capture"
  let h := fields lines[0]!
  require (h.size == 6 && h[0]! == "balance2") "unsupported capture"
  let v ← number h[1]!
  let tail ← number h[4]!
  let size ← number h[5]!
  require (limit v == (← number h[3]!) && tail > 0 && size > 1) "wrong fuel"
  let mut panels := #[]
  for k in [:lines.size/2] do
    let p ← decode v tail size h[2]! lines[2*k+1]!
    let residual ← witness lines[2*k+2]!
    panels := panels.push {p with residual}
  return panels

def select (xs : Array Panel) (p : Panel) (name : String) : IO Panel := do
  let rs := xs.filter fun q => q.r.name == name && q.r.aa == p.r.aa &&
    q.r.split == p.r.split && p.r.view == q.r.view
  require (rs.size == 1 && rs[0]!.xy == p.xy) s!"misaligned {name}"
  return rs[0]!

/-- Restore missing scalar rounds at the same endpoint. A lane that already
passed its comparator receives no saving for that warp. Open pairs cannot
supply an escape witness. -/
def restore (p base truth : Panel) : Nat × Nat := Id.run do
  let cap := limit p.r.view
  let mut extra := 0
  let mut past := 0
  for w in [:p.r.warps] do
    let mut here := 0
    let mut projected := 0
    let mut old := 0
    let mut late := false
    for j in [:32] do
      let i := w*32+j
      let start := p.starts[i]!
      let n := p.r.endpoints[i]!
      let t := truth.r.endpoints[i]!
      if t != 0 && start ≥ t then
        late := true
        past := past+1
      if n != 0 && t != 0 then
        here := max here (min cap n-start)
        projected := max projected (min cap t-start)
        old := max old (min cap t-base.starts[i]!)
    extra := extra + ((if late then max old projected else projected)-here)
  return (extra,past)

-- Only independent, identical completed MPIR observations qualify. Keep
-- disagreements and lower bounds visible even when using a wide proxy.
def direct (rows : Array String) (p wide : Panel) : IO (Panel × String) := do
  if rows.isEmpty then return (wide,"proxy")
  let r := p.r
  let pair := (rows.map fields).filter fun f =>
    f.size > 5 && f[0]! == toString r.view && f[1]! == toString r.aa && f[2]! == r.split
  require (pair.size == 2) "missing MPIR pair"
  let a := pair[0]!
  let b := pair[1]!
  let cap := limit r.view
  let budget ← number a[4]!
  require (budget ≤ cap && a.size == 6+3*r.pixels && a.size == b.size &&
    (← number a[3]!) == cap && a[3]! == b[3]! && a[4]! == b[4]! &&
    (← number a[5]!) + 192 == (← number b[5]!)) "MPIR precision or geometry"
  let mut counts := #[]
  let mut unknown := 0
  let mut disagree := 0
  let mut tooSoon := 0
  let mut overTen := 0
  for i in [:r.pixels] do
    let j := 6+3*i
    let (x,y) := p.xy[i/32]!
    require ((← number a[j]!) == x+i%16 && (← number a[j+1]!) == y+i%32/16 &&
      a[j]! == b[j]! && a[j+1]! == b[j+1]!) "MPIR location"
    let u ← number a[j+2]!
    let v ← number b[j+2]!
    require (max u v ≤ budget+(if budget == cap then 1 else 0)) "MPIR overrun"
    if u == 0 && v == 0 then
      unknown := unknown+1
      let n := r.endpoints[i]!
      if n > 0 && n ≤ budget then
        tooSoon := tooSoon+1
        if 100*(n-1) < 90*budget then overTen := overTen+1
    if u != v then disagree := disagree+1
    counts := counts.push (match pairedCount u v with | some n => n+1 | none => 0)
  let tag := s!"budget {budget} lower {unknown} disagree {disagree} early {tooSoon} early10 {overTen}"
  if unknown == r.pixels then return (wide,"proxy " ++ tag)
  return ({wide with r := {wide.r with endpoints := counts}},"mpir " ++ tag)

def comparePanels (p b truth : Panel) (source : String) : IO Unit := do
  let r := p.r
  let cap := limit r.view
  let mut old := #[]
  let mut new := #[]
  let mut ref := #[]
  for i in [:r.pixels] do
    let n := r.endpoints[i]!
    let t := truth.r.endpoints[i]!
    let o := b.r.endpoints[i]!
    if n*t*o > 0 then
      old := old.push (o-1)
      new := new.push (n-1)
      ref := ref.push (t-1)
  let (missing,late) := restore p b truth
  let (owed,_) := restore b b truth
  let priceAt := fun (q : Panel) (debit : Nat) (m : Prices) =>
    cost q m false 36 64 + 10000*debit*(if r.fmt.startsWith "hdr" then SIMT.ptPrice else m.plainPT)
  let sweep := Coverage.scenarios.map fun (_,m) =>
    ratio (priceAt p missing m) (priceAt b owed m)
  let observed := ratio (cost p {} false 36 64) (cost b {} false 36 64)
  let screen := if isV2 r.name then ppm else
    ratio (cost p {} false 36 64) (cost p {} false 0 0 - 40000*p.mixed)
  let relativeUpper := ratio (cost p {} true 36 64) (cost b {} false 36 64)
  let relativeLower := ratio (cost p {} false 36 64) (cost b {} true 36 64)
  let flips := ((r.endpoints.zip b.r.endpoints).filter fun (n,m) =>
    n != 0 && m != 0 && (n == cap+1) != (m == cap+1)).size
  let text := s!"balance {r.view} {r.fmt} {r.aa} {r.split} {r.name} vs {b.r.name}" ++
    s!" observed-ppm {observed} guarded {sweep} late {late} open {r.unfinished} paired {ref.size}" ++
    s!" PT {r.pt} LA {r.la.deliveries} AT {r.returns} kept {p.retained} span {p.transformSpan}" ++
    s!" screen {p.unanimous} mixed {p.mixed} chunks {p.chunks} screen-ppm {screen}" ++
    s!" LAchecks {p.checks} repeats {p.repeats} bytes {r.bytes} first {p.residual}" ++
    s!" vsBaseFlips {flips} tail-scenarios-ppm {relativeLower}/{relativeUpper} ref {source}"
  if ref.isEmpty then
    IO.println text
    return
  let prev ← Accuracy.metrics cap (old.zip ref)
  let now ← Accuracy.metrics cap (new.zip ref)
  let ten := Accuracy.close prev now 10
  let margin ← Accuracy.requiredMargin prev now
  -- Never join samples across a hole or a warp boundary. A partial
  -- direct replay can still supply complete strips (notably View 28).
  let mut ls := #[]
  let mut rs := #[]
  let mut ts := #[]
  for k in [:2*r.warps] do
    let strip := fun (xs : Array Nat) => xs.extract (k*16) ((k+1)*16)
    let l := strip b.r.endpoints
    let y := strip r.endpoints
    let t := strip truth.r.endpoints
    if !(l.contains 0 || y.contains 0 || t.contains 0) then
      ls := ls ++ l.map (·-1)
      rs := rs ++ y.map (·-1)
      ts := ts ++ t.map (·-1)
  let mut geometry := "unresolved"
  if !ts.isEmpty then
    let lens := Array.replicate (ts.size/16) 16
    let a := Accuracy.scanDistance cap lens ts ls
    let z := Accuracy.scanDistance cap lens ts rs
    -- Use the same reference-selected local levels as --route, even
    -- when every power-of-two contour misses a textured short strip.
    let (_,u) := Trade.localDistance lens ts ls
    let (nonflat,v) := Trade.localDistance lens ts rs
    let good := ((!z.matched.isEmpty && !a.matched.isEmpty) ||
        (!v.matched.isEmpty && !u.matched.isEmpty)) &&
      z.missing ≤ a.missing && z.worst ≤ a.worst+r.aa &&
      v.missing ≤ u.missing && v.worst ≤ u.worst+r.aa && now.wrongCap ≤ prev.wrongCap
    geometry := s!"{z.matched.size}/{z.missing}/{z.worst} lines {lens.size} nonflat {nonflat}" ++
      s!" quartiles {v.matched.size}/{v.missing}/{v.worst} spatial {good} exception {good && !ten}"
  IO.println s!"{text} close10 {ten} margin {margin} scan {geometry} {now.report}"

def run (narrow wide : String) (oracle : Option String) : IO Unit := do
  let rows ← match oracle with | some file => IO.FS.lines file | none => pure #[]
  let xs ← read narrow
  let ys ← read wide
  require (xs.size == ys.size && !xs.isEmpty) "unmatched format pair"
  for ps in #[xs,ys] do
    for p in ps do
      let f := xs[0]!.r.fmt
      let wideBase ← select ys p "v3"
      require ((f == "hdr32" && wideBase.r.fmt == "hdr64") ||
        (f == "fp32" && wideBase.r.fmt == "fp64")) "bad precisions"
      let b ← select ps p (if isV2 p.r.name then "v2" else "v3")
      if p.r.name == "cycle" then
        require (p.starts == b.starts && p.r.endpoints == b.r.endpoints && p.r.pt == b.r.pt &&
          p.r.sectors == b.r.sectors && p.r.ws == b.r.ws && p.residual == b.residual)
          "cycle changed the scalar suffix"
      let (truth,source) ← direct rows p wideBase
      comparePanels p b truth source
      if p.r.name == "cycle" then
        -- An offline dispatch by table, never by the observed repeat count.
        let picked := if p.transformSpan == 0 then p else b
        IO.println s!"select-cycle {p.r.view} {p.r.fmt} {p.r.aa} {p.r.split} {picked.r.name} ppm {ratio (cost picked {} false 36 64) (cost b {} false 36 64)}"
      if p.r.name == "v3" then comparePanels p (← select ps p "v2") truth source
      if source.startsWith "mpir" && truth.r.endpoints.contains 0 then
        comparePanels p b wideBase "proxy"
        if p.r.name == "v3" then comparePanels p (← select ps p "v2") wideBase "proxy"

-- The two AA grids of View 14 share one view's weight. Every other
-- panel has weight two. Use exact products for both the geometric mean
-- and the per-panel veto, independently for each instruction price.
def defaults (root : System.FilePath) : IO Unit := do
  let mut panels := #[]
  for v in #[5,14,25,28] do
    let stem := if v == 25 then "complete" else "sweep"
    let path := fun w => (root / s!"{stem}-{v}-hdr{w}.balance").toString
    let xs ← read (path (32 : Nat))
    let ys ← read (path 64)
    require (xs[0]!.r.fmt == "hdr32" && ys[0]!.r.fmt == "hdr64") "invalid pair"
    let rows ← IO.FS.lines (root / s!"balance-{v}.direct")
    for ps in #[xs,ys] do
      for aa in (if v == 14 then #[1,4] else #[1]) do
        for split in #["train","test"] do
          let some p := ps.find? (fun p => p.r.name == "v3" && p.r.aa == aa && p.r.split == split)
            | throw (IO.userError "missing control")
          require (p.r.view == v && p.r.fmt == ps[0]!.r.fmt)
            "invalid panel"
          let wide ← select ys p "v3"
          let (data,label) ← direct rows p wide
          let partialData := data.r.endpoints.contains 0
          let t := if partialData then wide else data
          let label := if partialData then "proxy" else label
          panels := panels.push (ps,p,t,label)
  for j in [:17] do
    let exp := 28-j
    let name := if exp == 24 then "v3" else s!"key3-{exp}"
    for split in #["train","test"] do
      for fmt in #["hdr32","hdr64","joint"] do
        let mut prices : Array (Nat × Nat) := Array.replicate Coverage.scenarios.size (1,1)
        let mut worst := 0
        let mut weight := 0
        let mut known := 0
        let mut clean := 0
        let mut count := 0
        let mut within := true
        let mut complete := true
        for (ps,b,t,label) in panels do
          let r := b.r
          if split != r.split || (fmt != "joint" && fmt != r.fmt) then continue
          let p ← select ps b name
          let w := if r.view == 14 then 1 else 2
          weight := weight+w
          count := count+1
          let paired := p.r.unfinished == 0 && r.unfinished == 0 && !t.r.endpoints.contains 0
          complete := complete && paired
          let (extra,late) := restore p b t
          let (owed,prior) := restore b b t
          for k in [:prices.size] do
            let m := Coverage.scenarios[k]!.2
            let a := cost p m false 36 64 + 10000*SIMT.ptPrice*extra
            let z := cost b m false 36 64 + 10000*SIMT.ptPrice*owed
            require (z > 0) "zero baseline"
            let (left,right) := prices[k]!
            prices := prices.set! k (left*a^w,right*z^w)
            worst := max worst (ratio a z)
            within := within && 100*a ≤ 102*z
          if paired && label.startsWith "mpir" then
            known := known+1
            let cap := limit r.view
            let ref := t.r.endpoints.map (·-1)
            let old := r.endpoints.map (·-1)
            let new := p.r.endpoints.map (·-1)
            let before ← Accuracy.metrics cap (old.zip ref)
            let after ← Accuracy.metrics cap (new.zip ref)
            let lens := Array.replicate (r.warps*2) 16
            let x := Accuracy.scanDistance cap lens ref old
            let y := Accuracy.scanDistance cap lens ref new
            let (_,lo) := Trade.localDistance lens ref old
            let (_,hi) := Trade.localDistance lens ref new
            let bad := fun (a : Array Nat) =>
              ((a.zip ref).filter fun (n,m) => decide (exceedsPercent 10 n m)).size
            if Accuracy.close before after 10 && late ≤ prior && bad new ≤ bad old &&
                y.missing ≤ x.missing && y.worst ≤ x.worst+r.aa &&
                hi.missing ≤ lo.missing && hi.worst ≤ lo.worst+r.aa then clean := clean+1
        require (weight == (if fmt == "joint" then 16 else 8)) "incorrect weights"
        let meets := prices.all fun (x,y) => decide (100^weight*x ≤ 95^weight*y)
        -- Largest integer ppm lower bound by bisection. Threshold checks
        -- above use unrounded products even on a boundary.
        let means ← prices.mapM fun (x,y) => do
          let mut lo := 0
          let mut hi := worst+1
          for _ in [:hi.log2+2] do
            let mid := (lo+hi)/2
            if mid^weight*y ≤ ppm^weight*x then lo := mid else hi := mid
          require (lo^weight*y ≤ ppm^weight*x && ppm^weight*x < (lo+1)^weight*y) "mean bounds"
          pure lo
        let robust := complete && meets && within
        IO.println (s!"default -{exp} {split} {fmt} geo-ppm {means} worst-ppm {worst}" ++
          s!" complete {complete} robust {robust} direct {known}/{count} clean {clean}" ++
          s!" eligible {robust && clean == count}")

namespace Reset
open CycleEvidence

def scalar (s : String) : IO Int := do
  let some n := s.toInt? | throw (IO.userError "expected signed exponent")
  return n

def word (small : Bool) (s : String) : IO CycleEvidence.Word := do
  let n ← number s
  require (n < 2^(if small then 32 else 64 : Nat)) "truncated raw word"
  return if small then .fp32 (BitVec.ofNat 32 n) else .fp64 (BitVec.ofNat 64 n)

def raw (small : Bool) (a : Array String) (i : Nat) : IO Raw := do
  return ⟨← scalar a[i+1]!,← word small a[i]!,← scalar a[i+3]!,← word small a[i+2]!⟩

-- The native visit asserts agreement before entering the scalar loop.
-- Check the actual saved and matched words independently, not a checksum.
structure Stats where
  checks : Nat := 0
  saves : Nat := 0
  resets : Nat := 0
  participating : Nat := 0
  partialRows : Nat := 0
  deliveries : Nat := 0
  deriving Inhabited

def replay (s : String) := ["cycle","each","delayed","noAT","heavy","fixed"].contains s

def lane (p : Panel) (a b : Array String) (i : Nat) (t : Stats) : IO Stats := do
  let small := p.r.fmt.endsWith "32"
  let cap := limit p.r.view
  require (a.size == 36 && b.size == 36 && a[0]! == "lane" && a[2]! == p.r.name &&
    a[1]! == toString p.r.aa && a[3]! == (if p.r.split == "train" then "1" else "0") &&
    a[4]! == toString (i/32) && a[5]! == toString (i%32) &&
    a[6]! == toString p.xy[i/32]!.1 && a[7]! == toString p.xy[i/32]!.2) "misordered lane"
  let d ← number a[8]!
  let resets ← number a[9]!
  let checks ← number a[10]!
  let saves ← number a[11]!
  let saved ← number a[13]!
  let hit ← number a[14]!
  let len ← number a[15]!
  let rest ← number a[16]!
  let done ← number a[17]!
  let atEnd ← number a[18]!
  let handoff ← number a[19]!
  require (checks ≤ resets && resets ≤ d && saves ≤ checks && handoff == p.starts[i]!)
    "impossible detector totals"
  if replay p.r.name then
    require (a.extract 18 24 == b.extract 18 24 && a.extract 32 36 == b.extract 32 36)
      "changed native handoff or suffix"
  if hit > 0 then
    require (same (← raw small a 24) (← raw small a 28) && atEnd < saved &&
      saved < hit && hit ≤ cap && len == hit-saved && rest == (cap-hit)%len &&
      hit+(cap-hit-rest) ≤ handoff && done ≤ d) "invalid reset witness"
    IO.println s!"hit {p.r.fmt} {p.r.name} {p.r.split} {i} stage={a[12]!} saved={saved} hit={hit} period={len} rest={rest} suffix={d-done}"
  else
    require (len == 0 && done == 0 && rest == 0) "false period"
  return ⟨t.checks+checks,t.saves+saves,t.resets+resets,
    t.participating+(if len > 0 && len ≤ cap-hit then 1 else 0),
    t.partialRows+(if hit > 0 then d-done else 0),t.deliveries+d⟩

-- Split at lane boundaries before reconstruction. Never divide aggregate
-- work by the warp count to infer where cycles helped.
def warps (line : String) (v tail size : Nat) (fmt : String) : IO (Array Panel) := do
  let a := fields line
  let mut k := 6
  let mut result := #[]
  for _ in [:(← number a[5]!)] do
    let start := k
    k := k+13
    for _ in [:32] do
      require (k+11 ≤ a.size) "truncated warp"
      k := k+11+(← number a[k+10]!)
    let one := (a.extract 0 5).push "1" ++ a.extract start k
    result := result.push (← decode v tail size fmt (String.intercalate " " one.toList))
  require (k == a.size) "extra telemetry"
  return result

-- All prices are instruction equivalents scaled by 10,000. The pressure
-- sweep inflates only the LA body. A disabled table dispatch has zero cost.
def bill (p : Panel) (t : Stats) (m : Prices) (pressure : Nat) : Nat :=
  let plain := cost {p with r := {p.r with name := "v3"}} m false 36 64
  if !replay p.r.name || (p.r.name == "noAT" && p.transformSpan != 0) then plain else
  let divergent := 0 < t.participating && t.participating < 32
  let overhead := 2*p.r.la.deliveries + 20*t.checks + 8*t.saves + 80*t.participating +
    (if divergent then 32 else 0) + pressure*rowInstructions p.r/100
  plain + 10000*overhead

def stratum (v : Nat) (train : Bool) (w : Nat) :=
  if v != 25 || w == 0 then "control" else if train then "center" else
  if w ≤ 2 then "adjacent" else if w ≤ 18 then "stratified" else "radial"

def run (file oracle : String) : IO Unit := do
  let ps ← read file
  let lines ← IO.FS.lines file
  let events ← IO.FS.lines (file ++ ".events")
  let lanes := events.filter (·.startsWith "lane ")
  let directRows ← IO.FS.lines oracle
  let h := fields lines[0]!
  let tail ← number h[4]!
  let size ← number h[5]!
  let mut offset := 0
  let mut base : Std.HashMap (Nat × String) (Array (Array String) × Array Panel) := {}
  for j in [:ps.size] do
    let p := ps[j]!
    let r := p.r
    let b ← select ps p "v3"
    let k := (r.aa,r.split)
    let rows := (lanes.extract offset (offset+r.pixels)).map fields
    offset := offset+r.pixels
    require (rows.size == r.pixels) "incomplete witnesses"
    let chunks ← warps lines[2*j+1]! r.view tail size r.fmt
    if r.name == "v3" then base := base.insert k (rows,chunks)
    let some (native,baseline) := base[k]? | throw (IO.userError "missing native run")
    let mut results := #[]
    let mut stats := #[]
    for w in [:r.warps] do
      let mut t : Stats := {}
      for i in [w*32:w*32+32] do t ← lane p rows[i]! native[i]! i t
      let q := chunks[w]!
      let ref := baseline[w]!
      let label := stratum r.view (r.split == "train") w
      let prices := Coverage.scenarios.map fun (_,m) =>
        ratio (bill q t m 0) (bill ref {} m 0)
      let stress := [5,15,30].map fun pct => ratio (bill q t {} pct) (bill ref {} {} 0)
      let old := bill ref {} {} 0
      let new := bill q t {} 0
      results := results.push (label,old,new,t.participating)
      stats := stats.push t
      IO.println (s!"warp {r.view} {r.fmt} {r.aa} {r.split} {r.name} {label} {w} ppm={prices} pressure={stress}" ++
        s!" loads={q.r.la.loads} delivered={q.r.la.deliveries} saved={ref.r.la.deliveries-q.r.la.deliveries}" ++
        s!" resets={t.resets} compare={t.checks} save={t.saves} lanes={t.participating} partial={t.partialRows}")
    let total := fun (m : Prices) (pressure : Nat) =>
      ratio ((chunks.zip stats).map fun (q,t) => bill q t m pressure).sum
        (baseline.map fun ref => bill ref {} m 0).sum
    let scenarios := Coverage.scenarios.map fun (_,m) => total m 0
    let pressure := [5,15,30].map (total {})
    let loads := r.la.loads
    let dependent := r.la.gates+r.la.stages+r.ws
    let compares := (stats.map (·.checks)).sum
    let replacements := (stats.map (·.saves)).sum
    IO.println (s!"aggregate {r.view} {r.fmt} {r.aa} {r.split} {r.name} ppm={scenarios} pressure={pressure}" ++
      s!" reads={loads} dependent={dependent} delivered={r.la.deliveries} checks={compares} replacements={replacements} PT={r.pt}")
    for label in ["all","control","center","adjacent","stratified","radial"] do
      let xs := results.filter fun x => label == "all" || x.1 == label
      if xs.isEmpty then continue
      let rs := xs.map fun (_,a,z,_) => ratio z a
      let workload := ratio (xs.map (·.2.2.1)).sum (xs.map (·.2.1)).sum
      let n := (xs.map (·.2.2.2)).sum
      IO.println s!"group {r.view} {r.fmt} {r.aa} {r.split} {r.name} {label} hits={n}/{32*xs.size} sample={rs.sum/xs.size} workload={workload} distribution={rs}"
    if replay r.name then
      require (p.starts == b.starts && r.endpoints == b.r.endpoints && r.pt == b.r.pt &&
        r.sectors == b.r.sectors && r.ws == b.r.ws && p.residual == b.residual) "scalar suffix"
    -- On View 25 only the first control warp has paired MPIR counts.
    let q := if r.view == 25 then chunks[0]! else p
    let ref := if r.view == 25 then baseline[0]! else b
    let (truth,source) ← direct directRows q ref
    if source.startsWith "proxy" then
      IO.println s!"unresolved {r.view} {r.fmt} {r.aa} {r.split} {r.name} {source}"
    else
      -- The legacy cost field in comparePanels belongs to the older
      -- balance study. Emit accuracy and geometry once for the native
      -- execution. All six identical suffixes inherit those measurements.
      if !replay r.name then comparePanels q ref truth source
  require (offset == lanes.size) "extra witnesses"

-- Value of an IEEE word times its separately stored HDR exponent.
-- Zero exponents can be sentinels hundreds of millions of bits away.
def datum (small : Bool) (a : Array String) (i : Nat) : IO ℚ := do
  let v ← number a[i]!
  let exp ← scalar a[i+1]!
  let n := if small then 23 else 52
  let mask := if small then 255 else 2047
  let k := v / 2^n % (mask+1)
  let frac := v % 2^n
  require (k < mask && v < 2^(n+1)*(mask+1)) "nonfinite transform"
  if frac == 0 && k == 0 then return 0
  let e := exp + (max k 1 : Nat) - (mask/2+n : Nat)
  require (e.natAbs < 100000) "invalid exponent"
  let m : ℚ := (if k == 0 then frac else frac+2^n : Nat)
  return (if v ≥ 2^n*(mask+1) then -m else m) * 2^e

abbrev Pair := ℚ × ℚ
def point (small : Bool) (a : Array String) (i : Nat) : IO Pair := do
  return (← datum small a i, ← datum small a (i+2))
def norm (x : Pair) := max |x.1| |x.2|
def mul (x y : Pair) : Pair := (x.1*y.1-x.2*y.2,x.1*y.2+x.2*y.1)
def sub (x y : Pair) : Pair := (x.1-y.1,x.2-y.2)
def bits (x : ℚ) := if x == 0 then "=" else toString ((x.num.natAbs.log2 : Int) - x.den.log2)
def million (x : ℚ) : Nat := (1000000*x.num.natAbs)/x.den

/-- The independent wide run is a comparator. The conditioning score
is a sensitivity estimate in pixels, not a rigorous allowance. Policies
are selected using discovery rows only and replayed unchanged on holdout. -/
def drift (root : System.FilePath) (v : Nat) : IO Unit := do
  let load := fun (w : Nat) => do
    let ls ← IO.FS.lines (root / s!"reset-{v}-hdr{w}.balance.events")
    let lanes := (ls.filter (·.startsWith "lane ")).map fields
    let relevant := lanes.filter fun a => !replay a[2]!
    let ats := (ls.filter (·.startsWith "at ")).map fields
    require (ats.size == relevant.size) "missing AT events"
    return ats.zip relevant
  let xs ← load 32
  let ys ← load 64
  require (xs.size == ys.size && !xs.isEmpty) "unpaired transform traces"
  for aa in (if v == 14 then [1,4] else [1]) do
    let mut estimates : Array (String × Nat × Nat × Nat) := #[]
    for name in ["v3","v2at","short","tree","off"] do
      for train in ["1","0"] do
        let data := (xs.zip ys).filter fun ((a,_),_) =>
          a[1]! == toString aa && a[2]! == name && a[3]! == train
        let ps := data.map fun ((a,_),(b,_)) => (a,b)
        require (ps.size == (if train == "1" then 96 else 128)) "AT sample count"
        let span ← number ps[0]!.1[5]!
        let pitch := norm (sub (← point false ps[1]!.2 7) (← point false ps[0]!.2 7))
        let mut different := 0
        let mut aligned := 0
        let mut spread := 0
        let mut predicted := 0
        let mut decision := 0
        let mut high := 0
        let mut common := 0
        let mut changed := 0
        let mut scalarPairs := 0
        let mut scalarChanges := 0
        for ((a,la),(b,lb)) in data do
          require (a.extract 1 5 == b.extract 1 5 && la.extract 1 8 == lb.extract 1 8)
            "AT coordinates"
          if la[19]! == lb[19]! then
            common := common+1
            if la[20]! != lb[20]! || (← point true la 32) != (← point false lb 32) then
              changed := changed+1
            if la[23]! != "0" && lb[23]! != "0" then
              scalarPairs := scalarPairs+1
              if (← point true a 15) != (← point false b 15) then scalarChanges := scalarChanges+1
          if span == 0 || a[5]! != b[5]! then continue
          aligned := aligned+1
          let na ← number a[6]!
          let nb ← number b[6]!
          let q ← point true a 7
          let p ← point false b 7
          let ref ← point true a 19
          let slope ← point true a 27
          let c ← point true a 35
          let w ← point false b 35
          let base ← point false b 27
          let unit := pitch*norm base
          require (unit > 0 && norm slope > 0) "degenerate sensitivity"
          let shift := million (norm (sub c w)/unit)
          spread := max shift spread
          -- First-order allowance for one rounding in each input.
          let cond := million ((norm ref+2*norm q*norm slope)/(2^24*pitch*norm slope))
          predicted := max predicted cond
          if na != nb then
            different := different+1
            let first := span*min na nb
            if decision == 0 || first < decision then decision := first
          let localFee := norm (sub (sub c ref) (mul q slope))
          let offsetFee := norm (mul (sub q p) base)
          let slopeFee := norm (mul q (sub slope base))
          let refFee := norm (sub ref (← point false b 19))
          let e32 ← point true a 41
          let e64 ← point false b 41
          let z32 ← point true a 23
          let z64 ← point false b 23
          let refEnd := norm (sub e32 e64)
          let conversion := norm (mul (sub e32 e64) z64)
          let coefficient := norm (mul e32 (sub z32 z64))
          let creation := norm (sub ref (mul e32 z32))
          let invFee := norm (sub (← point true a 31) (← point false b 31))
          let mut fees := #[]
          for k in [:min 8 (1+min na nb)] do
            let i := 45+6*k
            require (i+6 ≤ min a.size b.size) "missing guard"
            let guardMargin := (← datum true a 39) - (← datum true a i)
            let z ← point true a (i+2)
            let wideZ ← point false b (i+2)
            let drift := norm (sub z wideZ)
            if k < na then require (guardMargin ≥ 0) "continued beyond guard"
            if drift > unit then high := high+1
            fees := fees.push (bits drift,bits |guardMargin|)
          let displacement := norm (sub (← point true a 11) (← point false b 11))
          let exitDiff := if na == nb then bits displacement else "unaligned"
          if a[4]! == "0" then
            IO.println (s!"dyadic {v} aa={aa} {name} train={train} returns={na}/{nb} end={bits refEnd} inv={bits invFee}" ++
              s!" sample={bits conversion} coeff={bits coefficient} creation={bits creation}" ++
              s!" ref={bits refFee} slope={bits slopeFee} offset={bits offsetFee} local={bits localFee} C={bits (norm (sub c w))} initial={fees} decoded={exitDiff}")
        IO.println (s!"drift {v} aa={aa} {name} train={train} span={span} aligned={aligned} decisions={different} first={decision}" ++
          s!" overPitch={high} maxPPM={spread} scorePPM={predicted} LAΔ={changed}/{common} firstScalarΔ={scalarChanges}/{scalarPairs}")
        if train == "1" && aligned == ps.size then
          estimates := estimates.push (name,span,predicted,spread)
    -- Equal-span ties retain native order. A half-pixel cutoff probes
    -- whether the input discrepancy alone can predict the failures.
    for wide in [false,true] do
      let mut chosen := "off"
      let mut longest := 0
      for (name,span,predicted,spread) in estimates do
        if (if wide then spread else predicted) ≤ 500000 && longest < span then
          longest := span
          chosen := name
      IO.println s!"selection {v} aa={aa} wide={wide} holdout={chosen}"

def suite (root oracles : System.FilePath) : IO Unit := do
  for v in [5,14,28,25] do
    let formats := if v == 25 then ["hdr32","hdr64","fp32","fp64"] else ["hdr32","hdr64"]
    for fmt in formats do
      run (root / s!"reset-{v}-{fmt}.balance").toString (oracles / s!"balance-{v}.direct").toString

end Reset
end Balance

end ConstructionCheck

def main (args : List String) : IO Unit := do
  if let ["--reset-drift",root] := args then
    for v in [28,14] do ConstructionCheck.Balance.Reset.drift root v
    return
  if let ["--reset-suite",root,oracles] := args then
    return ← ConstructionCheck.Balance.Reset.suite root oracles
  if let ["--reset",file,oracle] := args then
    return ← ConstructionCheck.Balance.Reset.run file oracle
  if let ["--balance-defaults",root] := args then
    return ← ConstructionCheck.Balance.defaults root
  if let ["--balance",narrow,wide] := args then
    return ← ConstructionCheck.Balance.run narrow wide none
  if let ["--balance",narrow,wide,oracle] := args then
    return ← ConstructionCheck.Balance.run narrow wide (some oracle)
  if let ["--linear",root] := args then
    return ← ConstructionCheck.LinearStudy.run root

  if let ["--qa-pair",narrow,wide] := args then
    return ← ConstructionCheck.Quadratic.pair narrow wide
  if let ["--qa",root] := args then
    return ← ConstructionCheck.Quadratic.run root
  if let ["--windows",root] := args then
    return ← ConstructionCheck.Screening.windows root
  if let ["--route",fmt,root,oracle] := args then
    return ← ConstructionCheck.Trade.routing fmt root oracle
  if let ["--screen",root] := args then
    return ← ConstructionCheck.Screening.study root
  if let ["--screen",root,fmt] := args then
    return ← ConstructionCheck.Screening.panel root s!"validate-25-{fmt}" fmt 25 true
  if let ["--trade-report",r32,r64,v32,v64,out] := args then
    return ← ConstructionCheck.Trade.report r32 r64 v32 v64 out
  if let ["--rounding",root] := args then
    return ← ConstructionCheck.Trade.explain root
  if let ["--probes",single,dbl,oracle,out] := args then
    return ← ConstructionCheck.Trade.probeList single dbl oracle out
  if let ["--trade",mode,fmt,root,oracle] := args then
    return ← ConstructionCheck.Trade.run mode fmt root oracle none
  if let ["--trade",mode,fmt,root,oracle,grid] := args then
    return ← ConstructionCheck.Trade.run mode fmt root oracle (some grid)
  if let ["--accuracy",root,extra,anchors] := args then
    return ← ConstructionCheck.Accuracy.run root extra anchors
  if let ["--coverage",root] := args then
    return ← ConstructionCheck.Coverage.run root none none
  if let ["--coverage",root,anchors] := args then
    return ← ConstructionCheck.Coverage.run root (some anchors) none
  if let ["--panel",root,view,fmt] := args then
    return ← ConstructionCheck.Coverage.run root none
      (some (← ConstructionCheck.number view,fmt))
  if let ["--panel",root,anchors,view,fmt] := args then
    return ← ConstructionCheck.Coverage.run root (some anchors)
      (some (← ConstructionCheck.number view,fmt))
  let [root] := args | throw (IO.userError "expected native construction capture directory")
  Native.Replay.sectorEdges
  let ps ← ConstructionCheck.readPanels root
  IO.println "Ordered views [5,14,25,28]. Costs use observed PT prefixes. Ratios in ppm."
  for budget in #[75,90,100,110,125] do
    ConstructionCheck.compare ps budget {} (budget == 100)
  IO.println "Conditional common endpoints for incomplete pairs, observed costs for complete pairs"
  for budget in #[75,90,100,110,125] do
    ConstructionCheck.compare ps budget {paired := true} false
  ConstructionCheck.precision ps
