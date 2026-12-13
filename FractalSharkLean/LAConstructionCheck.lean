import LAv3NativeCheck
import FractalSharkProofs.ReferenceOrbit.LAv3Construction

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

-- Count+1 encodes a completed lane. Zero denotes a right-censored tail.
def checkLanes (r : Record) (a base : Array Nat) : IO Record := do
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
    let seed := (1664525*(w+1)+1013904223)%2^32
    let x := (1664525*seed+1013904223)%2^32
    let clipped := r.split == "legacy" && (w%32*2^32+x)*68/(32*2^32) == 67
    let mut resets : Std.HashSet Nat := {}
    let mut paths : Array Native.Replay.Trace := #[]
    let mut passes := 0
    let mut upper := 0
    let mut gain := 0
    let mut loss := 0
    let mut floor : Int := cap
    let mut projectedPeak := 0
    for _ in [:(if clipped then 16 else 32)] do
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
      let p := if n == 0 then 1000000 else min n cap - start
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
          (b == 0 && n != 0 && n-1 < old+1000000) then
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

def price (r : Record) (model : Prices) (upper : Bool) : Nat :=
  let hdr := r.fmt.startsWith "hdr"
  let pt := if upper then r.upper else r.pt
  let t := r.la
  let body := if hdr then t.instructions else
    12*t.stages + 14*t.gates + 12*t.prepares + 18*t.deliveries + 6*t.fallbacks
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

end ConstructionCheck

def main (args : List String) : IO Unit := do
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
