module

import FractalSharkProofs.ReferenceOrbit.LosslessImagina
import FractalSharkProofs.ReferenceOrbit.OrbitStorageMode

open FractalSharkProofs.ReferenceOrbit.OrbitStorage

/-! Independent replay of the native OrbitStorageTrace fixtures. Input is the
field stream from the test executables and each exact Imagina companion. -/
open FractalSharkProofs.ReferenceOrbit.Lossless
open FractalSharkProofs.ReferenceOrbit.Lossless.Native

namespace OrbitStorageCheck

structure Input where
  bytes : ByteArray
  pos : Nat := 0

abbrev Read := StateT Input (Except String)

def word : Read Nat := do
  let s ← get
  if s.pos + 8 > s.bytes.size then throw s!"truncated word at byte {s.pos}"
  let mut n := 0
  for i in [:8] do
    n := n ||| (s.bytes[s.pos+i]!.toNat <<< (8*i))
  set {s with pos := s.pos+8}
  return n

def bit : Read Bool := do
  match ← word with
  | 0 => return false
  | 1 => return true
  | _ => throw "invalid boolean"

def array {α : Type} (read : Read α) : Read (Array α) := do
  let n ← word
  let s ← get
  if n > (s.bytes.size-s.pos)/8 then throw "invalid array length"
  let mut xs := Array.emptyWithCapacity n
  for _ in [:n] do xs := xs.push (← read)
  return xs

structure Header where
  gpu : Bool
  version : Nat
  hdr : Bool
  paired : Bool
  source : Nat
  counter : Nat
  limit : Nat
  columns : Nat
  rows : Nat

def header : Read Header := do
  if (← word) != 0x46534f53 then throw "expected FSOS"
  return ⟨← bit,← word,← bit,← bit,← word,← word,← word,← word,← word⟩

inductive Backing where
  | uncompressed (data : Array Point)
  | lossyRC (points : Array (Nat × Point))
  | lossless (blocks : Wire)

def Backing.mode : Backing → Mode
  | .uncompressed _ => .uncompressed
  | .lossyRC _ => .lossyRC
  | .lossless b => .lossless b.method

def Backing.blocks : Backing → Option Wire
  | .lossless b => some b
  | _ => none

def point : Read Point := do
  return ⟨← word,← word,← word⟩

def orbit : Read Backing := do
  let tag ← word
  if tag = 0 then return .uncompressed (← array point)
  if tag = 1 then return .lossyRC (← array (do return (← word,← point)))
  let m ← match tag with
    | 2 => pure Method.fma
    | 3 => pure Method.fmaBitmap
    | 4 => pure Method.fixedBitmap
    | _ => throw "unknown predictor"
  return .lossless ⟨m,← bit,← word,← word,← word,← word,← word,← word,
    ← array word,← array word,← array word⟩

/-- Three triples of words for the complex fields, two pairs for the
thresholds, then the step length. Keep the occurrence link separate. -/
structure Entry where
  payload : Array Nat
  link : Nat
  deriving BEq

def entry : Read Entry := do
  let mut fields := #[]
  for _ in [:14] do fields := fields.push (← word)
  return ⟨fields,← word⟩

structure Level where
  base : Nat
  count : Nat
  c : Nat
  e : Nat
  deriving BEq

structure Jump where
  kind : Nat
  start : Nat
  length : Nat
  level : Nat
  slot : Nat
  deriving BEq

structure Frame where
  samples : Array Point
  rows : Array Entry
  levels : Array Level
  events : Array Jump
  counts : Array Nat

def frame : Read Frame := do
  let samples ← array point
  let rows ← array entry
  let levels ← array (do return (⟨← word,← word,← word,← word⟩ : Level))
  let events ← array (do return (⟨← word,← word,← word,← word,← word⟩ : Jump))
  return ⟨samples,rows,levels,events,← array word⟩

structure Trace where
  config : Header
  backing : Backing
  recordWords : Nat
  directory : Array Nat
  physical : Array Entry
  dense : Frame
  observed : Frame

def trace : Read Trace := do
  let t := Trace.mk (← header) (← orbit) (← word) (← array word) (← array entry) (← frame) (← frame)
  let s ← get
  if s.pos != s.bytes.size then throw "unexpected trailing bytes"
  return t

def u64 (words : Array Nat) (i : Nat) : Except String Nat := do
  return (← item words i) + ((← item words (i+1)) <<< 32)

def Trace.checkRows (t : Trace) : Except String Unit := do
  let n := t.dense.rows.size
  let r := t.recordWords
  let dir := t.directory
  let step := 1 + t.config.counter/32
  let pages := (n+4095)/4096
  ensure (n > 0 && n == t.observed.rows.size) "invalid logical LA count"
  ensure (dir.size == if r = 0 then 0 else r+4*pages) "invalid directory length"
  ensure (dir.all (fun v => v < 2^32)) "index lane exceeds uint32"
  let mut used := 0
  let mut canonical := 0
  let mut base := 0
  for j in [:pages] do
    let start := 4096*j
    if start % (2^32) == 0 then base := canonical
    let page := r+4*j
    let first ← if r == 0 then pure start else u64 dir page
    let offsetWords ← if r == 0 then pure (2^64-1) else u64 dir (page+2)
    let indexed := offsetWords != 2^64-1
    if indexed then
      ensure (base == first && offsetWords == used) "wrong partition or occurrence offset"
    else ensure (first == canonical) "noncontiguous dense page"
    for slot in [:min 4096 (n-start)] do
      let k := start+slot
      let mut id := first+slot
      let mut link := none
      if indexed then
        let location := offsetWords + step*slot
        id := first + (← item dir location)
        link ← if step == 3 then some <$> u64 dir (location+1) else some <$> item dir (location+1)
        used := used + step
      ensure (id ≤ canonical) "forward payload ID"
      if id = canonical then canonical := canonical + 1
      let source ← item t.physical id
      let logical := {source with link := link.getD source.link}
      if logical != (← item t.dense.rows k) || logical != (← item t.observed.rows k) then
        throw s!"LA payload, step or fallback mismatch at row {k}"
  ensure (used == r && canonical == t.physical.size) "unused records or payloads"
  ensure (t.dense.levels == t.observed.levels) "stage descriptor mismatch"
  let mut first := 0
  let mut previous := 0
  let mut children := t.dense.samples.size-1
  for s in t.dense.levels do
    ensure (first == s.base && s.count > 0 && first+s.count < n) "stage range"
    let mut covered := 0
    let mut child := 0
    for k in [:s.count] do
      let row ← item t.dense.rows (first+k)
      let length ← item row.payload 13
      ensure (length > 0 && row.link < children && row.link == child) "invalid descent"
      if first == 0 then
        child := child + length
      else
        -- Each parent is a composition of consecutive complete children.
        -- Check the exact start and end, not just that its link is in range.
        let mut sum := 0
        for j in [child:children] do
          let sub ← item t.dense.rows (previous+j)
          sum := sum + (← item sub.payload 13)
          child := child + 1
          if sum ≥ length then break
        ensure (sum == length) "parent step splits a child"
      covered := covered + length
    ensure (child == children) "unclaimed children"
    previous := first
    ensure (covered + 1 == t.dense.samples.size) "LA stage does not cover reference"
    first := first + s.count+1
    children := s.count
  ensure (first == n) "unclaimed logical rows"

def Trace.checkCounts (t : Trace) : Except String Unit := do
  let c := t.config
  let d := t.dense
  let x := t.observed
  ensure (c.limit < 2^c.counter && c.columns*c.rows == d.counts.size && d.counts.size > 0)
    "invalid counter plane"
  ensure (d.counts.size == x.counts.size) "missing pixel counts"
  for i in [:d.counts.size] do
    let a ← item d.counts i
    let b ← item x.counts i
    if a > c.limit || a != b then throw s!"pixel {i} differs: {a} vs {b}"
  ensure (d.events.size > 0 && d.events == x.events) "different first-pixel transitions"
  let mut total := 0
  let mut terminal := false
  for e in x.events do
    ensure (!terminal && total == e.start && total + e.length ≤ c.limit) "pixel budget"
    match e.kind with
    | 0 =>
      ensure (!c.gpu && e.length ≤ 1 && e.slot+1 < d.samples.size) "scalar transition"
      terminal := e.length == 0
    | 1 =>
      let s ← item x.levels e.level
      let row ← item x.rows (s.base+e.slot)
      ensure (e.slot < s.count && e.length == (← item row.payload 13)) "jump length"
    | 2 => ensure (e.length > 0) "empty transform"
    | 3 =>
      ensure (c.gpu && (e.length == 0 || e.slot+1 < d.samples.size)) "scalar handoff"
      terminal := true
    | _ => throw "unknown event"
    total := total + e.length
  ensure (total == (← item x.counts 0)) "events do not reproduce the first count"

/-- An independent bit-at-a-time CRC-64/ECMA-182. This uses neither the
C++ lookup table nor its stream wrapper. -/
def crc64 (data : ByteArray) (count : Nat) : UInt64 := Id.run do
  let mut crc : UInt64 := 0
  for i in [:count] do
    crc := crc ^^^ (data[i]!.toUInt64 <<< 56)
    for _ in [:8] do
      crc := if crc >>> 63 == 1 then (crc <<< 1) ^^^ 0x42f0e1eba9ea3693 else crc <<< 1
  return crc

def wordAt (data : ByteArray) (pos : Nat) : Except String Nat := do
  return (← word.run ⟨data,pos⟩).1

/-- Check both counted preview arrays in the bundled 64-bit Imagina
layout, then compare every predictor word, offset, and span in the actual
appended block to the independently replayed runtime reference. -/
def Trace.checkFile (t : Trace) (data : ByteArray) : Except String Unit := do
  let some wire := t.backing.blocks | throw "expected a packed trace"
  let c := t.config
  let atByte := wordAt data
  let footer := data.size - 32
  ensure (data.size ≥ 64 && (← atByte 0) == Interchange.signature.toNat &&
    (← atByte 8) == Interchange.marker.toNat && (← atByte 16) == 32 &&
    (← atByte footer) == Interchange.footer.toNat) "invalid Imagina envelope"
  let offset ← atByte (footer+8)
  let bytes ← atByte (footer+16)
  ensure (offset + bytes == footer) "invalid footer bounds"
  ensure ((crc64 data (footer+24)).toNat == (← atByte (footer+24))) "wrong CRC-64"
  let ref ← atByte 24
  ensure (ref > 32 && ref < offset && data[ref]!.toNat == (if c.hdr then 1 else 0))
    "invalid preview reference header"
  -- ReferenceHeader is one byte, followed by the 48-byte precision
  -- record and 192-byte LA header (RefIt follows the complex center).
  ensure ((← atByte (ref+1+48+16)) + 1 == t.dense.samples.size) "preview length mismatch"
  let points := ref+1+48+192
  let rebases := points + 8 + (← atByte points) * (if c.hdr then 40 else 24)
  ensure (rebases + 8 + (← atByte rebases)*8 == offset) "wrong end of counted Imagina preview"
  let field := fun n => atByte (offset+8*n)
  let flags := (if c.hdr then 1 else 0) + (if c.source == 32 then 2 else 0) +
               (if c.counter == 64 then 4 else 0) + (if c.paired then 8 else 0)
  ensure ((← field 0) == Interchange.block.toNat && (← field 1) == Interchange.version.toNat &&
    (← field 2) == flags && (← field 4) == c.limit && (← field 11) == t.dense.samples.size)
    "incorrect source type or count"
  let tag := match wire.method with
    | .fma => 0 | .fixedBitmap => 2 | .fmaBitmap => 3
  ensure ((← field 9) == tag && (← field 10) == wire.blockSize && (← field 12) == wire.physical &&
    2*(← field 13) == wire.spans.size && (← field 14) == wire.words.size) "incorrect stream directory"
  let widen := fun n => if c.source == 64 then n else
    (packFloat 64 (unpackFloat (BitVec.ofNat 32 n))).toNat
  ensure ((← field 15) == widen wire.cx && (← field 16) == widen wire.cy &&
    (← field 17) == wire.fx && (← field 18) == wire.fy) "incorrect stored predictor center"
  let mut k := 19
  for _ in [:6] do
    let precision ← field k
    let signed ← field (k+2)
    let limbs := if signed < 2^63 then signed else 2^64 - signed
    ensure (precision > 0 && precision ≤ 64000000 && limbs ≤ precision / 64 + 2)
      "bad coordinate length"
    k := k + 3 + limbs
  for stream in [wire.words,wire.offsets,wire.spans] do
    for expected in stream do
      ensure ((← field k) == expected) s!"wrong saved orbit word {k}"
      k := k+1
  ensure (offset+8*k == footer) "trailing exact data"

/-- The dense baseline is the original for all exact modes, and RC replay
for the lossy mode. Compare independently serialized storage at every index
for which it retains the input words, including both signed HDR exponents. -/
def Backing.verify (data : Backing) (c : Header) (baseline : Array Point) : Except String Unit := do
  match data with
  | .uncompressed xs =>
    ensure (xs == baseline) "raw vector differs from rendered samples"
  | .lossyRC points =>
    ensure (!points.isEmpty) "missing RC origin"
    let mut next := 0
    for (index,z) in points do
      ensure (if next == 0 then index == 0 else next ≤ index) "unordered RC waypoints"
      ensure ((← item baseline index) == z) "RC waypoint differs from rendered sample"
      next := index+1
  | .lossless wire => wire.verify c.source c.hdr c.paired baseline

def Trace.verify (t : Trace) : Except String Unit := do
  let c := t.config
  ensure ((c.version == 2 || c.version == 3) && (c.gpu || c.version == 2) &&
    (c.source == 32 || c.source == 64) && (c.counter == 32 || c.counter == 64) &&
    (!c.paired || c.source == 64)) "unsupported layout"
  ensure (t.observed.samples.size > 1 && t.dense.samples == t.observed.samples)
    "native reader differs from baseline"
  t.backing.verify c t.dense.samples
  t.checkRows
  t.checkCounts

structure Coverage where
  gpu : Bool
  version : Nat
  bits : Nat
  paired : Bool
  hdr : Bool
  mode : Mode
  indexed : Bool
  direct : Bool
  counter : Nat
  deriving BEq, Repr

def Trace.coverage (t : Trace) : Coverage :=
  let c := t.config
  ⟨c.gpu,c.version,c.source,c.paired,c.hdr,t.backing.mode,t.recordWords > 0,
    t.backing.blocks.any Wire.direct,c.counter⟩

def complete (cases : Array Coverage) : Except String Unit := do
  for gpu in [false,true] do
    for version in [2,3] do
      if !gpu && version == 3 then continue
      for (bits,paired) in [(32,false),(64,false),(64,true)] do
        if paired && !gpu then continue
        for hdr in [false,true] do
          if !hdr && !gpu then continue
          for mode in methods do
            unless cases.any (fun c => c.gpu == gpu && c.version == version && c.bits == bits &&
              c.paired == paired && c.hdr == hdr && c.mode == mode) do
              throw s!"missing version {version} on GPU={gpu} {bits}-bit paired={paired} HDR={hdr} {repr mode}"
      let group := cases.filter fun c => c.gpu == gpu && c.version == version
      unless group.any (fun c => c.indexed) do
        throw s!"no physical row reuse for version {version} GPU={gpu}"
      for bits in [32,64] do
        unless group.any (fun c => c.counter == bits) do
          throw s!"missing {bits}-bit counters for version {version} GPU={gpu}"
      if gpu then
        unless group.any (fun c => c.direct) do
          throw s!"missing direct dictionary for version {version}"

/-- Change one field at a time. Each rejection exercises a different data
boundary, including a count away from the separately traced first pixel. -/
def negative (t : Trace) : Except String Unit := do
  let x := t.observed
  let last ← item x.counts (x.counts.size-1)
  let pixel := {x with counts := x.counts.setIfInBounds (x.counts.size-1) (last ^^^ 1)}
  ensure ({t with observed := pixel}.checkCounts.isOk == false) "accepted corrupt count"
  let e ← item t.physical 0
  let len ← item e.payload 13
  let bad := {e with payload := e.payload.setIfInBounds 13 (len ^^^ 1)}
  let changed := {t with physical := t.physical.setIfInBounds 0 bad}
  ensure (!changed.checkRows.isOk) "accepted corrupt payload"
  if t.recordWords > 0 then
    let id := {t with directory := t.directory.setIfInBounds 0 (2^32-1)}
    ensure (!id.checkRows.isOk) "accepted corrupt payload ID"
    let word ← item t.directory 1
    let link := {t with directory := t.directory.setIfInBounds 1 (word ^^^ 1)}
    ensure (!link.checkRows.isOk) "accepted corrupt fallback link"
  let badBacking ← match t.backing with
    | .uncompressed xs => do
      let first ← item xs 0
      pure (Backing.uncompressed (xs.setIfInBounds 0 {first with e := first.e ^^^ 1}))
    | .lossyRC points => do
      let first ← item points 0
      pure (Backing.lossyRC (points.setIfInBounds 0 (0,{first.2 with x := first.2.x ^^^ 1})))
    | .lossless s => pure (Backing.lossless {s with offsets := s.offsets.setIfInBounds 0 1})
  ensure (!(badBacking.verify t.config t.dense.samples).isOk) "accepted corrupt physical orbit"

def run (data : ByteArray) (companion : Option ByteArray) (mutate : Bool) : Except String (Coverage × Nat) := do
  let (t,_) ← trace.run ⟨data,0⟩
  t.verify
  if t.backing.blocks.isSome then
    let some file := companion | throw "missing exact Imagina companion"
    t.checkFile file
    if mutate then
      let broken : ByteArray := ⟨file.data.setIfInBounds 8 (file[8]! ^^^ 1)⟩
      ensure (!(t.checkFile broken).isOk) "accepted damaged exact marker"
      ensure (!(t.checkFile (file.extract 0 (file.size-1))).isOk) "accepted truncated exact file"
  if mutate then negative t
  return (t.coverage,t.dense.counts.size)

end OrbitStorageCheck

public def main (args : List String) : IO UInt32 := do
  let mut paths := #[]
  for arg in args do
    if arg == "--require-all" || arg == "--negative" then continue
    let path := System.FilePath.mk arg
    if ← path.isDir then
      for file in ← path.readDir do
        if file.path.extension == some "fsos" then paths := paths.push file.path
    else paths := paths.push path
  if paths.isEmpty then
    IO.eprintln "Usage: orbit-storage-check [--require-all] [--negative] DIRECTORY|FILE.fsos ..."
    return 1
  let mut cases := #[]
  let mut pixels := 0
  for path in paths do
    let data ← IO.FS.readBinFile path
    let im := System.FilePath.mk (path.toString ++ ".im")
    let companion ← if ← im.pathExists then some <$> IO.FS.readBinFile im else pure none
    match OrbitStorageCheck.run data companion (args.contains "--negative") with
    | .error msg =>
      IO.eprintln s!"{path}: {msg}"
      return 1
    | .ok (coverage,n) =>
      cases := cases.push coverage
      pixels := pixels+n
      IO.println s!"verified {path} ({n} pixels)"
  if args.contains "--require-all" then
    if let .error msg := OrbitStorageCheck.complete cases then
      IO.eprintln msg
      return 1
  IO.println s!"checked {cases.size} dense/candidate trace pairs and {pixels} pixel counts"
  return 0
