import LAv3NativeCheck
import FractalSharkProofs.ReferenceOrbit.LAv3Scheduling

/-!
Decision replay for persistent PT loops. Numerical traces are generated
once per policy and physical warp. The issue model, sector counts and
layout transformations never feed back into the lane calculation.
-/

open FractalSharkProofs.ReferenceOrbit.LAv3.Views
open FractalSharkProofs.ReferenceOrbit.LAv3.SIMT
open FractalSharkProofs.ReferenceOrbit.LAv3.Promotion
open Native
open FractalSharkProofs.ReferenceOrbit.LAv3.SIMT.Scheduling

namespace Study

-- Binary64 is a carrier for the integer-grid diagnostic, not a mixed
-- precision rendering strategy. Keep each HDR32 operation at 24 bits,
-- including ties to even. Two such mantissas multiply exactly in 53
-- bits. If an addition loses bits in the carrier the smaller operand
-- is already too small to affect rounding at 24 bits.
@[inline] def quant (p : Nat) (x : Float) : Float :=
  if p == 53 then x else
    let b := x.toBits
    let low : UInt64 := (b >>> 29) &&& 1
    Float.ofBits ((b + (0xfffffff : UInt64) + low) &&& 0xffffffffe0000000)

def encode (x : Int) : Float :=
  let shift := x.natAbs.log2+1-53
  let a := (x.natAbs >>> shift).toUInt64.toFloat.scaleB ((shift : Int)-384)
  if x < 0 then -a else a

def decode (x : Float) : Int :=
  if x == 0 then 0 else
  let b := x.abs.toBits
  let k := ((b >>> 52).toNat : Int)-1023-52+384
  let n := (((b &&& 0xfffffffffffff) ||| 0x10000000000000).toNat <<< k.toNat) >>> (-k).toNat
  if x < 0 then -(n : Int) else n

structure Z where
  x : Float
  y : Float
  deriving Inhabited, BEq

def encodePoint (a : Point) : Z := ⟨encode a.x,encode a.y⟩
def Z.grid (a : Z) : Point := ⟨decode a.x,decode a.y⟩
@[inline] def Z.norm (a : Z) : Float := max a.x.abs a.y.abs
@[inline] def Z.sq (a : Z) (p : Nat) : Float :=
  quant p (quant p (a.x*a.x) + quant p (a.y*a.y))
@[inline] def Z.add (a : Z) (p : Nat) (b : Z) : Z :=
  ⟨quant p (a.x+b.x),quant p (a.y+b.y)⟩

-- Match the floor division by 2^384 in Native.prod. Above 2^-332
-- even the low bit of a rounded binary64 product lies on the grid.
@[inline] def product (p : Nat) (x y : Float) : Float :=
  let a := quant p (x*y)
  if a == 0 || a.abs ≥ Float.ofBits ((691 : UInt64) <<< 52) then a
  else ((a.scaleB 384).floor).scaleB (-384)

@[inline] def Z.mul (a : Z) (p : Nat) (b : Z) : Z :=
  ⟨quant p (product p a.x b.x - product p a.y b.y),
   quant p (product p a.x b.y + product p a.y b.x)⟩

@[inline] def prepare (p : Nat) (d z : Z) : Z :=
  d.mul p ((Z.mk (2*z.x) (2*z.y)).add p d)

structure Entry where
  row : Row
  a : Z
  b : Z
  threshold : Float
  offset : Float
  upper : Nat
  hint : UInt8
  index : Nat
  fused : Bool
  deriving Inhabited

structure Table where
  data : Data
  orbit : Array Z
  rows : Array (Array Entry)
  entries : Nat
  center : Point
  cap : Nat
  bytes : Nat

def table (v : View) (data : Data) (flags : Array Bool) (cap : Nat) : IO Table := do
  let mut levels := #[]
  let mut base := 0
  for l in [:data.rows.size] do
    let mut rows := #[]
    let mut pos := 0
    for r in data.rows[l]! do
      requireData (pos == r.start && r.len > 0 &&
        (if l == 0 then r.fallback == pos else (data.rows[l-1]!)[r.fallback]!.start == pos))
        "invalid partition"
      let hint := pack r.len r.p
      requireData (span hint == 0 || (span hint == r.len && r.p ≤ bound hint)) "metadata"
      rows := rows.push (⟨r,encodePoint r.a,encodePoint r.b,encode r.p,encode r.q,
        (power r.p).toNat.log2,hint,base+rows.size,l == 0 && flags[rows.size]?.getD false⟩ : Entry)
      pos := pos+r.len
    requireData (pos+1 == data.ref.size) "incomplete table"
    levels := levels.push rows
    base := base+rows.size+1
  let w := if data.prec == 24 then 4 else 8
  return ⟨data,data.ref.map encodePoint,levels,base,anchor v,cap,
    base*(13*w+8)+levels.size*(8+2*w)⟩

structure Config where
  depth : Nat := 0
  minimum : Nat := 0
  -- Screen 0 prepares normally, 1 checks exponents, 2 tries the byte.
  screen : Nat := 1
  guardMax : Bool := false
  vote : Bool := false
  transform : Bool := false
  coarseOnly : Bool := false
  -- Recovery-only scheduling leaves the initial descent unchanged.
  afterReset : Bool := false
  limits : Limits := {}
  ballot : Filter := {}
  laneBits : Nat := 0
  warpBits : Nat := 0
  -- The oracle switches at a fixed cumulative PT count. The guarded
  -- prefix has no scheduled sibling, so enabling needs a new fallback.
  switchAt : Option Nat := none
  startFull : Bool := false
  stopSparse : Bool := false
  ballotStart : Nat := 0
  detail : Bool := false
  deriving Inhabited

def Config.full (c : Config) (clock : Nat) : Bool :=
  match c.switchAt with
  | none => c.minimum != 0
  | some boundary => (clock < boundary) == c.startFull

def Config.collective (c : Config) := c.ballot.quorum != 0 || c.warpBits != 0

def Config.depthAt (c : Config) (clock : Nat) :=
  if c.switchAt.isSome && !c.full clock then 3 else c.depth

inductive Origin where
  | initial | recovery | sibling | upper | chain | restart | descent
  deriving BEq, Inhabited, Repr, Hashable

-- A marker is a single dynamic issue site. Record immutable row numbers
-- for coalescing. The clock is the number of scalar attempts so far.
inductive Site where
  | reset | guardTest | search | scan | stage | gate | prepare | delivery
  | fallback | arm | length | exponent | hint | transformed | transformHit
  | offered | resume | ticket | score | quorum | matchRows | feedback | candidate
  deriving BEq, Inhabited, Hashable, Repr

structure Mark where
  clock : Nat
  segment : Nat
  tick : Nat
  visit : Nat
  site : Site
  row : Nat
  reusable : Bool := false
  carried : Bool := false
  origin : Origin := .initial
  length : Nat := 0
  deriving Inhabited

structure Lane where
  path : Replay.Trace := {}
  marks : Array Mark := #[]
  attempts : Nat := 0
  audits : Nat := 0
  fused : Nat := 0
  hits : Nat := 0
  skipped : Nat := 0
  signature : UInt64 := 0
  wins : Nat := 0
  deriving Inhabited

@[inline] def fingerprint (h : UInt64) (d : Z) (n i : Nat) :=
  mixHash (mixHash h (mixHash d.x.toBits d.y.toBits)) (mixHash n.toUInt64 i.toUInt64)

-- Measured squares use scale 2^768. The threshold exponent uses
-- 2^384, so the comparison below removes the common scale.
def rejects (md ms : Float) (upper : Nat) : Bool :=
  md > 0 && md ≤ ms &&
  (md.toBits >>> 52).toNat+(ms.toBits >>> 52).toNat+768 ≥ 2*upper+2046+6

-- A reset search always starts at row zero. Materialize the maximum
-- once per table, from the same reduced thresholds as the individual
-- tests. A failing comparison can suppress the whole search.
def maxBound (t : Table) (depth : Nat) : Float := Id.run do
  let mut b := 0.0
  for j in [:min depth t.rows.size] do
    b := max b (2.0*(t.rows[t.rows.size-1-j]!)[0]!.threshold)
  return b

-- Stop only at a reached sibling. Each pause retains the numerical
-- endpoint, PT workspace, and continuation without replaying earlier
-- decisions. The coordinator moves these arrays out before resuming.
structure Cursor where
  d : Z
  count : Nat
  level : Nat
  slot : Nat := 0
  i : Nat := 0
  due : Nat
  parent : Nat := 0
  sibling : Nat := 0
  enter : Bool := true
  carried : Option Nat := none
  reusable : Bool := false
  -- Persistent reverse lists keep a yield O(1) even when the old
  -- cursor remains shared by the coordinator for the current round.
  runs : List Replay.Run := []
  marks : List Mark := []
  start : Nat := 0
  run : Nat := 0
  clock : Nat := 0
  segment : Nat := 0
  tick : Nat := 0
  probe : Nat := 0
  epoch : Nat := 0
  audits : Nat := 0
  fused : Nat := 0
  hits : Nat := 0
  skipped : Nat := 0
  signature : UInt64 := 0
  searching : Bool := false
  promoted : Bool := false
  finished : Bool := false
  recovered : Bool := false
  window : Window := {}
  credit : Credit
  origin : Origin := .initial
  wins : Nat := 0
  pending : Bool := false
  deriving Inhabited

def beginLane (t : Table) (c : Config) (initial : WarpLane) : Cursor :=
  {d := encodePoint initial.d, count := initial.count, level := t.rows.size,
   due := t.orbit.size-1, finished := initial.done, credit := seed c.laneBits}

def Cursor.key (s : Cursor) := (s.clock,s.epoch,s.parent)

def earlier (x y : Nat × Nat × Nat) : Bool :=
  x.1 < y.1 || (x.1 == y.1 && (x.2.1 < y.2.1 || (x.2.1 == y.2.1 && x.2.2 < y.2.2)))

def Cursor.entry (s : Cursor) (t : Table) := (t.rows[s.parent-1]!)[s.sibling]!

-- A successful scalar reentry or sibling handoff starts a new
-- sequential reference run. Only scalar resets end a nested segment.
-- The split schedule is used exclusively on reset-only policies.
def advance (t : Table) (c : Config) (input : Point) (initial : WarpLane)
    (approved : Std.HashSet Nat) (check : Bool) (s : Cursor) (allow : Bool) :
    Option (Cursor ⊕ Lane) := do
  let p := t.data.prec
  let top := t.rows.size
  let last := t.orbit.size-1
  let q := encodePoint initial.q
  let b := maxBound t c.depth
  let guardBound := if c.switchAt.isSome then maxBound t 3 else b
  let mut d := s.d
  let mut count := s.count
  let mut level := s.level
  let mut slot := s.slot
  let mut i := s.i
  let mut due := s.due
  let mut parent := s.parent
  let mut sibling := s.sibling
  let mut enter := s.enter
  let mut carried := s.carried
  let mut reusable := s.reusable
  let mut runs := s.runs
  let mut marks := s.marks
  let mut start := s.start
  let mut run := s.run
  let mut clock := s.clock
  let mut segment := s.segment
  let mut tick := s.tick
  let mut probe := s.probe
  let mut epoch := s.epoch
  let mut audits := s.audits
  let mut fused := s.fused
  let mut hits := s.hits
  let mut skipped := s.skipped
  let mut signature := s.signature
  let mut searching := s.searching
  let mut promoted := s.promoted
  let mut finished := s.finished
  let mut recovered := s.recovered
  let mut window := s.window
  let mut credit := s.credit
  let mut origin := s.origin
  let mut wins := s.wins
  let mut pending := s.pending
  if pending then
    if allow then
      level := parent
      slot := sibling
      parent := 0
      probe := 0
      enter := true
      promoted := true
      carried := none
    else
      -- A declined sibling leaves the child at exactly the same
      -- reference cursor. Only the next due boundary moves.
      marks := List.cons ⟨clock,segment,tick,epoch*(top+1)+parent,.arm,(s.entry t).index,false,false,origin,0⟩ marks
      due := i+(s.entry t).row.len
      sibling := sibling+1
      if c.stopSparse then
        parent := 0
        due := last
        credit := {credit with active := false}
      pending := false
      origin := .chain
  for _ in [:(t.cap+1)*(top+3)] do
    if count ≥ t.cap || finished then break
    let mut mag := false
    let scalar := level == 0
    let mut sq := 0.0
    let mut dsq := 0.0
    if scalar then
      if run == 0 then
        start := i
        marks := List.cons ⟨clock,segment,tick,0,.resume,i,false,false,.initial,0⟩ marks
      let next := (prepare p d t.orbit[i]!).add p q
      i := i+1
      clock := clock+1
      run := run+1
      tick := run
      epoch := 0
      probe := 0
      let value := t.orbit[i]!.add p next
      sq := value.sq p
      if !(sq < 4) then
        finished := true
        break
      count := count+1
      dsq := next.sq p
      mag := sq < dsq
      d := if mag || i == last then value else next
      slot := i
      if !mag && i != last && (!c.full clock || i != due) then continue
    else
      let rows := t.rows[level-1]!
      let some e := rows[slot]? | none
      let r := e.row
      if i != r.start then none
      let visit := (epoch*(top+1)+level)*(t.cap+1)+probe
      let mark := fun site => Mark.mk clock segment tick visit site e.index false false origin r.len
      let stageOk := decide (q.norm < rows[0]!.offset)
      if !searching then
        if enter then marks := List.cons (mark .stage) marks
        if stageOk then marks := List.cons (mark .gate) marks
      let fits := stageOk && r.len ≤ t.cap-count && q.norm < e.offset
      let prepared := if fits then prepare p d t.orbit[i]! else default
      if fits then
        marks := List.cons {mark .prepare with reusable,carried := carried == some e.index} marks
      let eligible := fits && prepared.norm < e.threshold
      let next := if eligible then (e.a.mul p prepared).add p (e.b.mul p q) else default
      let value := if eligible then t.orbit[i+r.len]!.add p next else default
      if eligible then marks := List.cons (mark .delivery) marks
      let mut ok := eligible && value.sq p < 4
      if ok && e.fused then
        audits := audits+1
        let out := if value.norm < next.norm || i+r.len == last then value.grid
          else t.data.ref[i+r.len]!.add next.grid
        ok := localBudget t.data r d.grid input t.center out
        if ok then fused := fused+1
      if c.vote && searching && ok then
        marks := List.cons (mark .offered) marks
        ok := approved.contains clock
      if pending then
        pending := false
        if ok then wins := wins+1
        window := window.step c.limits ok
        if c.laneBits != 0 then credit := credit.update c.laneBits (if ok then 2 else 0) (if ok then 0 else 1)
      if !ok then
        origin := if clock == 0 && origin == .initial then .initial else .descent
        enter := true
        probe := 0
        carried := none
        reusable := fits && level > 1
        if searching then
          -- Failed speculation restores the exact scalar state.
          searching := false
          level := 0
          slot := 0
          reusable := false
          continue
        if stageOk then marks := List.cons (mark .fallback) marks
        if c.coarseOnly && level == 1 then
          parent := 0
          due := last
        else if c.full clock && (!c.afterReset || recovered) && window.live c.limits && credit.active then
          marks := List.cons (mark .arm) marks
          parent := level
          sibling := slot+1
          due := i+r.len
        level := level-1
        slot := r.fallback
        promoted := false
        continue
      if searching then
        recovered := true
        window := {}
        credit := seed c.laneBits
      if searching || promoted then
        origin := .chain
        hits := hits+1
        skipped := skipped+r.len
      -- An unsuccessful sibling can retain the existing PT workspace.
      -- Only a commit breaks the sequential orbit access stream.
      if run > 0 then
        runs := List.cons (⟨start,run⟩ : Replay.Run) runs
        run := 0
      searching := false
      promoted := false
      reusable := false
      enter := false
      count := count+r.len
      i := i+r.len
      slot := slot+1
      probe := probe+1
      mag := value.norm < next.norm
      d := if mag || i == last then value else next
      carried := if mag || i == last then none else some (e.index+1)
      signature := fingerprint signature d count i
    if count ≥ t.cap then break
    if mag || i == last then
      if scalar then
        recovered := false
        segment := segment+1
        marks := List.cons ⟨clock,segment,tick,0,.reset,0,false,false,.initial,0⟩ marks
        runs := List.cons (⟨start,run⟩ : Replay.Run) runs
        run := 0
        signature := fingerprint signature d count i
      i := 0
      slot := 0
      parent := 0
      due := last
      if scalar && c.transform && t.data.radius > 0 && last ≤ t.cap-count &&
          initial.q.cheb ≤ t.data.threshold then
        marks := List.cons ⟨clock,segment,tick,0,.transformed,0,false,false,.initial,0⟩ marks
        let w := (t.rows.back!)[0]!.a.mul p d
        if w.sq p ≤ encode t.data.radius then
          let a := castPoint p ((prod p t.data.slope initial.q).add t.data.intercept)
          let trial := ((w.mul p w).add p (encodePoint a)).mul p (encodePoint t.data.inverse)
          if trial.sq p < 4 then
            d := trial
            count := count+last
            marks := List.cons ⟨clock,segment,tick,0,.transformHit,0,false,false,.initial,0⟩ marks
            signature := fingerprint signature d count 0
            level := top
            enter := true
            hits := hits+1
            skipped := skipped+last
            continue
      let depth := c.depthAt clock
      if depth == 0 || (!scalar && (!c.full clock || (c.afterReset && !recovered) ||
          !(window.live c.limits && credit.active) || level == top)) then continue
      if !scalar then
        sq := d.sq p
        epoch := epoch+1
      let here := epoch*(top+1)
      if c.guardMax then
        marks := List.cons ⟨clock,segment,tick,here,.guardTest,0,false,false,.initial,0⟩ marks
        if sq ≥ (if depth == c.depth then b else guardBound) then continue
      marks := List.cons ⟨clock,segment,tick,here,.search,0,false,false,.initial,0⟩ marks
      for k in [:min depth (top-level)] do
        let r := (t.rows[top-1-k]!)[0]!
        marks := List.cons ⟨clock,segment,tick,here+k,.scan,r.index,false,false,
          if scalar then .recovery else .restart,r.row.len⟩ marks
        if r.row.len ≤ t.cap-count && q.norm < r.offset && sq < 2*r.threshold then
          origin := if scalar then .recovery else .restart
          searching := scalar
          promoted := !scalar
          level := top-k
          enter := false
          probe := 0
          break
      continue
    if !c.full clock || parent != level+1 || due != i then continue
    let some e := (t.rows[parent-1]!)[sibling]? | none
    if e.row.start != i then none
    epoch := epoch+1
    origin := if scalar then .sibling else .upper
    let mark := fun site => Mark.mk clock segment tick (if c.collective then epoch*(top+1)+parent else epoch) site e.index false false origin e.row.len
    if c.detail then marks := List.cons (mark .candidate) marks
    if c.limits.failures+c.limits.offers > 0 then marks := List.cons (mark .ticket) marks
    if c.laneBits != 0 then marks := List.cons (mark .score) marks
    let mut reject := false
    if c.minimum > 1 then
      marks := List.cons (mark .length) marks
      reject := decide (e.row.len < c.minimum)
    if !reject && scalar && c.screen != 0 then
      let coded := c.screen == 2 && span e.hint != 0
      if c.screen == 2 then marks := List.cons (mark .hint) marks
      if !coded then marks := List.cons (mark .exponent) marks
      let upper := if coded then 354+e.hint.toNat/8 else e.upper
      reject := rejects dsq sq upper
      -- Compare every suppressed preparation with the original gate.
      -- Additionally check the sufficient grid hypotheses on audit warps.
      if reject then
        let prep := prepare p d t.orbit[i]!
        if prep.norm < e.threshold then none
        if check then
          let z := t.data.ref[i]!
          let md := measure p d.grid
          let ms := measure p (castPoint p (z.add d.grid))
          let th := if coded then bound e.hint else e.row.p
          if !auditScreen .exponent z d.grid md ms th prep.grid then none
    if reject then
      window := window.step c.limits false
      if c.laneBits != 0 then credit := credit.update c.laneBits 0 1
      origin := .chain
      if !(window.live c.limits && credit.active) then
        parent := 0
        due := last
        continue
      marks := List.cons (mark .arm) marks
      sibling := sibling+1
      due := i+e.row.len
      continue
    pending := true
    if c.collective && clock ≥ c.ballotStart then
      marks := List.cons (mark .quorum) marks
      if c.ballot.slots != 0 then marks := List.cons (mark .matchRows) marks
      if c.ballot.span != 0 then marks := List.cons (mark .length) marks
      if c.warpBits != 0 then marks := List.cons (mark .feedback) marks
      return .inl ⟨d,count,level,slot,i,due,parent,sibling,enter,carried,reusable,runs,marks,
        start,run,clock,segment,tick,probe,epoch,audits,fused,hits,skipped,signature,searching,
        promoted,finished,recovered,window,credit,origin,wins,pending⟩
    level := parent
    slot := sibling
    parent := 0
    probe := 0
    enter := true
    promoted := true
    carried := none
  if count > t.cap || (!finished && count < t.cap) then none
  if run > 0 then runs := List.cons ⟨start,run⟩ runs
  return .inr ⟨{runs := runs.reverse.toArray,count},marks.reverse.toArray,clock,audits,fused,hits,skipped,signature,wins⟩

def lane (t : Table) (c : Config) (input : Point) (initial : WarpLane)
    (approved : Std.HashSet Nat) (check : Bool) : Option Lane := do
  let .inr out ← advance t c input initial approved check (beginLane t c initial) true | none
  return out

def inputs (v : View) (p i : Nat) : Array Point := Id.run do
  if v.id != 5 then
    let tile := neighborhood v (i/8)
    return (Array.range 32).map fun j => tile[pixelOrder 16 ((i%8)*32+j)]!
  let (col,band) := Replay.location i
  let pitch := max (v.ux-v.lx) (v.uy-v.ly)*unit/(1080*v.den)
  let step := rnd p pitch
  let center := rnd p (540*pitch)
  let mut xs := #[]
  for k in [:32] do
    let x := 16*col+k%16
    let y := 2*band+k/16
    if x < 1080 then
      xs := xs.push (⟨rnd p (x*step)-center,center-rnd p (y*step)⟩ : Point)
  return xs

-- An aligned window of 2^shift attempts is local to one reset
-- segment. Persistent PT instead has one cumulative clock. Search
-- depth, visit and instruction site remain distinct under both rules.
structure Key where
  segment : Nat
  time : Nat
  visit : Nat
  site : Site
  deriving BEq, Hashable

structure Group where
  mask : UInt32 := 0
  rows : Array Nat := #[]
  uncached : Array Nat := #[]
  uncarried : Array Nat := #[]
  both : Array Nat := #[]
  deriving Inhabited

def addRow (a : Array Nat) (n : Nat) := if a.contains n then a else a.push n

def groups (xs : Array Lane) (split : Bool) (shift : Nat) :
    Option (Std.HashMap Key Group) := do
  let mut acc : Std.HashMap Key Group := {}
  for j in [:xs.size] do
    let bit := (1 : UInt32) <<< j.toUInt32
    for m in xs[j]!.marks do
      let k : Key :=
        if !split then ⟨0,m.clock,m.visit,m.site⟩
        else if m.site == .resume then ⟨m.segment,0,m.visit,m.site⟩
        else ⟨m.segment,bucket (m.tick-1) shift,m.visit,m.site⟩
      let old := acc.getD k default
      if old.mask &&& bit != 0 then none
      let mut g := {old with mask := old.mask ||| bit,rows := addRow old.rows m.row}
      if m.site == .prepare then
        if !m.reusable then g := {g with uncached := addRow g.uncached m.row}
        if !m.carried then g := {g with uncarried := addRow g.uncarried m.row}
        if !m.reusable && !m.carried then g := {g with both := addRow g.both m.row}
      acc := acc.insert k g
  return acc

-- Each component instruction sees a set of sectors. A nonempty issue
-- costs one load even for a single byte. Independent allocations begin
-- on sector boundaries. Distinct row IDs can share a split-field sector.
def field (ids : Array Nat) (stride offset step count : Nat) : Nat := Id.run do
  if ids.size < 2 || stride ≥ 32 then return ids.size*count
  let mut total := 0
  for k in [:count] do
    let mut seen := #[]
    for i in ids do seen := addRow seen ((stride*i+offset+k*step)/32)
    total := total+seen.size
  return total

structure Bill where
  instructions : Nat := 0
  loads : Nat := 0
  sectors : Nat := 0
  deps : Nat := 0
  deriving Inhabited

def Bill.add (b : Bill) (inst ld sec dep : Nat) : Bill :=
  ⟨b.instructions+inst,b.loads+ld,b.sectors+sec,b.deps+dep⟩

-- The base includes four PT component loads per reference. A packed
-- access replaces only those issues. It earns no discount on LA fields.
def charge (w : Nat) (s : Site) (g : Group) (reuse carry split : Bool) : Bill := Id.run do
  let a := g.rows
  let n := a.size
  let stride := 13*w+8
  let refStride := if split then 3*w else stride
  let gateStride := if split then 4*w+8 else stride
  let gate := if split then 0 else 9*w
  match s with
  | .resume => return ⟨11,4,field a (4*w) 0 w 4,0⟩
  | .stage => return ⟨19,4,4,1⟩
  | .gate => return ⟨27,3,field a gateStride (gate+2*w) w 3,1⟩
  | .prepare =>
    let th := if reuse then g.uncached else a
    let refs := if reuse then (if carry then g.both else g.uncached)
      else if carry then g.uncarried else a
    let r := if refs.isEmpty then 0 else 3
    -- A cached preparation saves arithmetic and possibly the reference,
    -- but each participating lane must still check its own threshold.
    let sec := field refs refStride 0 w 3 + field a gateStride gate w 2
    return ⟨(if th.isEmpty then 5 else 50)+r,2+r,sec,1⟩
  | .delivery =>
    return ⟨90,9,6*n+field (a.map (·+1)) refStride 0 w 3,0⟩
  | .fallback => return ⟨6,1,field a gateStride (gate+4*w+4) 4 1,1⟩
  | .guardTest => return ⟨4,0,0,1⟩
  | .search => return ⟨19,0,0,1⟩
  | .scan => return ⟨63,9,4+field a gateStride gate w 5,1⟩
  | .ticket => return ⟨4,0,0,1⟩
  | .score => return ⟨8,0,0,1⟩
  | .quorum => return ⟨16,0,0,1⟩
  | .matchRows => return ⟨8,0,0,1⟩
  | .feedback => return ⟨24,0,0,2⟩
  | .arm => return ⟨4,0,0,1⟩
  | .length => return ⟨5,1,field a gateStride (gate+4*w) 4 1,1⟩
  | .exponent => return ⟨15,5,field a gateStride gate w 5,1⟩
  | .hint => return ⟨5,1,field a 1 0 1 1,1⟩
  | .transformed => return ⟨53,0,0,1⟩
  | .transformHit => return ⟨143,0,0,0⟩
  | _ => return {}

structure Schedule where
  passes : Nat
  ptSectors : Nat
  entry : Nat := 0
  scans : Nat := 0
  prep : Nat := 0
  rows : Nat := 0
  reloads : Nat := 0
  searchWork : Nat := 0
  first : Nat := 0
  tests : Nat := 0
  ballots : Nat := 0
  deriving Inhabited

def schedule (t : Table) (xs : Array Lane) (split : Bool) (shift : Nat)
    (variants : Bool) : Option (Schedule × Array Bill) := do
  let w := if t.data.prec == 24 then 4 else 8
  let paths := xs.map (·.path)
  let r : Runs := fun i j => ((paths[i]!.runs[j]?).getD default).attempts
  let m := paths.foldl (fun z x => max z x.runs.size) 0
  let mut offsets := #[0]
  if split then
    for j in [:m] do offsets := offsets.push (offsets.back!+peak r paths.size j)
  let passes := if split then offsets.back! else xs.foldl (fun z x => max z x.attempts) 0
  let secs := Replay.scalarSectors paths offsets split (w == 8)
  let mut sc : Schedule := {passes,ptSectors := secs}
  let mut raw := Array.replicate (if variants then 8 else 1) (Bill.mk (450+246*passes) (4*passes) secs 0)
  let issues ← groups xs split shift
  let mut workspaceSectors := 0
  for (k,g) in issues do
    let b := charge w k.site g false false false
    let after := k.segment != 0 || k.time != 0
    if after && k.site != .resume then sc := {sc with searchWork := sc.searchWork+b.instructions}
    match k.site with
    | .search => sc := {sc with entry := sc.entry+1}
    | .scan => sc := {sc with scans := sc.scans+1}
    | .prepare => if after then sc := {sc with prep := sc.prep+1}
    | .delivery =>
      if after then sc := {sc with rows := sc.rows+1}
      else sc := {sc with first := sc.first+1}
    | .resume =>
      sc := {sc with reloads := sc.reloads+1}
      workspaceSectors := workspaceSectors+b.sectors
    | .quorum => sc := {sc with ballots := sc.ballots+1}
    | .feedback => sc := {sc with ballots := sc.ballots+1}
    | .exponent | .hint => sc := {sc with tests := sc.tests+1}
    | _ => pure ()
    for i in [:raw.size] do
      let cost := if i == 0 then b else charge w k.site g (i ≥ 4) (i%2 == 1) (i%4 ≥ 2)
      raw := raw.modify i fun z => z.add cost.instructions cost.loads cost.sectors cost.deps
  let mut bills := #[]
  -- Five physical layouts, each with ordinary and reused preparation.
  for i in [:(if variants then 10 else 1)] do
    let layout := i%5
    let b := raw[(i/5)*4+#[0,1,0,2,3][layout]!]!
    let saved := if layout == 2 || layout == 4 then 4-w/4 else 0
    let loads := saved*(passes+sc.reloads)
    bills := bills.push {b with
      instructions := b.instructions-loads,loads := b.loads-loads
      sectors := b.sectors-saved*((secs+workspaceSectors)/4)}
  return (sc,bills)

-- The next cohort is determined by scalar clock, boundary visit and
-- parent stage. Idle lanes have no vote. Advancing a cohort cannot
-- introduce another offer at its own or an earlier key.
def cohort (t : Table) (c : Config) (xs : Array Point) (start : Array WarpLane)
    (audit : Bool) : Option (Array Lane) := do
  let mut pending : Array (Option Cursor) := Array.replicate xs.size none
  let mut lanes : Array Lane := Array.replicate xs.size default
  let mut credit := seed c.warpBits
  for i in [:xs.size] do
    match ← advance t c xs[i]! start[i]! {} audit (beginLane t c start[i]!) true with
    | .inr x => lanes := lanes.set! i x
    | .inl s => pending := pending.set! i (some s)
  for _ in [:xs.size*(t.cap+1)*(t.rows.size+1)] do
    let mut key := (t.cap+1,0,0)
    for o in pending do
      if let some s := o then
        if earlier s.key key then key := s.key
    if key.1 > t.cap then return lanes
    let mut participants := #[]
    let mut ids := #[]
    let mut ticks := 0
    for i in [:pending.size] do
      if let some s := pending[i]! then
        if s.key != key then continue
        participants := participants.push i
        let e := s.entry t
        ids := addRow ids e.index
        ticks := ticks+e.row.len
    let n := participants.size
    let allow := c.ballot.admit n ids.size ticks && credit.active
    let mut hits := 0
    for i in participants do
      let some s := pending[i]! | none
      pending := pending.set! i none
      let prior := s.wins
      match ← advance t c xs[i]! start[i]! {} audit s allow with
      | .inr x =>
        hits := hits+(x.wins-prior)
        lanes := lanes.set! i x
      | .inl u =>
        guard (earlier key u.key)
        hits := hits+(u.wins-prior)
        pending := pending.set! i (some u)
    guard (hits ≤ n && (allow || hits == 0))
    if c.warpBits != 0 then
      -- A second ballot observes only the current sibling delivery.
      -- When paused, use offer density alone to rebuild credit.
      let earned := if allow then (if hits ≥ 8 then 2 else 0) else (n/16)
      let spent := if allow && hits < 8 then 1 else 0
      credit := credit.update c.warpBits earned spent
  none

-- A vote is resolved before any of its speculative continuations.
-- Replaying from the first unresolved success avoids materializing
-- per-PT warp snapshots. Only later decisions can change.
def warp (t : Table) (c : Config) (xs : Array Point) (start : Array WarpLane)
    (audit : Bool) : Option (Array Lane) := do
  if c.collective then return ← cohort t c xs start audit
  let mut approved : Std.HashSet Nat := {}
  let mut floor := 0
  for _ in [:t.cap+1] do
    let lanes ← (Array.range xs.size).mapM fun i => lane t c xs[i]! start[i]! approved audit
    if !c.vote then return lanes
    let mut offers : Std.HashMap Nat Nat := {}
    for x in lanes do
      for m in x.marks do
        if m.site == .offered && m.clock > floor then
          offers := offers.insert m.clock (offers.getD m.clock 0 + 1)
    let mut next := t.cap+1
    for (k,n) in offers do
      if lanes.countP (fun x => x.attempts > k) == n then next := min next k
    if next > t.cap then return lanes
    approved := approved.insert next
    floor := next
  none

def same (xs ys : Array Lane) : Bool :=
  xs.size == ys.size && (xs.zip ys).all fun (x,y) =>
    x.path.count == y.path.count && x.attempts == y.attempts && x.signature == y.signature

def addBills (b : Bill) := [b.instructions,b.loads,b.sectors,b.deps]

-- One row per policy and physical warp. The eight interleaved strata
-- remain reconstructible from the warp number. Timings are derived only
-- by the reader. There is no measured candidate input to this loop.
def emit (index : Nat) (name : String) (t : Table) (lanes : Array Lane)
    (extra : List Nat) (split : Bool) (shift : Nat) (variants vote : Bool) (front : Nat) : IO Unit := do
  let some (s,bills) := schedule t lanes split shift variants |
    throw (IO.userError s!"{index} {name} duplicate participant")
  let sum := fun f : Lane → Nat => lanes.foldl (fun a l => a+f l) 0
  let rows := [lanes.size,sum (·.attempts),s.passes,s.entry,s.scans,s.prep,s.rows,s.reloads,
    s.searchWork,s.first,s.tests,s.ptSectors,sum (·.hits),sum (·.skipped),sum (·.audits),
    sum (·.fused)] ++ extra
  -- Voting needs a participation mask at each PT step and a ballot
  -- at each live reset. The 4,8,16,32 sensitivity is repriced offline.
  let votes := if vote then s.passes+s.entry else 0
  -- Unlike the free switch oracle, the deployable prefix pays a
  -- countdown and branch during its first PT loop and a final dispatch.
  let control := if front == 0 then 0 else 2*min front s.passes+4
  let amounts := bills.toList.flatMap fun b => addBills (b.add (16*votes+control) 0 0 0)
  IO.println s!"{index} {name} {t.bytes} {String.intercalate " " ((rows ++ [votes+s.ballots] ++ amounts).map toString)}"

def modes (family : String) (top : Nat) : Array (String × Config) := Id.run do
  let mut tests : Array (String × Config) := #[]
  if family == "reset" then
    tests := #[("base",{}),("reset",{depth := 3}),("guard",{depth := 3,guardMax := true}),
      ("one",{depth := 1,guardMax := true}),("all",{depth := top,guardMax := true}),
      ("period",{depth := 1}),("at",{transform := true}),("vote",{depth := 3,vote := true})]
  if family == "promotion" then
    tests := #[("plain",{depth := top,minimum := 1,screen := 0}),
      ("hint",{depth := top,minimum := 1,screen := 2}),
      ("sibling",{minimum := 1}),("combo",{depth := 3,guardMax := true,minimum := 1})]
    for m in [1,2,4,8,16,32,64] do
      tests := tests.push (s!"min{m}",{depth := top,minimum := m})
  if family == "fusion" then
    tests := #[("base",{}),("guard",{depth := 3,guardMax := true}),
      ("promote",{depth := top,minimum := 1})]
  if family == "contenders" then
    tests := #[("coarse",{depth := 3,guardMax := true,minimum := 1,coarseOnly := true}),
      ("coarseAll",{depth := top,guardMax := true,minimum := 1,coarseOnly := true}),
      ("coarseBase",{minimum := 1,coarseOnly := true}),
      ("guard8",{depth := 3,guardMax := true,minimum := 8}),
      ("all8",{depth := top,guardMax := true,minimum := 8}),
      ("guard32",{depth := 3,guardMax := true,minimum := 32}),
      ("guardHint",{depth := 3,guardMax := true,minimum := 1,screen := 2})]
  let guarded : Config := {depth := 3,guardMax := true}
  let full : Config := {depth := top,minimum := 1,guardMax := true}
  let resumed := {full with afterReset := true}
  if family == "adaptive" then
    tests := #[("base",{}),("guard",guarded),("deep",{guarded with depth := top}),
      ("full",full),("resume",resumed),("resume3",{resumed with depth := 3}),
      ("min1",{full with guardMax := false}),("at",{guarded with transform := true})]
  if family == "bounded" then
    for n in [1,4,16,64] do
      tests := tests.push (s!"miss{n}",{resumed with limits := {failures := n}})
    for n in [8,32,128] do
      for renew in [false,true] do
        tests := tests.push (s!"budget{n}r{renew.toNat}",{resumed with limits := {offers := n,renew}})
  if family == "credit" then
    for bits in [4,8] do
      tests := tests.push (s!"lane{bits}",{resumed with laneBits := bits})
      tests := tests.push (s!"warp{bits}",{resumed with warpBits := bits})
  if family == "cohort" then
    for quorum in [4,8,16,24,32] do
      for slots in [0,1,4] do
        tests := tests.push (s!"q{quorum}s{slots}",{resumed with ballot := {quorum,slots}})
    for span in [32,64,128] do
      tests := tests.push (s!"span{span}",{resumed with ballot := {quorum := 4,span}})
  if family == "switch" then
    for clock in [1,128,512,1024,2048,3072,4096] do
      for startFull in [true,false] do
        tests := tests.push (s!"switch{clock}f{startFull.toNat}",
          {full with switchAt := some clock,startFull})
  if family == "front" then
    -- Compare the one-way handoff with allowing dense promotion to
    -- continue after the same deadline. The deadline counts PT attempts.
    for limit in [16,32,64,96,128,160,192,256] do
      tests := tests.push (s!"front{limit}",{full with switchAt := some limit,startFull := true})
      if [32,64,128].contains limit then
        tests := tests.push (s!"dense{limit}",
          {full with ballotStart := limit,stopSparse := true,ballot := {quorum := 32}})
  if family == "stop" then
    for n in [4,16,24,32] do
      tests := tests.push (s!"stop{n}",{resumed with stopSparse := true,ballot := {quorum := n}})
      tests := tests.push (s!"early{n}",{full with stopSparse := true,ballot := {quorum := n}})
  if family == "events" then
    tests := #[("guard",{guarded with detail := true}),("full",{full with detail := true}),
      ("resume",{resumed with detail := true}),
      ("front128",{full with switchAt := some 128,startFull := true,detail := true}),
      ("dense32",{full with ballotStart := 32,stopSparse := true,ballot := {quorum := 32},detail := true})]
  if family == "hybrid" then
    tests := #[("front96",{full with switchAt := some 96,startFull := true}),
      ("dense32",{full with ballotStart := 32,stopSparse := true,ballot := {quorum := 32}})]
  if family == "frontPanel" then
    tests := #[("front128",{full with switchAt := some 128,startFull := true}),
      ("dense128",{full with ballotStart := 128,stopSparse := true,ballot := {quorum := 32}})]
  if family == "validation" then
    tests := #[("base",{}),("guard",guarded),("deep",{guarded with depth := top}),
      ("full",full),("resume",resumed),("stop16",{resumed with stopSparse := true,ballot := {quorum := 16}})]
  if family == "identity" then
    tests := #[("guard",guarded),("off",{full with switchAt := some 0,startFull := true}),
      ("resume",resumed),("allOffered",{resumed with ballot := {quorum := 1}})]
  return tests

-- Attribute by the origin of the *current* row. A chain continues
-- through ordinary sequential deliveries following a promotion.
-- These finer bins are descriptive only. They never split a billed
-- issue or pretend that the sum of accepted lengths saves warp passes.
def events (index : Nat) (name : String) (xs base : Array Lane) : IO Unit := do
  let mut groups : Std.HashMap (Nat × Nat × Site × Origin) (Array Nat × Nat × Nat) := {}
  for x in xs do
    for m in x.marks do
      if !([Site.candidate,.prepare,.delivery,.quorum,.scan].contains m.site) then continue
      let key := (m.clock,m.visit,m.site,m.origin)
      let (ids,n,span) := groups.getD key (#[],0,0)
      groups := groups.insert key (addRow ids m.row,n+1,span+m.length)
  let mut bins : Std.HashMap String (Array Nat) := {}
  for ((clock,_,site,src),(ids,n,span)) in groups do
    let phase := if clock == 0 then 0 else if clock < 128 then 1 else if clock ≤ 1024 then 2 else 3
    let live := xs.countP fun x => x.attempts ≥ clock
    let key := s!"{phase} {repr src} {repr site} {n} {ids.size}"
    let a := bins.getD key #[0,0,0,0]
    bins := bins.insert key #[a[0]!+1,a[1]!+span,a[2]!+live,a[3]!+(live == n).toNat]
  for (key,a) in bins do
    IO.println s!"bin {index} {name} {key} {String.intercalate " " (a.toList.map toString)}"
  let peak := fun v : Array Lane => v.foldl (fun n x => max n x.attempts) 0
  let old := peak base
  let now := peak xs
  let longest := (base.zip xs).countP fun (a,b) => a.attempts == old && b.attempts == now
  IO.println s!"path {index} {name} {old} {now} {longest}"


-- Audit the accelerated carrier on the old integer transitions at
-- selected anchors. Layout and grouping repricing consume the same
-- immutable trace, including the unsuccessful preparations.
def runStudy (args : List String) : IO Unit := do
  let family :: shard :: total :: view :: file :: options := args |
    throw (IO.userError "--study FAMILY SHARD TOTAL 5|26|28 MET|24|53 [LENGTH CAP uniform|irregular]")
  let some n := total.toNat? | throw (IO.userError "shard count")
  let some k := shard.toNat? | throw (IO.userError "shard index")
  let v := if view == "5" then view5 else if view == "26" then view26 else view28
  let native := file.endsWith ".met"
  let count := if v.id == 5 then 512 else 64
  let (size,cap,irregular) ← match options with
    | [] => pure (4096, if v.id == 5 then Replay.limit else 8192, false)
    | [size,cap,shape] => do
      requireData (["uniform","irregular"].contains shape &&
        (!native || (size == "0" && shape == "uniform"))) "use 0 CAP uniform for a native capture"
      pure (size.toNat!,cap.toNat!,shape == "irregular")
    | _ => throw (IO.userError "expected length, cap and shape")
  requireData (["5","26","28"].contains view && k < n && n ≤ count && cap > 0 &&
    (native || (v.id != 5 && ["24","53"].contains file && [4096,16384,65536].contains size)))
    "invalid study parameters"
  let data ← if native then readFor file v else pure (partitioned file.toNat! (anchor v) size irregular)
  let raw ← table v data #[] cap
  let tests := modes family raw.rows.size
  requireData (!tests.isEmpty) "unknown family"
  let mut tables := #[("",raw)]
  if family == "fusion" then
    let pitch := max (v.ux-v.lx) (v.uy-v.ly)*unit/(1080*v.den)
    let training := #[0,10,21,31].map fun i => (grid pitch)[i]!.add ⟨pitch/2,pitch/2⟩
    let cuts ← selectWidths data raw.center training cap true
    tables := #[]
    for width in [2,4,0] do
      let (d,flags) := rebuild data width (if width == 0 then cuts else #[])
      tables := tables.push (s!"f{width}_",← table v d flags cap)
  for i in [:count] do
    if i%n != k then continue
    let xs := inputs v data.prec i
    let starts := xs.map fun x => initialLane data x cap
    let some base := warp raw {} xs starts false | throw (IO.userError "baseline")
    let mut gold := #[]
    for (tag,t) in tables do
      for (label,c) in tests do
        let name := tag ++ label
        let some lanes := if name == "base" then some base else warp t c xs starts (i == 0) |
          throw (IO.userError s!"{name} invalid numerical trace {i}")
        if family == "events" then
          events i name lanes base
          continue
        if family == "identity" then
          if ["guard","resume"].contains name then gold := lanes
          else requireData (same gold lanes) s!"{name} changed trajectory {i}"
          continue
        if name == "reset" || name == "plain" then gold := lanes
        if !gold.isEmpty && ["guard","min1","hint"].contains name then
          requireData (same gold lanes) s!"{name} changed decisions {i}"
        if i == 0 && (name == "min1" || name == "base") then
          for j in [0,xs.size-1] do
            let policy := if name == "base" then Policy.baseline else .promote
            let some (m,s) := traverse t.data t.center xs[j]! cap policy .exponent .empty false |
              throw (IO.userError "grid traversal")
            requireData (m == lanes[j]!.path.count && s.scalar == lanes[j]!.attempts)
              s!"grid mismatch {name} {j} {m} {lanes[j]!.path.count} {s.scalar} {lanes[j]!.attempts}"
        let diffs := (lanes.zip base).countP fun (x,y) => x.path.count != y.path.count
        let extra := [diffs,lanes.foldl (fun a x => a+x.marks.countP (·.site == .reset)) 0]
        IO.println s!"counts {i} {name} {String.intercalate " " (lanes.toList.map fun x => toString x.path.count)}"
        let front := if ["front","frontPanel","hybrid"].contains family then
          c.switchAt.getD c.ballotStart else 0
        emit i name t lanes extra false 0 true c.vote front
        if name == "reset" then
          for shift in [:16] do
            emit i s!"nested{shift}" t lanes extra true shift false false 0
        if family == "reset" && name == "base" then emit i "split" t lanes extra true 0 false false 0

def viewOf (s : String) : IO View := do
  match s with
  | "5" => return view5
  | "26" => return view26
  | "28" => return view28
  | _ => throw (IO.userError "unknown view")

def parseNats (values : List String) : IO (Array Nat) := do
  let some nums := values.mapM String.toNat? | throw (IO.userError "invalid study row")
  return nums.toArray

-- A direct comparison is required only where the candidate changed
-- the reference answer. Share the direct recurrence between all such
-- policies for this pixel. The result cannot certify an exact orbit.
def auditFiles (args : List String) : IO Unit := do
  let view :: prec :: files := args | throw (IO.userError "--study-audit VIEW BITS FILE ...")
  let v ← viewOf view
  let (cap,files) := match files with
    | "--cap" :: limit :: rest => (limit.toNat!,rest)
    | _ => (if v.id == 5 then Replay.limit else 8192,files)
  requireData (["24","53"].contains prec) "expected 24 or 53 bits"
  let mut rows : Std.HashMap Nat (Std.HashMap String (Array Nat)) := {}
  for file in files do
    for raw in (← IO.FS.readFile file).splitOn "\n" do
      if !raw.startsWith "counts " then continue
      let _ :: id :: name :: fields := raw.trimAscii.toString.splitOn " " |
        throw (IO.userError "missing counts")
      let i := id.toNat!
      let r := rows.getD i {}
      let counts ← parseNats fields
      requireData (!r.contains name && counts.all (· ≤ cap)) "duplicate or invalid counts"
      rows := rows.insert i (r.insert name counts)
  requireData (!rows.isEmpty) "no study rows"
  for (i,r) in rows do
    let some base := r["base"]? | throw (IO.userError "supply the reset family as baseline")
    let xs := inputs v prec.toNat! i
    requireData (base.size == xs.size) "invalid baseline"
    let mut truth := Array.replicate xs.size (cap+1)
    for (name,x) in r do
      requireData (x.size == xs.size) "mismatched sample"
      let mut improved := 0
      let mut degraded := 0
      let mut neither := 0
      let mut flip := 0
      let mut worst := 0
      let mut closer := 0
      let mut farther := 0
      let mut oldError := 0
      let mut newError := 0
      let mut oldWorst := 0
      for j in [:x.size] do
        if x[j]! == base[j]! then continue
        if truth[j]! > cap then truth := truth.set! j (direct384 ((anchor v).add xs[j]!) cap)
        if x[j]! == truth[j]! then improved := improved+1
        else if base[j]! == truth[j]! then degraded := degraded+1
        else neither := neither+1
        if (x[j]! == cap) != (base[j]! == cap) then flip := flip+1
        let a := max (base[j]!-truth[j]!) (truth[j]!-base[j]!)
        let b := max (x[j]!-truth[j]!) (truth[j]!-x[j]!)
        if b < a then closer := closer+1
        if b > a then farther := farther+1
        oldError := oldError+a
        newError := newError+b
        oldWorst := max oldWorst a
        worst := max worst b
      IO.println s!"audit {i} {name} {improved} {degraded} {neither} {flip} {worst} {closer} {farther} {oldError} {newError} {oldWorst}"

-- Study output is deliberately additive. Aggregate before computing
-- ratios. Exclude the clock column and the counts lines from the costs.
abbrev Samples := Std.HashMap String (Std.HashMap Nat (Array Nat))

def readResults (files : List String) : IO (Samples × Samples) := do
  let mut data : Samples := {}
  let mut audits : Samples := {}
  for file in files do
    for line in (← IO.FS.readFile file).splitOn "\n" do
      if line.trimAscii.isEmpty || line.startsWith "counts " then continue
      let cols := line.trimAscii.toString.splitOn " "
      let audit := cols.head? == some "audit"
      let id :: name :: fields := (if audit then cols.tail else cols) |
        throw (IO.userError "missing policy")
      let v ← parseNats fields
      let i := id.toNat!
      let d := (if audit then audits else data).getD name {}
      requireData (!d.contains i && (if audit then v.size == 10 else
        v.size == (if name.startsWith "nested" || name == "split" then 24 else 60)))
        s!"invalid or duplicate {name} row {i}"
      if audit then audits := audits.insert name (d.insert i v)
      else data := data.insert name (d.insert i v)
  return (data,audits)

def aggregate (x : Std.HashMap Nat (Array Nat)) (n : Nat) : IO (Array (Array Nat)) := do
  requireData (x.size == n && x.contains 0) "wrong warp count"
  let mut sums := Array.replicate 9 (Array.replicate x[0]!.size 0)
  for (i,v) in x do
    requireData (i < n && v.size == x[0]!.size) "inconsistent warp"
    for g in [0,1+(i%32+i/32)%8] do
      sums := sums.modify g fun s => Array.zipWith (·+·) s v
  return sums

def scoreAt (x : Array Nat) (layout rate waitPrice dep : Nat) :=
  let off := 20+4*layout
  exposed x[off]! x[off+2]! x[off+3]! rate waitPrice dep

-- Each case and its descending control receive identical physical
-- layouts and preparation reuse. Also report the delta to unmodified
-- LA v2. The profile miss fraction is a scenario, not a per-site fact.
def summary (args : List String) : IO Unit := do
  let view :: prec :: files := args | throw (IO.userError "--study-summary VIEW BITS FILE ...")
  let v ← viewOf view
  requireData (["24","53"].contains prec) "expected 24 or 53"
  let n := if v.id == 5 then 512 else 64
  let (data,audits) ← readResults files
  let some baseline := data["base"]? | throw (IO.userError "missing descending baseline")
  let bs ← aggregate baseline n
  let b := bs[0]!
  if v.id == 5 && prec == "24" && data.contains "reset" then
    -- Reproduce the original integer-grid fixture before accepting
    -- alternative schedules from the accelerated numerical carrier.
    for (name,expected,attempts,sec) in [
        ("base",View5.baseline,View5.originalAttempts,View5.baselineSectors),
        ("reset",View5.candidate,View5.reentryAttempts,View5.candidateSectors),
        ("nested0",View5.current,View5.reentryAttempts,View5.currentSectors)] do
      let some sample := data[name]? | throw (IO.userError s!"missing {name}")
      let row := (← aggregate sample n)[0]!
      requireData (row[2]! == attempts && row[3]! == expected.passes && row[12]! == sec &&
        row[20]! == expected.instructions && row[21]! == expected.loads)
        s!"frozen replay mismatch {name}"
    let mut best := 0
    let mut delta := 10^20
    let mut last := 10^20
    for shift in [:16] do
      let some sample := data[s!"nested{shift}"]? | throw (IO.userError "missing nested grouping")
      let row := (← aggregate sample n)[0]!
      let x := row[4]!*36720
      let y := 1624162*n
      let err := (x-y)+(y-x)
      requireData (x ≤ last && row[3]! == View5.current.passes) "grouping regression"
      last := x
      if err < delta then
        best := shift
        delta := err
    IO.println s!"calibration window={2^best} passes"
  if v.id == 5 && prec == "24" && data.contains "resume" then
    requireData (b[20]! == View5.baseline.instructions && b[3]! == View5.baseline.passes)
      "View 5 baseline mismatch"
  IO.println "ratios in bp: original, matched, profile, adverse, min/max over eight groups"
  IO.println "counters: pixels attempts passes searches scans resumedPrep resumedRows workspaces resumedWork initialRows tests PTsectors hits hitSpan audits fused changed resets ballots"
  IO.println "each layout: instructions loads sectors dependencies, ratios, HDR32 View 5 time at 95/100/105% throughput"
  for name in data.keys.toArray.qsort (· < ·) do
    let sample := data[name]!
    let ss ← aggregate sample n
    let a := ss[0]!
    for (i,row) in sample do
      let width := if v.id == 5 && (Replay.location i).1 == 67 then 16 else 32
      requireData (row[0]! == (sample[0]!)[0]! && row[1]! == (baseline[i]!)[1]! &&
        row[1]! == width && row[3]! ≤ row[2]! && row[2]! ≤ row[1]!*row[3]!) "coverage or PT capacity"
    let metadata := if name == "hint" || name == "guardHint" then
      (if v.id == 5 then 4185 else 1024) else 0
    let bytes := a[0]!/n+metadata
    let columns := (a.size-20)/4
    IO.println s!"{name} bytes={bytes} counters={a.extract 1 20}"
    if let some audited := audits[name]? then
      let q := (← aggregate audited n)[0]!
      let mut worst := 0
      let mut oldWorst := 0
      for (i,r) in audited do
        requireData (r[0]!+r[1]!+r[2]! == (sample[i]!)[17]!) "changed count mismatch"
        worst := max worst r[4]!
        oldWorst := max oldWorst r[9]!
      IO.println s!"direct match gained/lost/neither/capChanges={q.extract 0 4} closer/farther/oldAbs/newAbs={q.extract 5 9} worst={oldWorst}/{worst}"
    else if !audits.isEmpty && columns == 10 then
      throw (IO.userError s!"missing audit {name}")
    for j in [:columns] do
      let k := 20+4*j
      let ratio := fun rate waitPrice dep =>
        10000*scoreAt a j rate waitPrice dep / scoreAt b j rate waitPrice dep
      let relative := (Array.range 8).map fun g => 10000*(ss[g+1]!)[k]! / (bs[g+1]!)[k]!
      let prices := #[a[k]!*10000/b[20]!,ratio 0 0 0,ratio 144 4 1,ratio 180 16 4,
        relative.foldl min 1000000,relative.foldl max 0]
      let times := if v.id == 5 && prec == "24" then
        #[9500,10000,10500].map (forecastNs View5.baselineNs b[20]! a[k]! ·) else #[]
      IO.println s!"{name} {j} {a.extract k (k+4)} {prices} ns={times}"
    -- Additional live registers have no universal instruction price.
    -- Bound their affordable throughput loss and price a hotter PT loop.
    if columns == 10 then
      let hot := #[0,2,4,8].map fun extra => a[20]!+extra*a[3]!
      IO.println s!"PT overhead {hot} minimum throughput bp={(a[20]!*10000+b[20]!-1)/b[20]!}"
    if a[19]! > 0 then
      let voteCosts := #[4,8,16,32].map fun p => a[20]!-16*a[19]!+p*a[19]!
      IO.println s!"vote prices {voteCosts}"

-- Hold out seven entire spatial groups per pilot. View 5 uses eight
-- adjacent column ranges. The prefix studies use the eight original
-- tiles. For the reduced sensitivity panel use warp zero of each tile.
def decision (args : List String) : IO Unit := do
  let view :: panel :: files := args |
    throw (IO.userError "--study-decision VIEW full|panel FILE ...")
  let v ← viewOf view
  requireData (panel == "full" || (panel == "panel" && v.id != 5)) "invalid panel"
  let (data,_) ← readResults files
  let n := if v.id == 5 then 512 else if panel == "panel" then 8 else 64
  let ids := (Array.range n).map fun i => if panel == "panel" then 8*i else i
  let region := fun i => if v.id == 5 then i%32/4 else i/8
  let mut labels := #[]
  for name in data.keys.toArray.qsort (· < ·) do
    if name == "split" || name.startsWith "nested" then continue
    let samples := data[name]!
    requireData (samples.size == n && ids.all samples.contains) s!"incomplete {name}"
    labels := labels.push name
  requireData (#["base","guard","full","resume"].all labels.contains) "need baseline and controls"
  for i in ids do
    let base := (data["base"]!)[i]!
    for name in labels do
      let x := (data[name]!)[i]!
      requireData (x[0]! == base[0]! && x[1]! == base[1]! &&
        x[3]! ≤ x[2]! && x[2]! ≤ x[3]!*x[1]!) "mismatched panel"
  -- Compare matched layouts and retain the original instruction
  -- denominators for the implementation decision.
  for j in [0,9] do
    let bill := fun (name : String) i => ((data[name]!)[i]!)[20+4*j]!
    let total := fun (name : String) => ids.foldl (fun a i => a+bill name i) 0
    let alternatives := labels.filter fun name => name.startsWith "switch"
    let mut pair := 0
    let mut switched := 0
    let mut any := 0
    let mut wins := 0
    let mut byView := "base"
    for name in labels do
      if total name < total byView then byView := name
    for i in ids do
      let short := min (bill "guard" i) (bill "full" i)
      pair := pair+short
      switched := switched+best short (alternatives.toList.map (bill · i))
      any := any+best short (labels.toList.map (bill · i))
      if bill "full" i < bill "guard" i then wins := wins+1
    IO.println s!"layout={j} base={total "base"} guard={total "guard"} resume={total "resume"} full={total "full"}"
    IO.println s!"oracle view={byView}/{total byView} pair={pair} switches={alternatives.size}/{switched} any={any} fullWins={wins}"
    for g in [:8] do
      let some k := ids.find? (fun i => region i == g) | throw (IO.userError "empty region")
      let held := ids.filter fun i => region i != g
      let control := if labels.contains "front128" then "front128" else "guard"
      let a := bill control k
      let b := bill "resume" k
      let policy := if useResume a b held.size then "resume" else control
      let sum := fun name => held.foldl (fun z i => z+bill name i) 0
      let actual := sum policy
      let oracle := min (sum control) (sum "resume")
      IO.println s!"pilot={k} holdout={held.size} choice={policy} guard={sum "guard"} base={sum "base"} cost={a+b} held={actual} regret={actual-oracle} charged={actual+a+b}"

-- Counter cross-check for the independent instruction sites. Fit
-- only search entries. Count stage descriptors and gates, actual
-- preparations and delivery groups separately on the same trace.
def calibration (args : List String) : IO Unit := do
  let [file] := args | throw (IO.userError "--study-sites View5.met")
  let data ← readData file
  requireData (data.prec == 24) "paired sites are HDR32"
  let t ← table view5 data #[] Replay.limit
  let mut sums := Array.replicate 8 0
  for i in [:512] do
    let xs := inputs view5 24 i
    let starts := xs.map fun x => initialLane data x t.cap
    let some lanes := warp t {depth := 3} xs starts false | throw (IO.userError "trace")
    let some g := groups lanes true 5 | throw (IO.userError "mask")
    for (k,_) in g do
      if k.segment == 0 then continue
      let fields := #[k.site == .search,k.site == .scan || k.site == .stage,
        k.site == .scan || k.site == .gate,k.site == .scan,k.site == .prepare,
        k.site == .delivery,k.site == .fallback,k.site == .resume]
      sums := Array.zipWith (·+·) sums (fields.map Bool.toNat)
  IO.println s!"search descriptor gate screen preparation delivery fallback workspace {sums}"

end Study

def main (args : List String) : IO Unit := do
  if args.head? == some "--study-decision" then return ← Study.decision args.tail
  if args.head? == some "--study-summary" then return ← Study.summary args.tail
  if args.head? == some "--study-sites" then return ← Study.calibration args.tail
  if args.head? == some "--study-audit" then return ← Study.auditFiles args.tail
  if args.head? == some "--study" then return ← Study.runStudy args.tail
  legacyMain args
