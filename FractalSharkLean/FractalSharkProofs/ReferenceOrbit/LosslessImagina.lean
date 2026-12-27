module

public import FractalSharkProofs.ReferenceOrbit.LosslessWire

/-! The interchange envelope uses byte offsets even when the Imagina
location makes the first packed word unaligned. The integrity function is
arbitrary. Round-trip correctness needs agreement, not collision freedom. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.Lossless.Interchange

abbrev Word := BitVec 64
abbrev Bytes := List Byte

def octet (x : Word) (k : Nat) : Byte := (x >>> k).setWidth 8

def join (a b c d e f g h : Byte) : Word :=
  a.setWidth 64 ||| (b.setWidth 64 <<< 8) ||| (c.setWidth 64 <<< 16) |||
    (d.setWidth 64 <<< 24) ||| (e.setWidth 64 <<< 32) ||| (f.setWidth 64 <<< 40) |||
    (g.setWidth 64 <<< 48) ||| (h.setWidth 64 <<< 56)

theorem join_octets (x : Word) :
    join (octet x 0) (octet x 8) (octet x 16) (octet x 24)
      (octet x 32) (octet x 40) (octet x 48) (octet x 56) = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [join,octet,hi]
  grind

def emit : List Word → Bytes
  | [] => []
  | x :: xs => octet x 0 :: octet x 8 :: octet x 16 :: octet x 24 ::
      octet x 32 :: octet x 40 :: octet x 48 :: octet x 56 :: emit xs

def read : Nat → Bytes → Option (List Word × Bytes)
  | 0, rest => some ([],rest)
  | n+1, a :: b :: c :: d :: e :: f :: g :: h :: rest =>
      (read n rest).map (fun (xs,tail) => (join a b c d e f g h :: xs,tail))
  | _, _ => none

theorem emit_size (xs : List Word) : (emit xs).length = xs.length * 8 := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [emit,ih,Nat.add_mul]

theorem read_emit (xs : List Word) (rest : Bytes) :
    read xs.length (emit xs ++ rest) = some (xs,rest) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [emit,read,ih,join_octets]

def splitEnd (xs : Bytes) (n : Nat) := (xs.take (xs.length-n),xs.drop (xs.length-n))

theorem splitEnd_append (a b : Bytes) (n : Nat) (h : b.length = n) :
    splitEnd (a ++ b) n = (a,b) := by
  simp [splitEnd,h]

def signature : Word := 0x000a0d56504d49ff
def marker : Word := 0x5443415845534646
def block : Word := 0x544942524f534646
def version : Word := 1
def footer : Word := 0x444e455846534646

/-- The remainder of the conventional file starts at the LocationOffset field
and includes both offsets, location, reference and counted vectors. -/
def preview (im : Bytes) := emit [signature,marker] ++ im

def payload (xs : List Word) := emit (block :: version :: xs)

def locator (offset size : Nat) :=
  emit [footer,BitVec.ofNat 64 offset,BitVec.ofNat 64 size]

def assemble (crc : Bytes → Word) (im : Bytes) (xs : List Word) :=
  let signed := (preview im ++ payload xs) ++ locator (preview im).length (payload xs).length
  signed ++ emit [crc signed]

/-- Any conventional reader consuming exactly the preview sees the
original bytes up to its last counted item, even with a nonempty trailer. -/
theorem counted_preview (crc : Bytes → Word) (im : Bytes) (xs : List Word) :
    (assemble crc im xs).take (preview im).length = preview im := by
  simp only [assemble,List.append_assoc,List.take_left]

def recover (crc : Bytes → Word) (file : Bytes) : Option (List Word) := do
  let (signed,digest) := splitEnd file 8
  guard (digest = emit [crc signed])
  let (data,trailer) := splitEnd signed 24
  let some ([tag,offset,size],[]) := read 3 trailer | none
  guard (tag = footer ∧ offset.toNat + size.toNat = data.length)
  let some ([magic,flag],_) := read 2 data | none
  guard (magic = signature ∧ flag = marker)
  let some (b :: v :: xs,[]) := read (size.toNat / 8) (data.drop offset.toNat) | none
  guard (b = block ∧ v = version)
  return xs

theorem read_alone (xs : List Word) : read xs.length (emit xs) = some (xs,[]) := by
  simpa using read_emit xs []

theorem read_locator (offset size : Nat) :
    read 3 (locator offset size) =
      some ([footer,BitVec.ofNat 64 offset,BitVec.ofNat 64 size],[]) :=
  read_alone [footer,BitVec.ofNat 64 offset,BitVec.ofNat 64 size]

theorem read_header (im rest : Bytes) :
    read 2 (preview im ++ rest) = some ([signature,marker],im ++ rest) := by
  rw [preview,List.append_assoc]
  exact read_emit [signature,marker] _

theorem read_payload (xs : List Word) :
    read ((payload xs).length / 8) (payload xs) = some (block :: version :: xs,[]) := by
  unfold payload
  rw [emit_size,Nat.mul_div_cancel _ (by decide : 0 < 8),read_alone]

theorem recover_assemble (crc : Bytes → Word) (im : Bytes) (xs : List Word)
    (ho : (preview im).length < 2^64) (hs : (payload xs).length < 2^64) :
    recover crc (assemble crc im xs) = some xs := by
  have digest (s : Bytes) : splitEnd (s ++ emit [crc s]) 8 = (s,emit [crc s]) :=
    splitEnd_append _ _ _ (by rw [emit_size]; rfl)
  have trailer (s : Bytes) (a b : Nat) :
      splitEnd (s ++ locator a b) 24 = (s,locator a b) :=
    splitEnd_append _ _ _ (by rw [locator,emit_size]; rfl)
  unfold recover assemble
  simp only [digest,trailer,read_locator,BitVec.toNat_ofNat,Nat.mod_eq_of_lt ho,
    Nat.mod_eq_of_lt hs,List.length_append,List.drop_left,read_header,read_payload]
  simp
  rfl

/-- A mismatched stored digest forces rejection, even if the preview alone
would load successfully. No mathematical claim about CRC collisions. -/
theorem digest_rejected (crc : Bytes → Word) (signed : Bytes) (d : Word) (h : d ≠ crc signed) :
    recover crc (signed ++ emit [d]) = none := by
  have different : emit [d] ≠ emit [crc signed] := by
    intro equal
    have same := congrArg (read 1) equal
    have a : read 1 (emit [d]) = some ([d],[]) := read_alone [d]
    have b : read 1 (emit [crc signed]) = some ([crc signed],[]) := read_alone [crc signed]
    rw [a,b] at same
    exact h (by simpa using same)
  rw [recover,splitEnd_append _ _ _ (by rw [emit_size]; rfl)]
  simp only [different,guard,ite_false]
  rfl

variable {w i : Nat}

/-- The on-disk layout step is parameterized by the interpretation of
metadata, block words, offsets and span pairs. The representation hypothesis
relates that interpretation to the codec's physical dictionary and aliases.
No equality of decoded samples, table contents or count planes is assumed. -/
theorem file_to_pixels (crc : Bytes → Word) (im : Bytes) (xs : List Word)
    (ho : (preview im).length < 2^64) (hs : (payload xs).length < 2^64)
    (interpret : List Word → Intern (Sample w)) (source : List (Sample w))
    (strategy : Strategy (Sample w)) (layout : interpret xs = intern strategy source)
    (r : Renderer w i) (cfg : Settings i) (codec : Codec w) (upload : Upload)
    (storage : Storage w i) (width : Counter i) :
    ((recover crc (assemble crc im xs)).map fun words =>
      render r cfg source.length (readOrbit codec .packed id (interpret words))
        (readOrbit codec upload r.sample (interpret words)) storage) =
      some (raw r cfg source) := by
  rw [recover_assemble crc im xs ho hs,Option.map_some]
  rw [layout]
  exact congrArg some (rendered_words_exact r cfg codec upload strategy storage source width)

/-- Sequential expansion followed by an independently chosen predictor or
by an RC compressor receives the same ordered input as the raw reference.
The RC conclusion is equality to RC applied to the source, not to raw pixels. -/
theorem recovered_input {α : Type} (consume : List (Sample w) → α) (codec : Codec w)
    (strategy : Strategy (Sample w)) (source : List (Sample w)) :
    consume (List.ofFn fun j : Fin source.length =>
      (readOrbit codec .packed id (intern strategy source) j.val).getD default) =
      consume source := by
  simp only [readOrbit_exact,List.map_id,List.getElem?_eq_getElem (Fin.isLt _),
    Option.getD_some,List.ofFn_getElem]

end FractalSharkProofs.ReferenceOrbit.Lossless.Interchange
