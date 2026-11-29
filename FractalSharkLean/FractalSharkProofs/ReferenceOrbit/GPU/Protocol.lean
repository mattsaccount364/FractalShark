module

public import Mathlib.Data.Nat.ModEq

/-! Arithmetic and ordering obligations at the persistent loop and carry
look-back boundaries. Events model the source-level phase order. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.GPU.Protocol

def ceilDiv (n d : ℕ) : ℕ := (n + d - 1) / d

def parts (limbs block : ℕ) : ℕ := ceilDiv limbs block

def batches (limbs block : ℕ) : ℕ :=
  if block / 32 = 1 then 1 else ceilDiv (parts limbs block) (block / 32 * 32)

def token (part batch batchCount : ℕ) : ℕ := part * batchCount + batch
def packedStatus (tag status : ℕ) : ℕ := tag * 4 + status

def tokensFit (limbs block : ℕ) : Prop :=
  parts limbs block * batches limbs block ≤ 2 ^ 30

theorem token_fits {limbs block part batch : ℕ} (h : tokensFit limbs block)
    (hp : part < parts limbs block) (hb : batch < batches limbs block) :
    token part batch (batches limbs block) < 2 ^ 30 := by
  have h₁ := Nat.mul_le_mul_right (batches limbs block) (Nat.succ_le_of_lt hp)
  rw [Nat.succ_mul] at h₁
  unfold tokensFit at h
  unfold token
  omega

theorem packed_fits {tag status : ℕ} (htag : tag < 2 ^ 30) (hstatus : status < 4) :
    packedStatus tag status < 2 ^ 32 := by
  unfold packedStatus
  omega

theorem packed_status_decodes (tag status : ℕ) (hstatus : status < 4) :
    packedStatus tag status / 4 = tag ∧ packedStatus tag status % 4 = status := by
  unfold packedStatus
  omega

theorem token_injective {i j a b count : ℕ} (ha : a < count) (hb : b < count)
    (h : token i a count = token j b count) : i = j ∧ a = b := by
  have hp : 0 < count := by omega
  unfold token at h
  have hm := congrArg (· % count) h
  have hd := congrArg (· / count) h
  rw [Nat.mul_comm i count, Nat.mul_comm j count] at hm hd
  rw [Nat.mul_add_mod_self_left, Nat.mul_add_mod_self_left,
    Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at hm
  rw [Nat.add_comm, Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt ha, Nat.zero_add,
    Nat.add_comm (count * j) b, Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt hb, Nat.zero_add] at hd
  exact ⟨hd, hm⟩

/-- Within a prepared sweep, observing the expected packed status
identifies the partition, batch and state of that publication. -/
theorem same_publication {i j a b count old new : ℕ} (ha : a < count) (hb : b < count)
    (hold : old < 4) (hnew : new < 4)
    (h : packedStatus (token i a count) old = packedStatus (token j b count) new) :
    i = j ∧ a = b ∧ old = new := by
  have hleft := packed_status_decodes (token i a count) old hold
  have hright := packed_status_decodes (token j b count) new hnew
  rw [h, hright.1, hright.2] at hleft
  obtain ⟨hp, hb'⟩ := token_injective ha hb hleft.1.symm
  exact ⟨hp, hb', hleft.2.symm⟩

/-- The theoretical limb capacity admits a 64-thread launch whose last
partition's initial token overflows the 30-bit field. -/
theorem max_capacity_token_witness :
    ¬ tokensFit (2 ^ 24 + 4) 64 ∧
      2 ^ 30 ≤ token (parts (2 ^ 24 + 4) 64 - 1) 0 (batches (2 ^ 24 + 4) 64) := by
  unfold tokensFit
  decide +kernel

inductive Event where
  | statusRead
  | stepArrival
  | leaderEntersNext
  | nextStatusWrite
  | postStepRead
  | payloadWrite
  | payloadArrival
  | peerLeavesPayloadBarrier
  | peerPayloadRead
  deriving DecidableEq

/-- Only a collective's arrival-to-departure edge is relevant here. A
register shuffle does not create a shared-memory publication edge. -/
inductive Before : Event → Event → Prop where
  | readToArrival : Before .statusRead .stepArrival
  | gridBarrier : Before .stepArrival .leaderEntersNext
  | nextWrite : Before .leaderEntersNext .nextStatusWrite
  | oldRead : Before .leaderEntersNext .postStepRead
  | payloadToArrival : Before .payloadWrite .payloadArrival
  | blockBarrier : Before .payloadArrival .peerLeavesPayloadBarrier
  | payloadRead : Before .peerLeavesPayloadBarrier .peerPayloadRead
  | trans {a b c : Event} : Before a b → Before b c → Before a c

theorem status_ordered : Before .statusRead .nextStatusWrite :=
  .trans .readToArrival (.trans .gridBarrier .nextWrite)

theorem payload_ordered : Before .payloadWrite .peerPayloadRead :=
  .trans .payloadToArrival (.trans .blockBarrier .payloadRead)

private theorem no_after_old_read {a b : Event} (h : Before a b) :
    a ≠ .postStepRead := by
  induction h <;> simp_all

theorem post_step_read_unordered : ¬ Before .postStepRead .nextStatusWrite := by
  intro h
  exact no_after_old_read h rfl

inductive Scope where
  | block
  | device
  deriving DecidableEq

structure Participant where
  device : ℕ
  domain : ℕ
  block : ℕ
  lane : ℕ

def Scope.includes (scope : Scope) (owner peer : Participant) : Prop :=
  owner.device = peer.device ∧ owner.domain = peer.domain ∧
    (scope = .block → owner.block = peer.block)

structure AtomicAccess where
  actor : Participant
  address : ℕ
  scope : Scope

/-- Scoped atomics establish the ordering edge only for a read of that
publication at the same location and with mutually inclusive scopes. -/
def Synchronizes (store load : AtomicAccess) (readsFrom : Prop) : Prop :=
  readsFrom ∧ store.address = load.address ∧
    store.scope.includes store.actor load.actor ∧ load.scope.includes load.actor store.actor

theorem device_synchronizes (store load : AtomicAccess) (readsFrom : Prop)
    (hread : readsFrom) (haddr : store.address = load.address)
    (hs : store.scope = .device) (hl : load.scope = .device)
    (hdev : store.actor.device = load.actor.device) (hdom : store.actor.domain = load.actor.domain) :
    Synchronizes store load readsFrom := by
  simp [Synchronizes, Scope.includes, hread, haddr, hs, hl, hdev, hdom]

theorem block_scope_requires_same_block {store load : AtomicAccess} {readsFrom : Prop}
    (h : Synchronizes store load readsFrom) (hs : store.scope = .block) :
    store.actor.block = load.actor.block := h.2.2.1.2.2 hs

inductive HappensBefore {E : Type} (inThread synchronizes : E → E → Prop) : E → E → Prop where
  | sequence {a b : E} : inThread a b → HappensBefore inThread synchronizes a b
  | scoped {a b : E} : synchronizes a b → HappensBefore inThread synchronizes a b
  | trans {a b c : E} :
    HappensBefore inThread synchronizes a b → HappensBefore inThread synchronizes b c →
      HappensBefore inThread synchronizes a c

theorem scoped_payload_visible {E : Type} {inThread : E → E → Prop}
    (access : E → AtomicAccess) (readsFrom : E → E → Prop)
    {write flagStore flagLoad read : E}
    (hw : inThread write flagStore)
    (hs : Synchronizes (access flagStore) (access flagLoad) (readsFrom flagStore flagLoad))
    (hr : inThread flagLoad read) :
    HappensBefore inThread (fun a b => Synchronizes (access a) (access b) (readsFrom a b))
      write read :=
  .trans (.sequence hw) (.trans (.scoped hs) (.sequence hr))

/-- A helper warp publishes its window before the coordinator reads
the slot, then waits for the next-batch command before reusing it. -/
theorem shared_slot_ordered {E : Type} {inThread : E → E → Prop}
    (access : E → AtomicAccess) (readsFrom : E → E → Prop)
    {write ready observe read command follow overwrite : E}
    (hw : inThread write ready)
    (hready : Synchronizes (access ready) (access observe) (readsFrom ready observe))
    (hr : inThread observe read) (hc : inThread read command)
    (hcommand : Synchronizes (access command) (access follow) (readsFrom command follow))
    (ho : inThread follow overwrite) :
    let hb := HappensBefore inThread
      (fun a b => Synchronizes (access a) (access b) (readsFrom a b))
    hb write read ∧ hb read overwrite :=
  ⟨scoped_payload_visible access readsFrom hw hready hr,
    scoped_payload_visible access readsFrom hc hcommand ho⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Protocol
