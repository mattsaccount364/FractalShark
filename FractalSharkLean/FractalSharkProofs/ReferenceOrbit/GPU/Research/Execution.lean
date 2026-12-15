module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Schedule
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Carry
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-! Exact CUDA fast paths. Memory ordering statements model successful
device-scope publication and the cooperative barrier as explicit premises. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Execution
open FusedCarry ParallelCarry Carry Spectral
open Montgomery (prime radix)

/-- The packed mask tests the high nibble in each active stream. A predecessor
can consume a constant aggregate before its owner's own input is available. -/
theorem publish (earlier part : Transfer) (valid : part.valid)
    (mask : part.code < 16) (x : ℤ) :
    (earlier.compose part).apply x = part.apply x := by
  rw [Transfer.compose_apply]
  cases part <;> simp only [Transfer.code, Transfer.valid, Transfer.apply] at * <;> omega

theorem packed_publish (older block : Fin 4 → Transfer) (active : Fin 4 → Prop)
    (code : ∀ i, active i → (block i).valid ∧ (block i).code < 16)
    (x : Fin 4 → ℤ) :
    ∀ i, active i → ((older i).compose (block i)).apply (x i) = (block i).apply (x i) :=
  fun i hi => publish _ _ (code i hi).1 (code i hi).2 _

/-- Word load with the implicit leading word for a pure negative power of
the radix. Outside the stored length the complemented suffix reads zero. -/
def negative (xs : List ℤ) (i : ℕ) : ℤ :=
  if i < low xs then 0
  else if i = low xs then
    if i = xs.length then 1 else base - word xs i
  else if i < xs.length then base - 1 - word xs i else 0

theorem invert_word (xs : List ℤ) (i : ℕ) :
    word (invert xs) i = if i < xs.length then base - 1 - word xs i else 0 := by
  by_cases h : i < xs.length
  · simp [word, invert, h]
  · simp [word, invert, h]

theorem load (xs : List ℤ) (i : ℕ) : negative xs i = word (magnitude xs) i := by
  induction xs generalizing i with
  | nil => cases i <;> simp [negative, low, magnitude, word]
  | cons a xs ih =>
    by_cases ha : a = 0
    · subst a
      cases i with
      | zero => simp [negative, low, magnitude, word]
      | succ i => simpa [negative, low, magnitude, word] using ih i
    · cases i with
      | zero => simp [negative, low, magnitude, word, ha]
      | succ i => simpa [negative, low, magnitude, word, ha] using (invert_word xs i).symm

/-- The two adjacent words of a signed bit window. Floor division gives
the same origin for left and right shifts. The separate aligned case
avoids shifting a machine word by 32. -/
def funnel (read : ℕ → ℤ) (start : ℤ) : ℤ :=
  let i := start / 32
  let r := (start % 32).toNat
  let get := fun k : ℤ => if k < 0 then 0 else read k.toNat
  if r = 0 then get i else (get i / 2^r + get (i+1) * 2^(32-r)) % base

theorem normalized (xs : List ℤ) (fit : ∀ d ∈ xs, 0 ≤ d ∧ d < base)
    (shift : ℤ) (out : ℕ) :
    max (low xs + 1) (high (base - 1) xs) = high 0 (magnitude xs) ∧
    funnel (negative xs) (32*out + shift) =
      funnel (word (magnitude xs)) (32*out + shift) :=
  ⟨(fused_high xs fit).symm, by rw [funext (load xs)]⟩

theorem window_origin (i : ℕ) (s : ℤ) :
    (32*(i : ℤ)+s)/32 = i + s/32 ∧ (32*(i : ℤ)+s)%32 = s%32 := by omega

/-- The next plan uses exactly the two words the ordinary normalization
would publish. This also covers a zero high word and discarded low words. -/
theorem preview {α : Type} (build : ℤ → ℤ → α) (xs : List ℤ) (s : ℤ) (top : ℕ) :
    build (funnel (negative xs) (32*top+s)) (funnel (negative xs) (32*(top-1:ℕ)+s)) =
    build (funnel (word (magnitude xs)) (32*top+s))
      (funnel (word (magnitude xs)) (32*(top-1:ℕ)+s)) := by rw [funext (load xs)]

/-- Each generation consumes a published plan. After carry the other slot
is prepared, followed by a single publication collective. Times are
logical phases, not clock cycles. -/
def planEpoch (k : ℕ) : Epoch :=
  ⟨5*k,5*k,5*k+1,5*k+5,5*(k+2),by omega,by omega,by omega,by omega⟩

theorem schedule (k : ℕ) (grid : Grid) (x y : Fin grid.blocks) :
    collectives grid x [1,5*k] = collectives grid y [1,5*k] ∧
    k%2 ≠ (k+1)%2 ∧ (k+2)%2 = k%2 ∧
    (planEpoch k).lastRead < (planEpoch (k+2)).writeDone ∧
    matrixBarriers 2 = 5 + 3 := by
  exact ⟨uniform _ _ _ _, (ping_pong k).1, (ping_pong k).2, by simp [planEpoch]; omega, rfl⟩

/-- When the leader owns the top two stores there is no competing writer
in the parallel suffix. The caller uses this only for matrix steps. -/
theorem owners (n i : ℕ) (size : 2 ≤ n) (fit : i < n) :
    i < n-2 ↔ i ≠ n-1 ∧ i ≠ n-2 := by omega

/-- A partial chunk publishes its last result but never probes one step past
the cap. At a cooperative nonmatrix step the next probe stays at loop entry. -/
def probes (fused : ℕ → Bool) (n : ℕ) :=
  (List.range n).flatMap fun i =>
    (if i == 0 || !fused (i-1) then [i] else []) ++
    (if fused i && i+1 < n then [i+1] else [])

theorem probe_order (fused : ℕ → Bool) (n : ℕ) :
    probes fused n = List.range n := by
  induction n with
  | zero => simp [probes]
  | succ n ih =>
    cases n with
    | zero => simp [probes]
    | succ n =>
      unfold probes at *
      rw [List.range_succ, List.range_succ, List.flatMap_append, List.flatMap_append]
      rw [List.range_succ, List.flatMap_append] at ih
      have h : ∀ i ∈ List.range n, i+1 < n+1 ∧ i+1 < n+2 := by
        intro i hi; simp at hi; omega
      have e : ∀ k, n+1 ≤ k →
          (List.range n).flatMap (fun i =>
            (if i == 0 || !fused (i-1) then [i] else []) ++
            (if fused i && i+1 < k then [i+1] else [])) =
          (List.range n).flatMap (fun i =>
            (if i == 0 || !fused (i-1) then [i] else []) ++
            (if fused i then [i+1] else [])) := by
        intro k hk
        simp only [List.flatMap_def]
        congr 1
        apply List.map_congr_left
        intro i hi
        have lt : i+1 < k := by have := (h i hi).1; omega
        simp [lt]
      rw [e _ le_rfl] at ih
      rw [e _ (by omega)]
      cases hn : fused n <;> simp [hn] at ih ⊢ <;> rw [← List.append_assoc, ih] <;> simp

/-- Screen actual reconstructed norms, so errors in the endpoint addition
are already included. Both reductions are identities in the [1,2) bin.
The exponent gap is at least one and the sentinel is tested separately. -/
theorem screen (x d : ℝ) (a b : ℤ) (hx : 1 ≤ x) (hd : d < 2) (gap : b < a) :
    ¬ x * (2:ℝ)^a < d * (2:ℝ)^b := by
  have mono := zpow_le_zpow_right₀ (show (1:ℝ) ≤ 2 by norm_num)
    (show b+1 ≤ a by omega)
  rw [zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), zpow_one] at mono
  have pos : 0 < (2:ℝ)^b := by positivity
  have pos' : 0 < (2:ℝ)^a := by positivity
  exact not_lt.mpr (le_trans (mul_le_mul_of_nonneg_right hd.le pos.le)
    (by rw [mul_comm 2]; exact mono.trans (le_mul_of_one_le_left pos'.le hx)))

/-- The Goldilocks map j*x is a split into 16, 32 and 16 bits.
2^64 = 2^32 - 1 and 2^96 = -1 modulo the prime. -/
theorem shift48 (lo mid hi : K) :
    2^48 * (lo + 2^16*mid + 2^48*hi) =
      2^48*lo + 2^32*mid - (mid+hi) := by
  have h : (2:K)^64 = 2^32 - 1 := by apply ZMod.val_injective; decide +kernel
  have h' := Products.imaginary_unit
  linear_combination mid*h + hi*h'

theorem half (x : ℕ) (hx : x < prime) :
    let y := x/2 + (x%2)*((prime+1)/2)
    y < prime ∧ (2*y)%prime = x := by
  dsimp
  unfold prime at *
  by_cases h : x%2 = 0 <;> omega

/-- Include the inverse Montgomery radix in all four products. Halving
applies to z² only. The derivative already includes its factor of two. -/
theorem center (x y u v : K) :
    let j : K := 2^48
    let a := x+j*y
    let b := x-j*y
    let p := Spectral.center a a
    let q := Spectral.center b b
    let c := Spectral.center a (u+j*v)
    let d := Spectral.center b (u-j*v)
    let r := (radix : K)⁻¹
    p+q = 2*((x^2-y^2)*r) ∧ -j*(p-q) = 2*(2*x*y*r) ∧
    c+d = 2*(x*u-y*v)*r ∧ -j*(c-d) = 2*(x*v+y*u)*r := by
  dsimp only [Spectral.center]
  simp only [montgomery]
  generalize hj : (2:K)^48 = j
  have h : j^2 = -1 := hj ▸ Products.imaginary_unit
  generalize (radix:K)⁻¹ = r
  refine ⟨?_,?_,?_,?_⟩
  · linear_combination 2*y^2*r*h
  · linear_combination -4*x*y*r*h
  · linear_combination 2*y*v*r*h
  · linear_combination -2*(x*v+y*u)*r*h

/-- Time the last arrival at each phase. No conversion of PC samples
to time is assumed. Latency is in the same units as arrival times. -/
theorem phase_cost (xs : List Phase) (latency : ℕ)
    (common : ∀ p ∈ xs, p.latency = latency) :
    (xs.map Phase.elapsed).sum = (xs.map Phase.last).sum + xs.length*latency := by
  induction xs with
  | nil => simp
  | cons p ps ih =>
    have hp := common p (by simp)
    have ht := ih (fun q hq => common q (List.mem_cons_of_mem p hq))
    simp only [List.map_cons,List.sum_cons,List.length_cons,ht,Nat.succ_mul]
    unfold Phase.elapsed
    omega

/-- For uninterrupted runs of 2D matrix steps each chunk needs an entry
probe. Singletons, tails and restarts therefore pay the fill cost again.
All arithmetic, lookback and register-pressure effects belong to last
arrival times. Dispatch and readback are charged as separate overhead. -/
theorem pipeline_budget (old fast : List Phase) (n chunks latency overhead : ℕ)
    (a : old.length = 8*n) (b : fast.length = 5*n+chunks)
    (lo : ∀ p ∈ old, p.latency = latency) (lf : ∀ p ∈ fast, p.latency = latency) :
    (fast.map Phase.elapsed).sum + overhead < (old.map Phase.elapsed).sum ↔
      (fast.map Phase.last).sum + overhead + chunks*latency <
        (old.map Phase.last).sum + 3*n*latency := by
  rw [phase_cost old latency lo, phase_cost fast latency lf, a, b, Nat.add_mul]
  simp only [Nat.mul_assoc]
  omega

/-- Same-build SourceCounters and SpeedOfLight captures, RTX 5090,
65 x 256, View 5 prefix of 1000 steps at 10000 limbs. The tuned launch
selects B20, retile, pipeline and lookback. Rounded kernel time is in ns.
Only aggregate counters enter this observation, with no source attribution. -/
structure Observation where
  ns : ℕ
  samples : ℕ
  barrier : ℕ

def control : Observation := ⟨91592000,2457068,630142⟩
def combinedPath : Observation := ⟨71507520,1830917,643831⟩

theorem observations :
    100*combinedPath.ns ≤ 80*control.ns ∧
    control.barrier < combinedPath.barrier ∧
    control.barrier * combinedPath.samples < combinedPath.barrier * control.samples ∧
    combinedPath.samples - combinedPath.barrier < control.samples - control.barrier := by
  decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Execution
