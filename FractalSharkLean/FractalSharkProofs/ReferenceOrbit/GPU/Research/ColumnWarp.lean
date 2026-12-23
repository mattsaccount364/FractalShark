module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnScan

/-! Warp reductions used by DirectConvolution.cuh. Only lane zero consumes
the column and the three width extrema. All 32 lanes participate.
The model assumes synchronized shuffle semantics and the exact positive
per-lane product sums established at the arithmetic interface. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnWarp

def sources : ℕ → ℕ → List ℕ
  | 0, i => [i]
  | k+1, i => sources k i ++ sources k (i ^^^ (2^k))

def reduce {α : Type} (op : α → α → α) (x : ℕ → α) : ℕ → ℕ → α
  | 0, i => x i
  | k+1, i => op (reduce op x k i) (reduce op x k (i ^^^ (2^k)))

theorem order : sources 5 0 = List.range 32 := by decide +kernel

theorem fold {α : Type} (op : α → α → α)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c)) (x : ℕ → α)
    (seed : α) (k i : ℕ) :
    op seed (reduce op x k i) = ((sources k i).map x).foldl op seed := by
  induction k generalizing i seed with
  | zero => simp [reduce, sources]
  | succ k ih =>
    rw [reduce, sources, List.map_append, List.foldl_append, ← assoc, ih, ih]

/-- Applies to exact addition, min and max with the actual identity
used by each caller. Padded lanes supply that identity. -/
theorem lane_zero {α : Type} (op : α → α → α)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c)) (x : ℕ → α)
    (seed : α) (identity : ∀ a, op seed a = a) :
    reduce op x 5 0 = ((List.range 32).map x).foldl op seed := by
  have h := fold op assoc x seed 5 0
  rwa [order, identity] at h

/-- The hardware path reduces four 16-bit fields independently and
adds their high halves to the next sums. The leading field is signed
only after the reduction. Recombination has no coefficient loss. -/
theorem limbs (a b c d e : ℕ) :
    let u := b+a/65536
    let v := c+u/65536
    let w := d+v/65536
    let h := e+w/65536
    (a%65536 + 65536*(u%65536)) +
      4294967296*((v%65536 + 65536*(w%65536)) + 4294967296*h) =
      a + 65536*(b + 65536*(c + 65536*(d + 65536*e))) := by
  omega

/-- Every field sum is bounded by 32 maximal half-words. At most
4104 unsigned products of two 32-bit digits enter a stream before
doubling and attaching signs. The 32-bit reductions cannot wrap. -/
theorem fits (a b c d e : ℕ) (ha : a ≤ 32*65535) (hb : b ≤ 32*65535)
    (hc : c ≤ 32*65535) (hd : d ≤ 32*65535) (he : e ≤ 4104) :
    let u := b+a/65536
    let v := c+u/65536
    let w := d+v/65536
    let h := e+w/65536
    a < 2^21 ∧ u < 2^21 ∧ v < 2^21 ∧ w < 2^21 ∧ h < 2^31 := by
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnWarp
