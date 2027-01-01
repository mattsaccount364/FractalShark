module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapGeometry
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! # Geometry and conditioning of sparse return pairs

A small target-to-node distance helps the polynomial remainder. A small
node-to-node separation can amplify observation error. Separate those
effects from the cost of arithmetic and the endpoint's inherited error. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapNodes
noncomputable section

open InterpolatedReturnMap
open scoped Classical

variable {R M H δ ε : ℝ} {f y : ℂ → ℂ} {t a : ℂ} {s : Finset ℂ}

/-- Stronger analytic estimate using the slack of each individual node.
The implemented half-radius test specializes every denominator to R/2. -/
theorem radial_remainder (target : ‖t‖ ≤ R)
    (nodes : ∀ i ∈ s, ‖i‖ < R) (h : Weighted R f M) :
    ‖f t - interpolate s f t‖ ≤ M * ∏ i ∈ s, (‖t-i‖/(R-‖i‖)) := by
  induction s using Finset.induction_on generalizing f M with
  | empty => simpa [interpolate] using h.at_point target
  | @insert a s fresh ih =>
    have inside := nodes a (Finset.mem_insert_self _ _)
    obtain ⟨q,Q,hq,eq,bq⟩ := h.divide inside.le
    have div : Q ≤ M / (R-‖a‖) := by
      rw [le_div_iff₀ (sub_pos.mpr inside)]
      linarith only [bq,norm_nonneg (f a)]
    have all : ∀ i ∈ s, ‖i‖ < R := fun i hi => nodes i (Finset.mem_insert_of_mem hi)
    have tail := ih all hq
    rw [peel fresh q eq, eq t, add_sub_add_left_eq_sub, ← mul_sub, norm_mul,
      Finset.prod_insert fresh]
    refine (mul_le_mul_of_nonneg_left tail (norm_nonneg _)).trans ?_
    rw [← mul_assoc, ← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_
      (Finset.prod_nonneg fun i hi => div_nonneg (norm_nonneg _) (sub_nonneg.mpr (all i hi).le))
    exact (mul_le_mul_of_nonneg_left div (norm_nonneg _)).trans_eq (by ring)

/-- An exact node hit kills the analytic error, without any inference
that the recorded ordinate or an implemented division is exact. -/
theorem at_node (target : t ∈ s) (nodes : ∀ i ∈ s, ‖i‖ < R)
    (h : Weighted R f M) : f t = interpolate s f t := by
  have e := radial_remainder (nodes t target).le nodes h
  rw [Finset.prod_eq_zero target (by simp),mul_zero] at e
  exact sub_eq_zero.mp (norm_le_zero_iff.mp e)

/-- Closeness in the squared input follows from closeness to either sign
of a previous return. It can also follow simply from two tiny magnitudes. -/
theorem square_gap (x y : ℂ) : ‖x*x-y*y‖ = ‖x-y‖ * ‖x+y‖ := by
  rw [← norm_mul]
  congr 1
  ring

theorem squared_cluster {x y : ℂ} {r : ℝ} (a : ‖x‖ ≤ r) (b : ‖y‖ ≤ r) :
    ‖x*x-y*y‖ ≤ 2*r^2 := by
  refine (norm_sub_le _ _).trans ?_
  rw [norm_mul,norm_mul,← pow_two,← pow_two]
  linarith only [pow_le_pow_left₀ (norm_nonneg _) a 2,pow_le_pow_left₀ (norm_nonneg _) b 2]

/-- The retained history minimizes an upper bound before the target is
known. Replacing one radius by a smaller one improves the triangle
envelope for every target, irrespective of the entrance's direction.
It need not improve the actual distance or the data conditioning. -/
theorem deep_exchange {ra rb : ℝ} (small : ‖a‖ ≤ ra) (better : ra ≤ rb)
    (fresh : a ∉ s) (t : ℂ) :
    (∏ i ∈ insert a s, ‖t-i‖) ≤ (‖t‖+ra) * (∏ i ∈ s, ‖t-i‖) ∧
    (‖t‖+ra) * (∏ i ∈ s, ‖t-i‖) ≤ (‖t‖+rb) * (∏ i ∈ s, ‖t-i‖) := by
  rw [Finset.prod_insert fresh]
  have nn := Finset.prod_nonneg (s := s) (f := fun i => ‖t-i‖) (fun _ _ => norm_nonneg _)
  exact ⟨mul_le_mul_of_nonneg_right ((norm_sub_le t a).trans (add_le_add le_rfl small)) nn,
    mul_le_mul_of_nonneg_right (add_le_add le_rfl better) nn⟩

/-- Every bᵢ bits of normalized closeness to node i contribute bᵢ
bits to the bound. The distances here are between *fixed dyadic*
abscissas. The uncertainty of those abscissas is paid separately. -/
theorem gained_bits (bits : ℂ → ℕ) (pos : 0 < R) (distance :
    ∀ i ∈ s, 2*‖t-i‖ * 2^(bits i) ≤ R) :
    (∏ i ∈ s, (2*‖t-i‖/R)) ≤ 1 / (2:ℝ)^(∑ i ∈ s, bits i) := by
  calc
    _ ≤ ∏ i ∈ s, (1 / (2:ℝ)^(bits i)) := by
      apply Finset.prod_le_prod₀ (fun _ _ => by positivity)
      intro i hi
      rw [div_le_div_iff₀ pos (by positivity), one_mul]
      exact distance i hi
    _ = _ := by rw [Finset.prod_div_distrib, Finset.prod_const_one, Finset.prod_pow_eq_pow_sum]

/-- A complementary necessary condition on the *certificate*. If each
normalized distance is bounded below by 2^(-bits i), even perfect
ordinate values cannot make the product charge strictly smaller than
M / 2^q unless the available gains sum to more than q. This gives no
lower bound on the true interpolation error. -/
theorem required_gain {q : ℕ} (bits : ℂ → ℕ) (pos : 0 < R) (nn : 0 ≤ M)
    (distance : ∀ i ∈ s, R ≤ 2*‖t-i‖ * 2^(bits i))
    (fits : M * (∏ i ∈ s, (2*‖t-i‖/R)) < M / (2:ℝ)^q) :
    q < ∑ i ∈ s, bits i := by
  have floor : 1 / (2:ℝ)^(∑ i ∈ s, bits i) ≤ ∏ i ∈ s, (2*‖t-i‖/R) := by
    calc
      _ = ∏ i ∈ s, (1 / (2:ℝ)^(bits i)) := by
        rw [Finset.prod_div_distrib, Finset.prod_const_one, Finset.prod_pow_eq_pow_sum]
      _ ≤ _ := by
        apply Finset.prod_le_prod₀ (fun _ _ => by positivity)
        intro i hi
        rw [div_le_div_iff₀ (by positivity) pos, one_mul]
        exact distance i hi
  by_contra! h
  have bound := mul_le_mul_of_nonneg_left
    ((one_div_le_one_div_of_le (by positivity) (pow_le_pow_right₀ (by norm_num) h)).trans floor) nn
  rw [← mul_div_assoc, mul_one] at bound
  exact (not_lt.mpr bound) fits

/-- The zero node supplies one factor in addition to at most k nonzero
observations. A larger arithmetic precision alone cannot improve this
ceiling while the normalized geometry stays fixed. -/
theorem order_ceiling {q b k : ℕ} (pos : 0 < R) (nn : 0 ≤ M)
    (cap : s.card ≤ k + 1) (distance : ∀ i ∈ s, R ≤ 2*‖t-i‖ * 2^b)
    (fits : M * (∏ i ∈ s, (2*‖t-i‖/R)) < M / (2:ℝ)^q) :
    q < (k + 1) * b := by
  have gained := required_gain (fun _ => b) pos nn distance fits
  rw [show (∑ _i ∈ s, b) = s.card * b by simp] at gained
  exact gained.trans_le (Nat.mul_le_mul_right b cap)

/-- Count the factor multiplications for k nonzero nodes. Multiplying
the shared target product costs k multiplies after its initial factor.
Each term consumes the one shared numerator and k+1 denominator factors.
The saving excludes residuals, divisions and summation. -/
theorem shared_products {k : ℕ} (large : 3 ≤ k) :
    k + k * (k+2) + k*(k-3) = 2*k*k := by
  calc
    _ = k * ((k-3) + 3) + k * k := by ring
    _ = _ := by rw [Nat.sub_add_cancel large]; ring

/-- A necessary span for a shared-product trial which meets both the
work limit and the analytic remainder budget. Each normalized distance
can supply at most b bits. The work allowance c is a policy input, not
an assertion about the time taken by a CPU or a particular GPU. -/
theorem span_necessary {q b k c p : ℕ} (pos : 0 < R) (nn : 0 ≤ M)
    (cap : s.card ≤ k + 1) (distance : ∀ i ∈ s, R ≤ 2*‖t-i‖ * 2^b)
    (fits : M * (∏ i ∈ s, (2*‖t-i‖/R)) < M / (2:ℝ)^q)
    (bp : 0 < b) (work : c * (k + k * (k+2)) ≤ p) :
    c * ((q/b) * (q/b+3)) ≤ p := by
  have need : q/b ≤ k :=
    Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul bp).mpr (order_ceiling pos nn cap distance fits))
  rw [show k + k * (k+2) = k * (k+3) by ring] at work
  exact (Nat.mul_le_mul_left c (Nat.mul_le_mul need (Nat.add_le_add_right need 3))).trans work

/-- When can the selector even consider a shared-product fit above
order k? Both the supply of distinct usable pairs and the normalized
product allowance must reach k+1, as must the implementation ceiling.
This equivalence is about eligibility only. It does not assert that
the data support any particular accuracy. -/
theorem larger_order_iff {k visits cap c p : ℕ} :
    (∃ n : ℕ, k < n ∧ n ≤ visits ∧ n ≤ cap ∧ c * (n + n * (n+2)) ≤ p) ↔
      k < visits ∧ k < cap ∧ c * ((k+1) * (k+4)) ≤ p := by
  constructor
  · rintro ⟨n, larger, count, limit, work⟩
    have steps : k+4 ≤ n+3 := Nat.add_le_add_right larger 3
    rw [show n + n * (n+2) = n * (n+3) by ring] at work
    exact ⟨larger.trans_le count, larger.trans_le limit,
      (Nat.mul_le_mul_left c (Nat.mul_le_mul larger steps)).trans work⟩
  · rintro ⟨count, limit, room⟩
    refine ⟨k+1, Nat.lt_succ_self _, count, limit, ?_⟩
    rw [show k+1 + (k+1) * (k+1+2) = (k+1) * (k+4) by ring]
    exact room

/-- Uniform sufficient bound where all m nodes have a b-bit advantage.
No bound on the period or degree of the full polynomial is needed. -/
theorem uniform_bits (b : ℕ) (pos : 0 < R) (inside : ‖t‖ ≤ R)
    (nodes : ∀ i ∈ s, ‖i‖ ≤ R/2) (distance : ∀ i ∈ s, 2*‖t-i‖ * 2^b ≤ R)
    (analytic : Weighted R f M) :
    ‖f t-interpolate s f t‖ ≤ M / (2:ℝ)^(s.card * b) := by
  have price := gained_bits (fun _ => b) pos distance
  rw [show (∑ _i ∈ s, b) = s.card * b by simp] at price
  have nn := (norm_nonneg _).trans (analytic.at_point inside)
  exact (remainder pos inside nodes analytic).trans
    ((mul_le_mul_of_nonneg_left price nn).trans_eq (by ring))

/-- Exact condition number contribution of one ordinate, exposing the
penalty for closely spaced nodes even when analytic convergence is fast. -/
theorem weight_norm (s : Finset ℂ) (i t : ℂ) :
    ‖weight s i t‖ = ∏ j ∈ s.erase i, (‖t-j‖/‖i-j‖) := by
  simp only [weight, norm_prod, norm_div]

theorem condition_bound (distance : ∀ j ∈ s, ‖t-j‖ ≤ H)
    (gap : ∀ i ∈ s, ∀ j ∈ s, j ≠ i → δ ≤ ‖i-j‖) (sep : 0 < δ) (hi : a ∈ s) :
    ‖weight s a t‖ ≤ (H/δ)^(s.card-1) := by
  rw [weight_norm, ← Finset.card_erase_of_mem hi, ← Finset.prod_const]
  refine Finset.prod_le_prod₀ (fun _ _ => by positivity) ?_
  intro j hj
  obtain ⟨diff,mem⟩ := Finset.mem_erase.mp hj
  have lo := gap a hi j mem diff
  exact (div_le_div_of_nonneg_right (distance j mem) (norm_nonneg _)).trans
    (div_le_div_of_nonneg_left ((norm_nonneg _).trans (distance j mem)) sep lo)

/-- Perturb the ordinate of every node independently. Summing the
weighted errors exactly avoids paying a worst-case condition number
for good nodes when only one observation is inaccurate. -/
theorem data_bound {error : ℂ → ℝ} (observed : ∀ i ∈ s, ‖y i-f i‖ ≤ error i) :
    ‖interpolate s y t - interpolate s f t‖ ≤ ∑ i ∈ s, ‖weight s i t‖ * error i := by
  unfold interpolate
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  rw [← mul_sub,norm_mul]
  exact mul_le_mul_of_nonneg_left (observed i hi) (norm_nonneg _)

theorem uniform_data (distance : ∀ j ∈ s, ‖t-j‖ ≤ H)
    (gap : ∀ i ∈ s, ∀ j ∈ s, j ≠ i → δ ≤ ‖i-j‖) (sep : 0 < δ)
    (observed : ∀ i ∈ s, ‖y i-f i‖ ≤ ε) :
    ‖interpolate s y t - interpolate s f t‖ ≤ s.card * ((H/δ)^(s.card-1)*ε) := by
  refine (data_bound (error := fun _ => ε) observed).trans ?_
  rw [← nsmul_eq_mul, ← Finset.sum_const]
  exact Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_right
    (condition_bound distance gap sep hi) ((norm_nonneg _).trans (observed i hi))

/-- The trade-off for a hypothetical set of interpolation nodes. A small
diameter suppresses the polynomial remainder while a small gap amplifies
data error. The implementation uses actual arithmetic enclosures in
place of the uniform estimates here. -/
theorem conditioned_endpoint {v h q : ℂ} {round inherited : ℝ}
    (pos : 0 < R) (target : ‖t‖ ≤ R) (nonempty : s.Nonempty)
    (nodes : ∀ i ∈ s, ‖i‖ ≤ R/2) (analytic : Weighted R (fun u => f u-h) M)
    (distance : ∀ j ∈ s, ‖t-j‖ ≤ H)
    (gap : ∀ i ∈ s, ∀ j ∈ s, j ≠ i → δ ≤ ‖i-j‖) (sep : 0 < δ)
    (observed : ∀ i ∈ s, ‖y i-f i‖ ≤ ε)
    (arithmetic : ‖q-interpolate s y t‖ ≤ round) (transport : ‖f t-v‖ ≤ inherited) :
    ‖q-v‖ ≤ round + s.card * ((H/δ)^(s.card-1)*ε) + M*(2*H/R)^s.card + inherited := by
  have approx := remainder pos target nodes analytic
  have price : (∏ i ∈ s, (2*‖t-i‖/R)) ≤ (2*H/R)^s.card := by
    rw [← Finset.prod_const]
    apply Finset.prod_le_prod₀ (fun _ _ => by positivity)
    intro i hi
    exact div_le_div_of_nonneg_right (by linarith only [distance i hi]) pos.le
  have rem : ‖interpolate s f t-f t‖ ≤ M * (2*H/R)^s.card := by
    rw [norm_sub_rev, centered nonempty f t h, ← sub_sub]
    exact approx.trans (mul_le_mul_of_nonneg_left price ((norm_nonneg _).trans
      (analytic.at_point target)))
  have diff := uniform_data distance gap sep observed
  have h1 := (norm_add_le _ _).trans (add_le_add arithmetic diff)
  rw [sub_add_sub_cancel] at h1
  have h2 := (norm_add_le _ _).trans (add_le_add h1 rem)
  rw [sub_add_sub_cancel] at h2
  have h3 := (norm_add_le _ _).trans (add_le_add h2 transport)
  rwa [sub_add_sub_cancel] at h3

/-- Translate the bits on the map variation into a strict bound on
the *computed* additional charge including two independent outward
rounding residuals. bits i concerns normalized target distance. slack
is the number of bits needed for the analytic part. -/
theorem added_budget {D r u round goal : ℝ} {slack : ℕ} (bits : ℂ → ℕ)
    (pos : 0 < R) (dist : ∀ i ∈ s, 2*‖t-i‖ * 2^(bits i) ≤ R)
    (enough : slack ≤ ∑ i ∈ s, bits i) (nn : 0 ≤ D)
    (upper : u ≤ r + D * ∏ i ∈ s, (2*‖t-i‖/R) + round)
    (available : r + D / (2:ℝ)^slack + round < goal) : u < goal := by
  have price := (gained_bits bits pos dist).trans (one_div_le_one_div_of_le (by positivity)
    (pow_le_pow_right₀ (by norm_num) enough))
  have bill := mul_le_mul_of_nonneg_left price nn
  rw [← mul_div_assoc, mul_one] at bill
  linarith only [bill,upper,available]

/-- A fixed small set with a b-bit distance gain per node contributes
m*b bits. Period size does not enter this test directly. -/
theorem candidate_count {D r u round goal : ℝ} {b slack : ℕ}
    (pos : 0 < R) (dist : ∀ i ∈ s, 2*‖t-i‖ * 2^b ≤ R)
    (enough : slack ≤ s.card*b) (nn : 0 ≤ D)
    (upper : u ≤ r + D * ∏ i ∈ s, (2*‖t-i‖/R) + round)
    (available : r + D / (2:ℝ)^slack + round < goal) : u < goal :=
  added_budget (fun _ => b) pos dist (by simpa using enough)
    nn upper available

/-- A larger candidate window can justify a tighter *total* endpoint bound.
For a nested fit, charge the old analytic remainder A only once. If the
fresh nodes contribute g bits, the new data and computation errors may
grow by less than A - A/2^g before the improvement disappears. Both
nonanalytic bills must include their own conditioning and roundoff.
Search tiers need not be nested, so the caller must establish disjointness
for the actual sets being compared. -/
theorem extension_saving {extra : Finset ℂ} {oldCost newCost A : ℝ}
    (bits : ℂ → ℕ) (pos : 0 < R) (fresh : Disjoint s extra)
    (near : ∀ i ∈ extra, 2*‖t-i‖ * 2^(bits i) ≤ R)
    (previous : M * (∏ i ∈ s, (2*‖t-i‖/R)) = A) (nn : 0 ≤ A)
    (cost : newCost - oldCost < A - A / (2:ℝ)^(∑ i ∈ extra, bits i)) :
    newCost + M * (∏ i ∈ s ∪ extra, (2*‖t-i‖/R)) < oldCost + A := by
  rw [Finset.prod_union fresh, ← mul_assoc, previous]
  have charge := mul_le_mul_of_nonneg_left (gained_bits bits pos near) nn
  rw [← mul_div_assoc, mul_one] at charge
  linarith only [cost, charge]

/-- If a target is closer to a new node than half the scan radius,
adding that node reduces a positive analytic bound. It says nothing
about the numerical penalty of the new denominator. -/
theorem better_remainder {M : ℝ} (pos : 0 < R) (fresh : a ∉ s)
    (close : 2*‖t-a‖ < R) (old : 0 < M * ∏ i ∈ s, (2*‖t-i‖/R)) :
    M * ∏ i ∈ insert a s, (2*‖t-i‖/R) < M * ∏ i ∈ s, (2*‖t-i‖/R) := by
  rw [Finset.prod_insert fresh, mul_left_comm]
  exact mul_lt_of_lt_one_left old ((div_lt_one pos).mpr close)

/-- A nearby but poorly separated pair can make a coefficient arbitrarily
large. For two nodes this is an exact converse to the separation bound. -/
theorem crowded_pair {a b t : ℂ} {K : ℝ} (distinct : a ≠ b) :
    K < ‖weight {a,b} a t‖ ↔ K * ‖a-b‖ < ‖t-b‖ := by
  have pos := norm_pos_iff.mpr (sub_ne_zero.mpr distinct)
  rw [weight_norm, Finset.erase_insert (by simpa using distinct), Finset.prod_singleton,
    lt_div_iff₀ pos]

open ReturnMapGeometry

/-- The value at an earlier endpoint is a valid noisy observation of
the analytic return at the *stored* square. It may itself have been
interpolated. Only its inherited error bound matters. -/
theorem observation {P : Profile} {z : ℕ → ℂ} {c x v : ℂ} {r e ρ ν : ℝ}
    {n p start : ℕ} (scan : Scanned P z R ν p) (run : Trace c z ν n)
    (room : start+p ≤ n) (seed : ‖x-z start‖ ≤ e)
    (square : ‖t-x*x‖ ≤ ρ) (small : ‖t‖ + (ρ+(2*‖x‖+e)*e) < R/2)
    (measured : ‖v-z (start+p)‖ ≤ r) :
    ‖v-block c t p‖ ≤ r + (P.slope p * (ρ+(2*‖x‖+e)*e) + P.floor p) := by
  obtain ⟨inside,target,err⟩ := observed_square seed square small
  have d := scan.disks run room inside (target.trans (by linarith [norm_nonneg t]))
    err p scan.positive le_rfl
  exact d.ordinate measured

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapNodes

