/-
  STQ specification: STQ reference codec and
  reference implementation. The four 32-wide slices start with multiply,
  then accumulate three times. Full-row accumulation is a design alternative.
-/
import Std

namespace NaxInt32Bounds

def fits (s : Int) := -2147483648 ≤ s ∧ s ≤ 2147483647

def dot (x w : Nat → Int) : Nat → Int
  | 0 => 0
  | k+1 => dot x w k + x k * w k

def bounded (a : Int) (x : Nat → Int) := ∀ i, -a ≤ x i ∧ x i ≤ a

theorem product_bounds (x w a b : Int) (hx : -a ≤ x ∧ x ≤ a)
    (hw : -b ≤ w ∧ w ≤ b) : -(a*b) ≤ x*w ∧ x*w ≤ a*b := by
  have ha : 0 ≤ a := by omega
  have u := Int.mul_le_mul_of_nonneg_left hw.2 ha
  have l := Int.mul_le_mul_of_nonneg_left hw.1 ha
  by_cases h : 0 ≤ w
  · have h₁ := Int.mul_le_mul_of_nonneg_right hx.1 h
    have h₂ := Int.mul_le_mul_of_nonneg_right hx.2 h
    grind
  · have hn : 0 ≤ -w := by omega
    have h₁ := Int.mul_le_mul_of_nonneg_right hx.1 hn
    have h₂ := Int.mul_le_mul_of_nonneg_right hx.2 hn
    grind

theorem dot_bounds {x w : Nat → Int} {a b : Int} (hx : bounded a x)
    (hw : bounded b w) (k : Nat) :
    -(k * (a*b) : Int) ≤ dot x w k ∧ dot x w k ≤ (k : Int) * (a*b) := by
  induction k with
  | zero => simp [dot]
  | succ k ih =>
    have := product_bounds _ _ _ _ (hx k) (hw k)
    simp only [dot, Int.natCast_succ, Int.add_mul, Int.one_mul]
    omega

theorem constant_dot (u v : Int) (k : Nat) :
    dot (fun _ => u) (fun _ => v) k = (k : Int) * (u*v) := by
  induction k with
  | zero => simp [dot]
  | succ k ih => simp [dot, ih, Int.add_mul]

/-- Every prefix including the last MMA. Extremal witnesses use -a and ±127,
    so the upper endpoint of x need only be 127, even when a = 128. -/
def reliable (a : Int) (k : Nat) :=
  ∀ x w : Nat → Int, (∀ i, -a ≤ x i ∧ x i ≤ 127) → bounded 127 w →
    ∀ j ≤ k, fits (dot x w j)

theorem exact_limit (a : Int) (ha : 127 ≤ a) (k : Nat) :
    reliable a k ↔ (k : Int) * (a*127) ≤ 2147483647 := by
  constructor
  · intro h
    have h' := h (fun _ => -a) (fun _ => -127) (by intro; omega)
      (by intro; change (-127 : Int) ≤ -127 ∧ (-127 : Int) ≤ 127; decide) k (by omega)
    rw [constant_dot, Int.neg_mul_neg] at h'
    exact h'.2
  · intro hk x w hx hw j hj
    have hxa : bounded a x := fun i => ⟨(hx i).1, Int.le_trans (hx i).2 ha⟩
    have := dot_bounds hxa hw j
    have hm := Int.mul_le_mul_of_nonneg_right (show (j : Int) ≤ k by omega)
      (show 0 ≤ a*127 by omega)
    unfold fits
    omega

theorem symmetric_limit (k : Nat) : reliable 127 k ↔ k ≤ 133144 := by
  rw [exact_limit _ (by decide)]
  omega

theorem signed_limit (k : Nat) : reliable 128 k ↔ k ≤ 132104 := by
  rw [exact_limit _ (by decide)]
  omega

theorem aligned_limits (blocks : Nat) :
    (reliable 127 (128*blocks) ↔ blocks ≤ 1040) ∧
    (reliable 128 (128*blocks) ↔ blocks ≤ 1032) := by
  rw [symmetric_limit, signed_limit]
  omega

theorem first_failures :
    133145 * (127*127 : Int) > 2147483647 ∧
    133145 * (-127*127 : Int) < -2147483648 ∧
    132105 * (128*127 : Int) > 2147483647 ∧
    132105 * (-128*127 : Int) < -2147483648 := by decide

theorem gs128 (blocks : Nat) :
    ∀ kb < blocks, reliable 128 (4*32) := by
  intro _ _
  exact (signed_limit _).mpr (by decide)

theorem partial_exact_f32 {x w : Nat → Int} (hx : bounded 128 x)
    (hw : bounded 127 w) (j : Nat) (hj : j ≤ 128) :
    -2080768 ≤ dot x w j ∧ dot x w j ≤ 2080768 ∧
    -16777216 < dot x w j ∧ dot x w j < 16777216 := by
  have := dot_bounds hx hw j
  omega

-- Full-row int32 safety does not imply exact conversion to binary32.
-- 1042 maximal terms and a final unit, then zero padding.
theorem inexact_full_row :
    let v : Int := 1042*127*127+1
    fits v ∧ 16777216 < v ∧ v < 33554432 ∧ v%2 = 1 := by
  unfold fits
  decide

end NaxInt32Bounds
