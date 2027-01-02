//! CSR sparse matrix-matrix multiplication (`C = A * B`).
//!
//! Sparse products use a two-level `u64` bitset workspace so each row touches
//! only its active columns and active 64-column words instead of clearing and
//! scanning all `n` columns. Dense-like products where the average estimated
//! multiply-adds per output position is at least one (`nnz(A) * nnz(B) >= m * k * n`)
//! use a plain `bool`-flag accumulator so the inner loop writes pure stores
//! without read-modify-write bitset hazards.
//!
//! Both paths accumulate each `(i, j)` sum in the exact `(a_idx, b_idx)`
//! storage order of `A` and `B` starting from `T::zero()`, emit strictly
//! ascending column indices `< n` without duplicates, and drop entries whose
//! magnitude is at most `T::epsilon()`.

use crate::csr::CsrMatrix;
use oxiblas_core::scalar::{Field, Scalar};

/// Returns `true` when the average estimated multiply-adds per entry of the
/// `m x n` product is at least one (`nnz(A) * nnz(B) >= m * k * n`).
#[inline]
pub(super) fn use_dense_accumulator(
    m: usize,
    k: usize,
    n: usize,
    a_nnz: usize,
    b_nnz: usize,
) -> bool {
    let est_flops = (a_nnz as u128).saturating_mul(b_nnz as u128);
    let output_scale = (m as u128)
        .saturating_mul(k as u128)
        .saturating_mul(n as u128);
    est_flops >= output_scale
}

/// Drains set bits of one 64-column bitset word in strictly ascending column
/// order, resetting each touched `workspace` entry back to zero.
#[inline]
fn drain_word<T: Scalar + Clone + Field>(
    col_base: usize,
    mut word: u64,
    eps: &T::Real,
    workspace: &mut [T],
    out_cols: &mut Vec<usize>,
    out_vals: &mut Vec<T>,
) {
    while word != 0 {
        let tz = word.trailing_zeros() as usize;
        word &= word - 1;
        let j = col_base + tz;
        let val = core::mem::replace(&mut workspace[j], T::zero());
        if Scalar::abs(val.clone()) > *eps {
            out_cols.push(j);
            out_vals.push(val);
        }
    }
}

/// Accumulates one row using a two-level `u64` bitset workspace.
///
/// Preconditions (maintained by callers): `workspace.len() == n`,
/// `bits.len() == n.div_ceil(64)`, `summary.len() == bits.len().div_ceil(64)`,
/// and all three slices are zeroed on entry (and restored to zero on exit).
#[allow(clippy::too_many_arguments)]
fn accumulate_row_bitset<T: Scalar + Clone + Field>(
    a_cols: &[usize],
    a_vals: &[T],
    b_row_ptrs: &[usize],
    b_cols: &[usize],
    b_vals: &[T],
    eps: &T::Real,
    workspace: &mut [T],
    bits: &mut [u64],
    summary: &mut [u64],
    out_cols: &mut Vec<usize>,
    out_vals: &mut Vec<T>,
) {
    if a_cols.is_empty() {
        return;
    }
    if bits.len() == 1 {
        let mut b_word = 0u64;
        for (&k, a_val) in a_cols.iter().zip(a_vals) {
            let b_start = b_row_ptrs[k];
            let b_end = b_row_ptrs[k + 1];
            for (&j, b_val) in b_cols[b_start..b_end].iter().zip(&b_vals[b_start..b_end]) {
                b_word |= 1u64 << (j & 63);
                workspace[j] = workspace[j].clone() + a_val.clone() * b_val.clone();
            }
        }
        drain_word(0, b_word, eps, workspace, out_cols, out_vals);
        return;
    }
    if bits.len() <= 64 {
        let mut s_word = 0u64;
        for (&k, a_val) in a_cols.iter().zip(a_vals) {
            let b_start = b_row_ptrs[k];
            let b_end = b_row_ptrs[k + 1];
            for (&j, b_val) in b_cols[b_start..b_end].iter().zip(&b_vals[b_start..b_end]) {
                let word = j >> 6;
                bits[word] |= 1u64 << (j & 63);
                s_word |= 1u64 << word;
                workspace[j] = workspace[j].clone() + a_val.clone() * b_val.clone();
            }
        }
        while s_word != 0 {
            let w_idx = s_word.trailing_zeros() as usize;
            s_word &= s_word - 1;
            let b_word = core::mem::replace(&mut bits[w_idx], 0);
            drain_word(w_idx << 6, b_word, eps, workspace, out_cols, out_vals);
        }
        return;
    }
    for (&k, a_val) in a_cols.iter().zip(a_vals) {
        let b_start = b_row_ptrs[k];
        let b_end = b_row_ptrs[k + 1];
        for (&j, b_val) in b_cols[b_start..b_end].iter().zip(&b_vals[b_start..b_end]) {
            let word = j >> 6;
            bits[word] |= 1u64 << (j & 63);
            summary[word >> 6] |= 1u64 << (word & 63);
            workspace[j] = workspace[j].clone() + a_val.clone() * b_val.clone();
        }
    }
    for (s_idx, s_slot) in summary.iter_mut().enumerate() {
        let mut s_word = *s_slot;
        if s_word == 0 {
            continue;
        }
        *s_slot = 0;
        let w_base = s_idx << 6;
        while s_word != 0 {
            let s_tz = s_word.trailing_zeros() as usize;
            s_word &= s_word - 1;
            let w_idx = w_base + s_tz;
            let b_word = core::mem::replace(&mut bits[w_idx], 0);
            drain_word(w_idx << 6, b_word, eps, workspace, out_cols, out_vals);
        }
    }
}

/// Accumulates one row using a dense `bool`-flag workspace.
///
/// Preconditions (maintained by callers): `workspace.len() == n`,
/// `col_flags.len() == n`, and both slices are zeroed on entry (and restored
/// to zero on exit).
#[allow(clippy::too_many_arguments)]
fn accumulate_row_dense<T: Scalar + Clone + Field>(
    a_cols: &[usize],
    a_vals: &[T],
    b_row_ptrs: &[usize],
    b_cols: &[usize],
    b_vals: &[T],
    eps: &T::Real,
    workspace: &mut [T],
    col_flags: &mut [bool],
    out_cols: &mut Vec<usize>,
    out_vals: &mut Vec<T>,
) {
    if a_cols.is_empty() {
        return;
    }
    for (&k, a_val) in a_cols.iter().zip(a_vals) {
        let b_start = b_row_ptrs[k];
        let b_end = b_row_ptrs[k + 1];
        for (&j, b_val) in b_cols[b_start..b_end].iter().zip(&b_vals[b_start..b_end]) {
            workspace[j] = workspace[j].clone() + a_val.clone() * b_val.clone();
            col_flags[j] = true;
        }
    }
    for j in 0..col_flags.len() {
        if col_flags[j] {
            col_flags[j] = false;
            let val = core::mem::replace(&mut workspace[j], T::zero());
            if Scalar::abs(val.clone()) > *eps {
                out_cols.push(j);
                out_vals.push(val);
            }
        }
    }
}

/// Sequential CSR x CSR sparse matrix multiplication: `C = A * B`.
pub(super) fn spmm_sparse_impl<T: Scalar + Clone + Field>(
    a: &CsrMatrix<T>,
    b: &CsrMatrix<T>,
) -> CsrMatrix<T> {
    assert_eq!(a.ncols(), b.nrows(), "Inner dimensions must match");
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    if m == 0 || n == 0 || a.nnz() == 0 || b.nnz() == 0 {
        return CsrMatrix::zeros(m, n);
    }
    let init_cap = a.nnz().min(b.nnz()).min(m.saturating_mul(n));
    let mut row_ptrs = Vec::with_capacity(m + 1);
    let mut col_indices = Vec::with_capacity(init_cap);
    let mut values = Vec::with_capacity(init_cap);
    row_ptrs.push(0);

    let a_row_ptrs = a.row_ptrs();
    let a_cols = a.col_indices();
    let a_vals = a.values();
    let b_row_ptrs = b.row_ptrs();
    let b_cols = b.col_indices();
    let b_vals = b.values();
    let eps = T::epsilon();
    let mut workspace = vec![T::zero(); n];

    if use_dense_accumulator(m, k, n, a.nnz(), b.nnz()) {
        let mut col_flags = vec![false; n];
        for i in 0..m {
            let a_start = a_row_ptrs[i];
            let a_end = a_row_ptrs[i + 1];
            accumulate_row_dense(
                &a_cols[a_start..a_end],
                &a_vals[a_start..a_end],
                b_row_ptrs,
                b_cols,
                b_vals,
                &eps,
                &mut workspace,
                &mut col_flags,
                &mut col_indices,
                &mut values,
            );
            row_ptrs.push(values.len());
        }
    } else {
        let num_words = n.div_ceil(64);
        let num_summary = num_words.div_ceil(64);
        let mut bits = vec![0u64; num_words];
        let mut summary = vec![0u64; num_summary];
        for i in 0..m {
            let a_start = a_row_ptrs[i];
            let a_end = a_row_ptrs[i + 1];
            accumulate_row_bitset(
                &a_cols[a_start..a_end],
                &a_vals[a_start..a_end],
                b_row_ptrs,
                b_cols,
                b_vals,
                &eps,
                &mut workspace,
                &mut bits,
                &mut summary,
                &mut col_indices,
                &mut values,
            );
            row_ptrs.push(values.len());
        }
    }

    // SAFETY: `row_ptrs` starts at 0 and gets the running `values.len()`
    // pushed once per row, so it has `m + 1` non-decreasing entries ending at
    // nnz; `col_indices` and `values` are only pushed together, so their
    // lengths match; both row accumulators mark only columns `j < n` from
    // `b.col_indices()` and emit marked columns in strictly ascending order,
    // so each row is strictly increasing, `< n`, and duplicate-free.
    unsafe { CsrMatrix::new_unchecked(m, n, row_ptrs, col_indices, values) }
}

/// Parallel CSR x CSR sparse matrix multiplication: `C = A * B`.
#[cfg(feature = "parallel")]
pub(super) fn spmm_sparse_par_impl<T>(a: &CsrMatrix<T>, b: &CsrMatrix<T>) -> CsrMatrix<T>
where
    T: Scalar + Clone + Field + Send + Sync,
{
    use rayon::prelude::*;

    assert_eq!(a.ncols(), b.nrows(), "Inner dimensions must match");
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    if m == 0 || n == 0 || a.nnz() == 0 || b.nnz() == 0 {
        return CsrMatrix::zeros(m, n);
    }
    const PAR_THRESHOLD: usize = 100;
    if m < PAR_THRESHOLD {
        return spmm_sparse_impl(a, b);
    }

    let a_row_ptrs = a.row_ptrs();
    let a_cols = a.col_indices();
    let a_vals = a.values();
    let b_row_ptrs = b.row_ptrs();
    let b_cols = b.col_indices();
    let b_vals = b.values();
    let eps = T::epsilon();

    let row_results: Vec<(Vec<usize>, Vec<T>)> = if use_dense_accumulator(m, k, n, a.nnz(), b.nnz())
    {
        (0..m)
            .into_par_iter()
            .map_init(
                || (vec![T::zero(); n], vec![false; n]),
                |(workspace, col_flags), i| {
                    let a_start = a_row_ptrs[i];
                    let a_end = a_row_ptrs[i + 1];
                    let mut row_cols = Vec::new();
                    let mut row_vals = Vec::new();
                    accumulate_row_dense(
                        &a_cols[a_start..a_end],
                        &a_vals[a_start..a_end],
                        b_row_ptrs,
                        b_cols,
                        b_vals,
                        &eps,
                        workspace,
                        col_flags,
                        &mut row_cols,
                        &mut row_vals,
                    );
                    (row_cols, row_vals)
                },
            )
            .collect()
    } else {
        let num_words = n.div_ceil(64);
        let num_summary = num_words.div_ceil(64);
        (0..m)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![T::zero(); n],
                        vec![0u64; num_words],
                        vec![0u64; num_summary],
                    )
                },
                |(workspace, bits, summary), i| {
                    let a_start = a_row_ptrs[i];
                    let a_end = a_row_ptrs[i + 1];
                    let mut row_cols = Vec::new();
                    let mut row_vals = Vec::new();
                    accumulate_row_bitset(
                        &a_cols[a_start..a_end],
                        &a_vals[a_start..a_end],
                        b_row_ptrs,
                        b_cols,
                        b_vals,
                        &eps,
                        workspace,
                        bits,
                        summary,
                        &mut row_cols,
                        &mut row_vals,
                    );
                    (row_cols, row_vals)
                },
            )
            .collect()
    };

    let total_nnz: usize = row_results.iter().map(|(cols, _)| cols.len()).sum();
    let mut row_ptrs = Vec::with_capacity(m + 1);
    let mut col_indices = Vec::with_capacity(total_nnz);
    let mut values = Vec::with_capacity(total_nnz);
    row_ptrs.push(0);
    for (row_cols, row_vals) in row_results {
        col_indices.extend(row_cols);
        values.extend(row_vals);
        row_ptrs.push(values.len());
    }

    // SAFETY: `row_results` holds exactly one `(row_cols, row_vals)` pair per
    // row (`(0..m)` mapped and collected in order), so `row_ptrs` gets 0 plus
    // `m` running `values.len()` values: `m + 1` non-decreasing entries ending
    // at nnz. Each pair was produced by an accumulator that pushes column and
    // value together and emits strictly ascending columns `< n` without
    // duplicates.
    unsafe { CsrMatrix::new_unchecked(m, n, row_ptrs, col_indices, values) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coo::CooMatrixBuilder;
    use crate::ops::functions::{spmm_sparse, spmm_sparse_auto};
    use num_complex::Complex64;

    /// Reference dense-accumulator CSR multiply matching the original contract.
    fn reference_spmm(a: &CsrMatrix<f64>, b: &CsrMatrix<f64>) -> CsrMatrix<f64> {
        let m = a.nrows();
        let n = b.ncols();
        let mut row_ptrs = Vec::with_capacity(m + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();
        row_ptrs.push(0);
        let mut ws = vec![0.0f64; n];
        let mut flags = vec![false; n];
        for i in 0..m {
            ws.fill(0.0);
            flags.fill(false);
            for a_idx in a.row_ptrs()[i]..a.row_ptrs()[i + 1] {
                let k = a.col_indices()[a_idx];
                let av = a.values()[a_idx];
                for b_idx in b.row_ptrs()[k]..b.row_ptrs()[k + 1] {
                    let j = b.col_indices()[b_idx];
                    ws[j] += av * b.values()[b_idx];
                    flags[j] = true;
                }
            }
            for j in 0..n {
                if flags[j] && ws[j].abs() > f64::EPSILON {
                    col_indices.push(j);
                    values.push(ws[j]);
                }
            }
            row_ptrs.push(values.len());
        }
        CsrMatrix::new(m, n, row_ptrs, col_indices, values).expect("reference CSR valid")
    }

    fn assert_csr_bit_equal(got: &CsrMatrix<f64>, expected: &CsrMatrix<f64>) {
        assert_eq!(got.shape(), expected.shape());
        assert_eq!(got.row_ptrs(), expected.row_ptrs());
        assert_eq!(got.col_indices(), expected.col_indices());
        assert_eq!(got.values().len(), expected.values().len());
        // Verify CSR contract and strictly ascending columns per row.
        assert!(
            CsrMatrix::new(
                got.nrows(),
                got.ncols(),
                got.row_ptrs().to_vec(),
                got.col_indices().to_vec(),
                got.values().to_vec(),
            )
            .is_ok(),
            "output violated CSR contract"
        );
        for i in 0..got.nrows() {
            let row = &got.col_indices()[got.row_ptrs()[i]..got.row_ptrs()[i + 1]];
            assert!(
                row.windows(2).all(|pair| pair[0] < pair[1]),
                "row {i} columns not strictly ascending: {row:?}"
            );
        }
        for (idx, (&g, &e)) in got.values().iter().zip(expected.values()).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "value bit mismatch at entry {idx}: got {g:?}, expected {e:?}"
            );
        }
    }

    #[test]
    fn test_spmm_empty_and_zero_nnz() {
        let a0 = CsrMatrix::<f64>::zeros(0, 4);
        let b0 = CsrMatrix::<f64>::zeros(4, 3);
        assert_csr_bit_equal(&spmm_sparse(&a0, &b0), &reference_spmm(&a0, &b0));

        let a1 = CsrMatrix::<f64>::zeros(3, 4);
        let b1 = CsrMatrix::<f64>::zeros(4, 0);
        assert_csr_bit_equal(&spmm_sparse(&a1, &b1), &reference_spmm(&a1, &b1));

        let a_nz = CsrMatrix::new(3, 4, vec![0, 1, 1, 2], vec![0, 3], vec![2.0, 5.0]).unwrap();
        let b_zero = CsrMatrix::<f64>::zeros(4, 5);
        assert_csr_bit_equal(
            &spmm_sparse(&a_nz, &b_zero),
            &reference_spmm(&a_nz, &b_zero),
        );
    }

    #[test]
    fn test_spmm_single_word_bitset_boundaries() {
        // n == 64 with sparse density exercises the single-word register bitmask path,
        // including column 0, column 63, empty rows, and multi-row workspace reset.
        let mut ab = CooMatrixBuilder::new(6, 8);
        ab.add(0, 0, 2.0);
        ab.add(0, 3, -1.5);
        // Row 1 intentionally empty
        ab.add(2, 3, 4.0);
        ab.add(2, 7, 0.5);
        ab.add(5, 0, -1.0);
        ab.add(5, 7, 3.0);
        let a = ab.build().to_csr();

        let mut bb = CooMatrixBuilder::new(8, 64);
        bb.add(0, 0, 1.25);
        bb.add(0, 63, -2.0);
        bb.add(3, 0, 0.5);
        bb.add(3, 31, 3.0);
        bb.add(3, 63, 4.0);
        bb.add(7, 63, -0.25);
        let b = bb.build().to_csr();

        assert!(!use_dense_accumulator(
            a.nrows(),
            a.ncols(),
            b.ncols(),
            a.nnz(),
            b.nnz()
        ));
        let got = spmm_sparse(&a, &b);
        let exp = reference_spmm(&a, &b);
        assert_csr_bit_equal(&got, &exp);
    }

    #[test]
    fn test_spmm_single_summary_bitset_word_boundaries() {
        // 64 < n <= 4096 exercises the single-u64 summary path across word boundaries
        // (63/64, 127/128, 255/256) with multiple rows to verify bit and workspace reset.
        let mut ab = CooMatrixBuilder::new(8, 12);
        for i in 0..8 {
            if i == 3 {
                continue; // empty row
            }
            ab.add(i, i % 12, 1.5 + i as f64);
            ab.add(i, (i * 5 + 1) % 12, -0.75);
        }
        let a = ab.build().to_csr();

        let mut bb = CooMatrixBuilder::new(12, 300);
        let cols = [0, 63, 64, 127, 128, 191, 192, 255, 256, 299];
        for k in 0..12 {
            bb.add(k, cols[k % cols.len()], 2.0 + 0.25 * k as f64);
            bb.add(k, cols[(k * 3 + 2) % cols.len()], -1.125);
        }
        let b = bb.build().to_csr();

        assert!(!use_dense_accumulator(
            a.nrows(),
            a.ncols(),
            b.ncols(),
            a.nnz(),
            b.nnz()
        ));
        let got = spmm_sparse(&a, &b);
        let exp = reference_spmm(&a, &b);
        assert_csr_bit_equal(&got, &exp);
    }

    #[test]
    fn test_spmm_two_level_summary_bitset_over_4096_cols() {
        // n == 5000 (> 4096) exercises the multi-word summary slice path across
        // summary word 0 (cols 0..4096) and summary word 1 (cols 4096..5000).
        let mut ab = CooMatrixBuilder::new(5, 6);
        ab.add(0, 0, 2.0);
        ab.add(0, 2, -1.0);
        ab.add(1, 1, 3.0);
        ab.add(1, 5, 0.5);
        // Row 2 empty
        ab.add(3, 0, -2.0);
        ab.add(3, 4, 1.5);
        ab.add(4, 2, 0.25);
        ab.add(4, 5, -4.0);
        let a = ab.build().to_csr();

        let mut bb = CooMatrixBuilder::new(6, 5000);
        bb.add(0, 0, 1.0);
        bb.add(0, 4095, 2.0);
        bb.add(0, 4096, -3.0);
        bb.add(1, 64, 4.0);
        bb.add(1, 4999, 5.0);
        bb.add(2, 4095, 2.0); // cancels with row 0 on col 4095 when scaled
        bb.add(2, 4096, 1.5);
        bb.add(4, 63, -0.5);
        bb.add(4, 4160, 2.25);
        bb.add(5, 4999, 0.75);
        let b = bb.build().to_csr();

        assert!(!use_dense_accumulator(
            a.nrows(),
            a.ncols(),
            b.ncols(),
            a.nnz(),
            b.nnz()
        ));
        let got = spmm_sparse(&a, &b);
        let exp = reference_spmm(&a, &b);
        assert_csr_bit_equal(&got, &exp);
    }

    #[test]
    fn test_spmm_dense_accumulator_path_and_reset() {
        // Dense 24x24 product exercises `use_dense_accumulator == true` and
        // verifies workspace/col_flags reset cleanly between consecutive rows.
        let n = 24;
        let mut ab = CooMatrixBuilder::new(n, n);
        let mut bb = CooMatrixBuilder::new(n, n);
        for i in 0..n {
            for j in 0..n {
                if (i + j) % 2 == 0 {
                    ab.add(i, j, ((i * 3 + j) as f64) * 0.25 - 1.5);
                }
                if (i * 2 + j) % 2 == 0 {
                    bb.add(i, j, ((i + j * 5) as f64) * 0.125 - 1.0);
                }
            }
        }
        let a = ab.build().to_csr();
        let b = bb.build().to_csr();

        assert!(use_dense_accumulator(
            a.nrows(),
            a.ncols(),
            b.ncols(),
            a.nnz(),
            b.nnz()
        ));
        let got = spmm_sparse(&a, &b);
        let exp = reference_spmm(&a, &b);
        assert_csr_bit_equal(&got, &exp);
    }

    #[test]
    fn test_spmm_unsorted_inputs_cancellation_and_epsilon_cutoff() {
        let eps = f64::EPSILON;
        // Unsorted column order in both A and B (valid per CSR contract).
        let a = CsrMatrix::new(
            4,
            4,
            vec![0, 2, 4, 5, 6],
            vec![1, 0, 3, 2, 0, 1],
            vec![-1.0, 1.0, eps, 2.0 * eps, 1.0, 1.0],
        )
        .unwrap();
        let b = CsrMatrix::new(
            4,
            3,
            vec![0, 2, 4, 5, 6],
            vec![2, 0, 2, 0, 1, 0],
            vec![5.0, 3.0, 5.0, 3.0, 1.0, 1.0],
        )
        .unwrap();
        let got = spmm_sparse(&a, &b);
        let exp = reference_spmm(&a, &b);
        assert_csr_bit_equal(&got, &exp);
        // Row 0 cancels completely to 0; row 1 drops `eps` at col 0 and keeps `2*eps` at col 1.
        assert_eq!(got.get(0, 0), None);
        assert_eq!(got.get(0, 2), None);
        assert_eq!(got.get(1, 0), None);
        assert_eq!(got.get(1, 1), Some(&(2.0 * eps)));
    }

    #[test]
    fn test_spmm_f32_and_complex64() {
        let a32 =
            CsrMatrix::new(2, 3, vec![0, 2, 3], vec![2, 0, 1], vec![1.5f32, -2.0, 3.0]).unwrap();
        let b32 = CsrMatrix::new(
            3,
            2,
            vec![0, 1, 2, 4],
            vec![0, 1, 0, 1],
            vec![4.0f32, 5.0, 2.0, -1.0],
        )
        .unwrap();
        let c32 = spmm_sparse(&a32, &b32);
        assert_eq!(c32.get(0, 0), Some(&(-5.0f32)));
        assert_eq!(c32.get(0, 1), Some(&(-1.5f32)));
        assert_eq!(c32.get(1, 1), Some(&15.0f32));

        let ac = CsrMatrix::new(
            2,
            2,
            vec![0, 2, 3],
            vec![0, 1, 1],
            vec![
                Complex64::new(1.0, 2.0),
                Complex64::new(0.0, -1.0),
                Complex64::new(3.0, 0.0),
            ],
        )
        .unwrap();
        let cc = spmm_sparse(&ac, &ac);
        assert_eq!(cc.get(0, 0), Some(&Complex64::new(-3.0, 4.0)));
        assert_eq!(cc.get(0, 1), Some(&Complex64::new(2.0, -4.0)));
        assert_eq!(cc.get(1, 1), Some(&Complex64::new(9.0, 0.0)));
    }

    #[test]
    fn test_spmm_sparse_auto_large_sparse_and_dense_parity() {
        // m == 128 crosses `PAR_THRESHOLD = 100` when `--features parallel` is enabled,
        // exercising both bitset and dense paths in `spmm_sparse_par`.
        let m = 128;
        let n_sparse = 200;
        let mut ab_s = CooMatrixBuilder::new(m, m);
        let mut bb_s = CooMatrixBuilder::new(m, n_sparse);
        for i in 0..m {
            ab_s.add(i, i, 2.0);
            ab_s.add(i, (i * 7 + 3) % m, -0.5);
            bb_s.add(i, (i * 11 + 5) % n_sparse, 1.25);
            bb_s.add(i, (i * 19 + 1) % n_sparse, -0.75);
        }
        let a_s = ab_s.build().to_csr();
        let b_s = bb_s.build().to_csr();
        assert!(!use_dense_accumulator(
            a_s.nrows(),
            a_s.ncols(),
            b_s.ncols(),
            a_s.nnz(),
            b_s.nnz()
        ));
        let seq_s = spmm_sparse(&a_s, &b_s);
        let auto_s = spmm_sparse_auto(&a_s, &b_s);
        assert_csr_bit_equal(&seq_s, &reference_spmm(&a_s, &b_s));
        assert_csr_bit_equal(&auto_s, &seq_s);

        // Dense m == 110, k == 16, n == 16 -> `use_dense_accumulator == true` and `m >= 100`.
        let md = 110;
        let kd = 16;
        let nd = 16;
        let mut ab_d = CooMatrixBuilder::new(md, kd);
        let mut bb_d = CooMatrixBuilder::new(kd, nd);
        for i in 0..md {
            for k in 0..kd {
                if (i + k) % 2 == 0 {
                    ab_d.add(i, k, (i % 7) as f64 * 0.25 - 0.5);
                }
            }
        }
        for k in 0..kd {
            for j in 0..nd {
                if (k + j) % 2 == 0 {
                    bb_d.add(k, j, (j % 5) as f64 * 0.5 - 0.75);
                }
            }
        }
        let a_d = ab_d.build().to_csr();
        let b_d = bb_d.build().to_csr();
        assert!(use_dense_accumulator(
            a_d.nrows(),
            a_d.ncols(),
            b_d.ncols(),
            a_d.nnz(),
            b_d.nnz()
        ));
        let seq_d = spmm_sparse(&a_d, &b_d);
        let auto_d = spmm_sparse_auto(&a_d, &b_d);
        assert_csr_bit_equal(&seq_d, &reference_spmm(&a_d, &b_d));
        assert_csr_bit_equal(&auto_d, &seq_d);
    }

    #[test]
    fn test_spmm_workspace_invariants_restored_after_row() {
        // Verify that every row accumulator restores its workspace and flag/bitset
        // buffers completely to zero after draining a row (so stale flags never leak).
        let eps = f64::EPSILON;
        for n in [32usize, 300, 5000] {
            let b_row_ptrs = vec![0, 2];
            let b_cols = vec![0, n - 1];
            let b_vals = vec![2.0f64, -3.0];
            let mut workspace = vec![0.0f64; n];
            let num_words = n.div_ceil(64);
            let mut bits = vec![0u64; num_words];
            let mut summary = vec![0u64; num_words.div_ceil(64)];
            let mut out_cols = Vec::new();
            let mut out_vals = Vec::new();
            accumulate_row_bitset(
                &[0],
                &[1.5],
                &b_row_ptrs,
                &b_cols,
                &b_vals,
                &eps,
                &mut workspace,
                &mut bits,
                &mut summary,
                &mut out_cols,
                &mut out_vals,
            );
            assert_eq!(out_cols, vec![0, n - 1]);
            assert_eq!(out_vals, vec![3.0, -4.5]);
            assert!(
                workspace.iter().all(|&v| v == 0.0),
                "workspace not cleared for n={n}"
            );
            assert!(bits.iter().all(|&w| w == 0), "bits not cleared for n={n}");
            assert!(
                summary.iter().all(|&w| w == 0),
                "summary not cleared for n={n}"
            );
        }

        // Dense accumulator invariant check.
        let n = 16usize;
        let mut workspace = vec![0.0f64; n];
        let mut col_flags = vec![false; n];
        let mut out_cols = Vec::new();
        let mut out_vals = Vec::new();
        accumulate_row_dense(
            &[0],
            &[2.0],
            &[0, 2],
            &[1, 15],
            &[3.0, -1.0],
            &eps,
            &mut workspace,
            &mut col_flags,
            &mut out_cols,
            &mut out_vals,
        );
        assert_eq!(out_cols, vec![1, 15]);
        assert_eq!(out_vals, vec![6.0, -2.0]);
        assert!(workspace.iter().all(|&v| v == 0.0));
        assert!(col_flags.iter().all(|&f| !f));
    }
}
