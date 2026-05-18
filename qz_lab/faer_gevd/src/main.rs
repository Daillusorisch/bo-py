use dyn_stack::{MemBuffer, MemStack};
use faer::diag::Diag;
use faer::linalg::evd::ComputeEigenvectors;
use faer::linalg::gevd::{
    gevd_cplx, gevd_cplx_lapack_active_hessenberg_only, gevd_cplx_lapack_active_qr_only,
    gevd_cplx_lapack_active_qz, gevd_scratch, GevdParams,
};
use faer::prelude::ReborrowMut;
use faer::{c64, Mat, Par, Spec};
use ndarray::{Array1, Array2};
use ndarray_npy::{read_npy, write_npy};
use num_complex::Complex64;
use std::env;
use std::fs;
use std::path::PathBuf;

fn array_to_mat(a: &Array2<Complex64>) -> Mat<c64> {
    let (nrows, ncols) = a.dim();
    Mat::<c64>::from_fn(nrows, ncols, |i, j| {
        let z = a[(i, j)];
        c64::new(z.re, z.im)
    })
}

fn mat_to_array(a: &Mat<c64>) -> Array2<Complex64> {
    Array2::<Complex64>::from_shape_fn((a.nrows(), a.ncols()), |(i, j)| {
        let z = a[(i, j)];
        Complex64::new(z.re, z.im)
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 && args.len() != 6 {
        eprintln!(
            "usage: bo-faer-gevd A.npy B.npy output_dir compute_vectors(0|1) [auto|unblocked|active-qz|hessenberg-only|qr-only]"
        );
        std::process::exit(2);
    }

    let a: Array2<Complex64> = read_npy(&args[1]).expect("read A.npy");
    let b: Array2<Complex64> = read_npy(&args[2]).expect("read B.npy");
    let out_dir = PathBuf::from(&args[3]);
    let compute_vectors = args[4].parse::<u8>().expect("parse compute_vectors") != 0;
    let mode = args.get(5).map(String::as_str).unwrap_or("auto");

    let (n, ncols) = a.dim();
    assert_eq!(n, ncols, "A must be square");
    assert_eq!(b.dim(), (n, n), "B must match A");

    let mut a_mat = array_to_mat(&a);
    let mut b_mat = array_to_mat(&b);
    let mut alpha = Diag::<c64>::zeros(n);
    let mut beta = Diag::<c64>::zeros(n);
    let mut left = Mat::<c64>::identity(n, n);
    let mut right = Mat::<c64>::identity(n, n);
    let eigvec_mode = if compute_vectors {
        ComputeEigenvectors::Yes
    } else {
        ComputeEigenvectors::No
    };

    let mut params = Spec::<GevdParams, c64>::default();
    match mode {
        "auto" => {}
        "unblocked" | "active-qz" | "hessenberg-only" | "qr-only" => {
            // LAPACK's ZHGEQZ path is unblocked. faer defaults to a blocked
            // AED/multishift path for n=156, so this switch isolates whether
            // the BO Darwin mismatch is in blocking/AED or in the base QZ logic.
            params.schur.blocking_threshold = usize::MAX;
        }
        other => panic!("unknown mode: {other}"),
    }

    let mut buffer = MemBuffer::new(gevd_scratch::<c64>(
        n,
        eigvec_mode,
        eigvec_mode,
        Par::Seq,
        params,
    ));
    if mode == "active-qz" || mode == "hessenberg-only" || mode == "qr-only" {
        let active = fs::read_to_string(out_dir.join("active_block.txt"))
            .expect("read active_block.txt for active-qz mode");
        let mut parts = active.split_whitespace();
        let ilo = parts.next().expect("active ilo").parse::<usize>().expect("parse ilo");
        let ihi = parts.next().expect("active ihi").parse::<usize>().expect("parse ihi");
        if mode == "hessenberg-only" {
            gevd_cplx_lapack_active_hessenberg_only(
                ilo,
                ihi,
                a_mat.as_mut(),
                b_mat.as_mut(),
                if compute_vectors { Some(left.as_mut()) } else { None },
                if compute_vectors { Some(right.as_mut()) } else { None },
                Par::Seq,
                MemStack::new(&mut buffer),
                params,
            )
            .expect("faer hessenberg-only failed");
        } else if mode == "qr-only" {
            gevd_cplx_lapack_active_qr_only(
                ilo,
                ihi,
                a_mat.as_mut(),
                b_mat.as_mut(),
                if compute_vectors { Some(left.as_mut()) } else { None },
                if compute_vectors { Some(right.as_mut()) } else { None },
                Par::Seq,
                MemStack::new(&mut buffer),
                params,
            )
            .expect("faer qr-only failed");
        } else {
            gevd_cplx_lapack_active_qz(
                ilo,
                ihi,
                a_mat.as_mut(),
                b_mat.as_mut(),
                alpha.rb_mut(),
                beta.rb_mut(),
                if compute_vectors { Some(left.as_mut()) } else { None },
                if compute_vectors { Some(right.as_mut()) } else { None },
                Par::Seq,
                MemStack::new(&mut buffer),
                params,
            )
            .expect("faer active-qz failed");
        }
    } else {
        gevd_cplx(
            a_mat.as_mut(),
            b_mat.as_mut(),
            alpha.rb_mut(),
            beta.rb_mut(),
            if compute_vectors { Some(left.as_mut()) } else { None },
            if compute_vectors { Some(right.as_mut()) } else { None },
            Par::Seq,
            MemStack::new(&mut buffer),
            params,
        )
        .expect("faer gevd_cplx failed");
    }

    let alpha_out = Array1::<Complex64>::from_shape_fn(n, |i| {
        Complex64::new(alpha[i].re, alpha[i].im)
    });
    let beta_out = Array1::<Complex64>::from_shape_fn(n, |i| {
        Complex64::new(beta[i].re, beta[i].im)
    });
    write_npy(out_dir.join("faer_alpha.npy"), &alpha_out).expect("write alpha");
    write_npy(out_dir.join("faer_beta.npy"), &beta_out).expect("write beta");
    write_npy(out_dir.join("faer_schur_a.npy"), &mat_to_array(&a_mat)).expect("write schur A");
    write_npy(out_dir.join("faer_schur_b.npy"), &mat_to_array(&b_mat)).expect("write schur B");

    if compute_vectors {
        write_npy(out_dir.join("faer_left.npy"), &mat_to_array(&left)).expect("write left");
        write_npy(out_dir.join("faer_right.npy"), &mat_to_array(&right)).expect("write right");
    }
}
