//! Rust implementation of the shooting benchmark, called from Python through ctypes.

use rayon::prelude::*;
use std::slice::{from_raw_parts, from_raw_parts_mut};

const LEFT_END: f64 = -6.0;
const RIGHT_END: f64 = 6.0;
const STEP_COUNT: usize = 2000;
const STEP_SIZE: f64 = (RIGHT_END - LEFT_END) / STEP_COUNT as f64;
const BISECTION_COUNT: usize = 50;
const MAXIMUM_ENERGY: f64 = 60.0;
const INITIAL_SLOPE: f64 = 1e-6;
const LANES_PER_TASK: usize = 32;

/// `a * b + c`; with `FUSED` in one instruction, which Rust never does on its own.
#[inline(always)]
fn multiply_add<const FUSED: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
fn curvature<const FUSED: bool>(x: f64, psi: f64, energy: f64, coupling: f64) -> f64 {
    let x_squared = x * x;
    let potential = multiply_add::<FUSED>(0.5, x_squared, coupling * x_squared * x_squared);
    2.0 * (potential - energy) * psi
}

#[inline(always)]
fn runge_kutta_step<const FUSED: bool>(x: f64, psi: f64, slope: f64, energy: f64, coupling: f64) -> (f64, f64) {
    let half_step = 0.5 * STEP_SIZE;
    let advance = |start: f64, step: f64, rate: f64| multiply_add::<FUSED>(step, rate, start);
    let average = |k1: f64, k2: f64, k3: f64, k4: f64| {
        multiply_add::<FUSED>(2.0, k3, multiply_add::<FUSED>(2.0, k2, k1)) + k4
    };
    let (psi_1, slope_1) = (slope, curvature::<FUSED>(x, psi, energy, coupling));
    let psi_2 = advance(slope, half_step, slope_1);
    let slope_2 = curvature::<FUSED>(x + half_step, advance(psi, half_step, psi_1), energy, coupling);
    let psi_3 = advance(slope, half_step, slope_2);
    let slope_3 = curvature::<FUSED>(x + half_step, advance(psi, half_step, psi_2), energy, coupling);
    let psi_4 = advance(slope, STEP_SIZE, slope_3);
    let slope_4 = curvature::<FUSED>(x + STEP_SIZE, advance(psi, STEP_SIZE, psi_3), energy, coupling);
    (
        advance(psi, STEP_SIZE / 6.0, average(psi_1, psi_2, psi_3, psi_4)),
        advance(slope, STEP_SIZE / 6.0, average(slope_1, slope_2, slope_3, slope_4)),
    )
}

fn count_nodes<const FUSED: bool>(energy: f64, coupling: f64) -> i64 {
    let (mut psi, mut slope, mut nodes) = (0.0, INITIAL_SLOPE, 0);
    for index in 0..STEP_COUNT {
        let x = LEFT_END + index as f64 * STEP_SIZE;
        let (next_psi, next_slope) = runge_kutta_step::<FUSED>(x, psi, slope, energy, coupling);
        nodes += (next_psi * psi < 0.0) as i64;
        (psi, slope) = (next_psi, next_slope);
    }
    nodes
}

fn sequential<const FUSED: bool>(levels: &[i64], couplings: &[f64], energies: &mut [f64]) {
    for ((energy, &level), &coupling) in energies.iter_mut().zip(levels).zip(couplings) {
        let (mut low, mut high) = (0.0, MAXIMUM_ENERGY);
        for _ in 0..BISECTION_COUNT {
            let middle = 0.5 * (low + high);
            if count_nodes::<FUSED>(middle, coupling) > level { high = middle } else { low = middle }
        }
        *energy = 0.5 * (low + high);
    }
}

struct Lanes {
    psi: Vec<f64>,
    slope: Vec<f64>,
    nodes: Vec<i64>,
}

fn count_nodes_of_all<const FUSED: bool>(energies: &[f64], couplings: &[f64], lanes: &mut Lanes) {
    let count = energies.len();
    let (psi, slope, nodes) = (&mut lanes.psi[..count], &mut lanes.slope[..count], &mut lanes.nodes[..count]);
    let couplings = &couplings[..count];
    psi.fill(0.0);
    slope.fill(INITIAL_SLOPE);
    nodes.fill(0);
    for index in 0..STEP_COUNT {
        let x = LEFT_END + index as f64 * STEP_SIZE;
        for lane in 0..count {
            let (next_psi, next_slope) =
                runge_kutta_step::<FUSED>(x, psi[lane], slope[lane], energies[lane], couplings[lane]);
            nodes[lane] += (next_psi * psi[lane] < 0.0) as i64;
            psi[lane] = next_psi;
            slope[lane] = next_slope;
        }
    }
}

fn batched<const FUSED: bool>(levels: &[i64], couplings: &[f64], energies: &mut [f64]) {
    let count = energies.len();
    let (mut low, mut high, mut middle) = (vec![0.0; count], vec![MAXIMUM_ENERGY; count], vec![0.0; count]);
    let mut lanes = Lanes { psi: vec![0.0; count], slope: vec![0.0; count], nodes: vec![0; count] };
    for _ in 0..BISECTION_COUNT {
        for lane in 0..count {
            middle[lane] = 0.5 * (low[lane] + high[lane]);
        }
        count_nodes_of_all::<FUSED>(&middle, couplings, &mut lanes);
        for lane in 0..count {
            if lanes.nodes[lane] > levels[lane] {
                high[lane] = middle[lane]
            } else {
                low[lane] = middle[lane]
            }
        }
    }
    for lane in 0..count {
        energies[lane] = 0.5 * (low[lane] + high[lane]);
    }
}

/// Let the threads of rayon solve `size` problems at a time.
fn in_parallel(
    solve: impl Fn(&[i64], &[f64], &mut [f64]) + Sync, size: usize, levels: &[i64], couplings: &[f64],
    energies: &mut [f64],
) {
    let inputs = levels.par_chunks(size).zip(couplings.par_chunks(size));
    let tasks = energies.par_chunks_mut(size).zip(inputs);
    tasks.for_each(|(energies, (levels, couplings))| solve(levels, couplings, energies));
}

macro_rules! export {
    ($name:ident, $function:expr) => {
        /// # Safety
        /// The pointers have to refer to arrays of the given lengths.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            levels: *const i64, couplings: *const f64, energies: *mut f64, count: usize,
        ) {
            $function(
                from_raw_parts(levels, count),
                from_raw_parts(couplings, count),
                from_raw_parts_mut(energies, count),
            )
        }
    };
}

export!(shooting_sequential, sequential::<false>);
export!(shooting_batched, batched::<false>);
export!(shooting_sequential_fused, sequential::<true>);
export!(shooting_batched_fused, batched::<true>);
export!(shooting_sequential_parallel, |levels: &_, couplings: &_, energies: &mut _| {
    in_parallel(sequential::<true>, 1, levels, couplings, energies)
});
export!(shooting_batched_parallel, |levels: &_, couplings: &_, energies: &mut _| {
    in_parallel(batched::<true>, LANES_PER_TASK, levels, couplings, energies)
});
