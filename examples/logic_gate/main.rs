#![allow(unused)]

mod relu;
mod sigmoid;
mod train;

use ml_rs::random::{pcg::PCG, RandomGenerator};

use crate::train::{and_dataset, train_relu, train_sigmoid, xor_dataset};

fn main() {
    let mut random_generator = PCG::new(42, 42);
    let mut random = || random_generator.next_uniform(0.0, 1.0);
    train_sigmoid(and_dataset(), true, 1000, 0.1, Some(&mut random));
}
