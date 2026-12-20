use sgd::SGD;

use crate::{
    backend::nn::optimizer::sgd::SGDBackend,
    nn::Optimizer,
    tensor::{
        datatype::{DataType, LossyFromDataType},
        Tensor,
    },
};

pub mod sgd;

pub enum DynOptimizer {
    SGD(SGD),
}

impl DynOptimizer {
    pub fn step<const WEIGHT_D: usize, T, B>(
        &mut self,
        weights: &mut Tensor<WEIGHT_D, T, B>,
        grad: &Tensor<WEIGHT_D, T, B>,
    ) where
        T: DataType + LossyFromDataType<f32>,
        B: SGDBackend,
    {
        match self {
            Self::SGD(o) => o.step(weights, grad),
        }
    }
}

impl<B> Optimizer<B> for DynOptimizer
where
    B: SGDBackend,
{
    fn step<const WEIGHT_D: usize, T>(
        &mut self,
        weights: &mut Tensor<WEIGHT_D, T, B>,
        grad: &Tensor<WEIGHT_D, T, B>,
    ) where
        T: DataType + LossyFromDataType<f32>,
    {
        DynOptimizer::step(self, weights, grad);
    }
}
