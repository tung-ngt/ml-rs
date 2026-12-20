pub mod dynamic_layer;
pub mod layers;
pub mod loss;
pub mod optimizer;

//pub use dynamic_layer::DynLayer;

use crate::{
    backend::Backend,
    tensor::{
        datatype::{DataType, LossyFromDataType},
        Tensor,
    },
};

pub trait Forward<const IN_D: usize, const OUT_D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    fn forward(&mut self, input: &Tensor<IN_D, T, B>) -> Tensor<OUT_D, T, B>;
}

pub trait InputGrad<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    fn input(&self) -> Tensor<D, T, B>;
}

pub trait Backward<const IN_D: usize, const OUT_D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    type Grad: InputGrad<IN_D, T, B>;
    fn backward(&self, next_grad: &Tensor<OUT_D, T, B>) -> Self::Grad;
}

pub trait Update<B>
where
    B: Backend,
{
    type Grad;
    fn update<O>(&mut self, optimizer: &mut O, grad: &Self::Grad)
    where
        O: Optimizer<B>;
}

pub trait Optimizer<B>
where
    B: Backend,
{
    fn step<const WEIGHT_D: usize, T>(
        &mut self,
        weights: &mut Tensor<WEIGHT_D, T, B>,
        grad: &Tensor<WEIGHT_D, T, B>,
    ) where
        T: DataType + LossyFromDataType<f32>;
}

pub trait Loss<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    fn loss_grad(
        &mut self,
        prediction: Tensor<D, T, B>,
        target: Tensor<D, T, B>,
    ) -> Tensor<D, T, B>;
}
