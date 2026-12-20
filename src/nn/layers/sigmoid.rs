use std::ops;

use crate::backend::tensor::math_ops::MathOps;
use crate::backend::Backend;
use crate::nn::dynamic_layer::{DynBackward, DynForward, DynGrad, DynInputGrad};
use crate::nn::{Backward, Forward, InputGrad};
use crate::tensor::datatype::{DataType, Exp};
use crate::tensor::Tensor;

pub struct Sigmoid<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    input_sig: Option<Tensor<D, T, B>>,
}

impl<const D: usize, T, B> Default for Sigmoid<D, T, B>
where
    T: DataType,
    B: Backend,
{
    fn default() -> Self {
        Self { input_sig: None }
    }
}

impl<const D: usize, T, B> Sigmoid<D, T, B>
where
    T: DataType + ops::Neg<Output = T> + Exp,
    B: Backend,
{
    fn sigmoid(x: T) -> T {
        T::ONE / (T::ONE + (-x).exp())
    }
}

impl<const D: usize, T, B> Forward<D, D, T, B> for Sigmoid<D, T, B>
where
    T: DataType + ops::Neg<Output = T> + Exp,
    B: MathOps,
{
    fn forward(&mut self, input: &Tensor<D, T, B>) -> Tensor<D, T, B> {
        let output = input.apply(Self::sigmoid);
        self.input_sig = Some(output.clone());
        output
    }
}

pub struct SigmoidGrad<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    input: Tensor<D, T, B>,
}

impl<const D: usize, T, B> InputGrad<D, T, B> for SigmoidGrad<D, T, B>
where
    T: DataType,
    B: Backend,
{
    fn input(&self) -> Tensor<D, T, B> {
        self.input.clone()
    }
}

impl<const D: usize, T, B> Backward<D, D, T, B> for Sigmoid<D, T, B>
where
    T: DataType,
    B: MathOps,
{
    type Grad = SigmoidGrad<D, T, B>;
    fn backward(&self, next_grad: &Tensor<D, T, B>) -> Self::Grad {
        let input = self.input_sig.as_ref().expect("havent forward");
        let input = input
            .mul_elem(&Tensor::value_sub(T::ONE, input))
            .mul_elem(next_grad);
        Self::Grad { input }
    }
}

impl<T, B> DynForward<T, B> for Sigmoid<2, T, B>
where
    T: DataType + ops::Neg<Output = T> + Exp,
    B: MathOps,
{
    fn dyn_forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        Forward::forward(self, input)
    }
}

impl<T, B> DynBackward<T, B> for Sigmoid<2, T, B>
where
    T: DataType,
    B: MathOps,
{
    fn dyn_backward(&self, next_grad: &Tensor<2, T, B>) -> DynGrad<T, B> {
        DynGrad::Sigmoid(Backward::backward(self, next_grad))
    }
}

impl<T, B> DynInputGrad<T, B> for SigmoidGrad<2, T, B>
where
    T: DataType,
    B: Backend,
{
    fn dyn_input(&self) -> Tensor<2, T, B> {
        self.input.clone()
    }
}

//impl DynLayer for Sigmoid<2> {
//    fn forward(&mut self, input: &Tensor<2>) -> Tensor<2> {
//        Forward::forward(self, input)
//    }
//
//    fn backward(&self, next_grad: &Tensor<2>) -> DynGrad {
//        DynGrad::Sigmoid(Backward::backward(self, next_grad))
//    }
//
//    fn update(&mut self, _optimizer: &mut DynOptimizer, _grad: &DynGrad) {}
//}
