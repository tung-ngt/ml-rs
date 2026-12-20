use crate::{
    backend::{tensor::math_ops::MathOps, Backend},
    nn::{
        dynamic_layer::{DynBackward, DynForward, DynGrad, DynInputGrad},
        Backward, Forward, InputGrad,
    },
    tensor::{datatype::DataType, Tensor},
};

pub struct ReLU<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    input: Option<Tensor<D, T, B>>,
}

impl<const D: usize, T, B> Default for ReLU<D, T, B>
where
    T: DataType,
    B: Backend,
{
    fn default() -> Self {
        Self { input: None }
    }
}

impl<const D: usize, T, B> ReLU<D, T, B>
where
    T: DataType,
    B: Backend,
{
    fn relu(x: T) -> T {
        if x > T::ZERO {
            x
        } else {
            T::ZERO
        }
    }

    fn derivative(x: T) -> T {
        if x > T::ZERO {
            T::ONE
        } else {
            T::ZERO
        }
    }
}

impl<const D: usize, T, B> Forward<D, D, T, B> for ReLU<D, T, B>
where
    T: DataType,
    B: MathOps,
{
    fn forward(&mut self, input: &Tensor<D, T, B>) -> Tensor<D, T, B> {
        self.input = Some(input.clone());
        input.apply(Self::relu)
    }
}

pub struct ReLUGrad<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    input: Tensor<D, T, B>,
}

impl<const D: usize, T, B> InputGrad<D, T, B> for ReLUGrad<D, T, B>
where
    T: DataType,
    B: Backend,
{
    fn input(&self) -> Tensor<D, T, B> {
        self.input.clone()
    }
}

impl<const D: usize, T, B> Backward<D, D, T, B> for ReLU<D, T, B>
where
    T: DataType,
    B: MathOps,
{
    type Grad = ReLUGrad<D, T, B>;
    fn backward(&self, next_grad: &Tensor<D, T, B>) -> Self::Grad {
        Self::Grad {
            input: self
                .input
                .as_ref()
                .expect("havent forward")
                .apply(Self::derivative)
                .mul_elem(next_grad),
        }
    }
}

impl<T, B> DynForward<T, B> for ReLU<2, T, B>
where
    T: DataType,
    B: MathOps,
{
    fn dyn_forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        Forward::forward(self, input)
    }
}

impl<T, B> DynBackward<T, B> for ReLU<2, T, B>
where
    T: DataType,
    B: MathOps,
{
    fn dyn_backward(&self, next_grad: &Tensor<2, T, B>) -> DynGrad<T, B> {
        DynGrad::ReLU(Backward::backward(self, next_grad))
    }
}

impl<T, B> DynInputGrad<T, B> for ReLUGrad<2, T, B>
where
    T: DataType,
    B: Backend,
{
    fn dyn_input(&self) -> Tensor<2, T, B> {
        self.input.clone()
    }
}
