use crate::{
    backend::{tensor::math_ops::MathOps, Backend},
    nn::{
        dynamic_layer::{DynBackward, DynForward, DynGrad, DynInputGrad},
        Backward, Forward, InputGrad,
    },
    tensor::{
        datatype::{DataType, LossyFromDataType},
        Tensor,
    },
};

pub struct LeakyReLU<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    input: Option<Tensor<D, T, B>>,
    negative_slope: T,
}

impl<const D: usize, T, B> Default for LeakyReLU<D, T, B>
where
    T: DataType + LossyFromDataType<f32>,
    B: Backend,
{
    fn default() -> Self {
        Self {
            input: None,
            negative_slope: T::lossy_from(0.01),
        }
    }
}

impl<const D: usize, T, B> LeakyReLU<D, T, B>
where
    T: DataType,
    B: Backend,
{
    pub fn new(negative_slope: T) -> Self {
        Self {
            input: None,
            negative_slope,
        }
    }

    fn leaky_relu(&self, x: T) -> T {
        if x > T::ZERO {
            x
        } else {
            self.negative_slope * x
        }
    }

    fn derivative(&self, x: T) -> T {
        if x > T::ZERO {
            T::ONE
        } else {
            self.negative_slope
        }
    }
}

impl<const D: usize, T, B> Forward<D, D, T, B> for LeakyReLU<D, T, B>
where
    T: DataType,
    B: MathOps,
{
    fn forward(&mut self, input: &Tensor<D, T, B>) -> Tensor<D, T, B> {
        self.input = Some(input.clone());
        input.apply(|x| self.leaky_relu(x))
    }
}

pub struct LeakyReLUGrad<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    input: Tensor<D, T, B>,
}

impl<const D: usize, T, B> InputGrad<D, T, B> for LeakyReLUGrad<D, T, B>
where
    T: DataType,
    B: Backend,
{
    fn input(&self) -> Tensor<D, T, B> {
        self.input.clone()
    }
}

impl<const D: usize, T, B> Backward<D, D, T, B> for LeakyReLU<D, T, B>
where
    T: DataType,
    B: MathOps,
{
    type Grad = LeakyReLUGrad<D, T, B>;
    fn backward(&self, next_grad: &Tensor<D, T, B>) -> Self::Grad {
        Self::Grad {
            input: self
                .input
                .as_ref()
                .expect("havent forward")
                .apply(|x| self.derivative(x))
                .mul_elem(next_grad),
        }
    }
}

impl<T, B> DynForward<T, B> for LeakyReLU<2, T, B>
where
    T: DataType,
    B: MathOps,
{
    fn dyn_forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        Forward::forward(self, input)
    }
}

impl<T, B> DynBackward<T, B> for LeakyReLU<2, T, B>
where
    T: DataType,
    B: MathOps,
{
    fn dyn_backward(&self, next_grad: &Tensor<2, T, B>) -> DynGrad<T, B> {
        DynGrad::LeakyReLU(Backward::backward(self, next_grad))
    }
}

impl<T, B> DynInputGrad<T, B> for LeakyReLUGrad<2, T, B>
where
    T: DataType,
    B: Backend,
{
    fn dyn_input(&self) -> Tensor<2, T, B> {
        self.input.clone()
    }
}
