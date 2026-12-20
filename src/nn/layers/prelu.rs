use crate::{
    backend::{tensor::math_ops::MathOps, Backend},
    nn::{
        dynamic_layer::{DynBackward, DynForward, DynGrad, DynInputGrad},
        Backward, Forward, InputGrad, Optimizer, Update,
    },
    tensor::{
        datatype::{DataType, LossyFromDataType},
        Tensor,
    },
};

pub struct PReLU<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    input: Option<Tensor<D, T, B>>,
    negative_slope: Tensor<1, T, B>,
}

impl<const D: usize, T, B> Default for PReLU<D, T, B>
where
    T: DataType + LossyFromDataType<f32>,
    B: Backend,
{
    fn default() -> Self {
        Self {
            input: None,
            negative_slope: Tensor::vector_filled(1, T::lossy_from(0.01)),
        }
    }
}

impl<const D: usize, T, B> PReLU<D, T, B>
where
    T: DataType,
    B: Backend,
{
    pub fn new(negative_slope: T) -> Self {
        Self {
            input: None,
            negative_slope: Tensor::vector_filled(1, negative_slope),
        }
    }

    fn prelu(&self, x: T) -> T {
        if x > T::ZERO {
            x
        } else {
            self.negative_slope[0] * x
        }
    }

    fn derivative_wrt_input(&self, x: T) -> T {
        if x > T::ZERO {
            T::ONE
        } else {
            self.negative_slope[0]
        }
    }

    fn derivative_wrt_slope(&self, x: T) -> T {
        if x > T::ZERO {
            T::ZERO
        } else {
            x
        }
    }
}

impl<const D: usize, T, B> Forward<D, D, T, B> for PReLU<D, T, B>
where
    T: DataType,
    B: MathOps,
{
    fn forward(&mut self, input: &Tensor<D, T, B>) -> Tensor<D, T, B> {
        self.input = Some(input.clone());
        input.apply(|x| self.prelu(x))
    }
}

pub struct PReLUGrad<const D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    input: Tensor<D, T, B>,
    negative_slope: Tensor<1, T, B>,
}

impl<const D: usize, T, B> InputGrad<D, T, B> for PReLUGrad<D, T, B>
where
    T: DataType,
    B: Backend,
{
    fn input(&self) -> Tensor<D, T, B> {
        self.input.clone()
    }
}

impl<const D: usize, T, B> Backward<D, D, T, B> for PReLU<D, T, B>
where
    T: DataType,
    B: MathOps,
{
    type Grad = PReLUGrad<D, T, B>;
    fn backward(&self, next_grad: &Tensor<D, T, B>) -> Self::Grad {
        Self::Grad {
            input: self
                .input
                .as_ref()
                .expect("havent forward")
                .apply(|x| self.derivative_wrt_input(x))
                .mul_elem(next_grad),
            negative_slope: self.negative_slope.apply(|x| self.derivative_wrt_slope(x)),
        }
    }
}

impl<const D: usize, T, B> Update<B> for PReLU<D, T, B>
where
    T: DataType + LossyFromDataType<f32>,
    B: Backend,
{
    type Grad = PReLUGrad<D, T, B>;
    fn update<O>(&mut self, optimizer: &mut O, grad: &Self::Grad)
    where
        O: Optimizer<B>,
    {
        optimizer.step(&mut self.negative_slope, &grad.negative_slope);
    }
}

impl<T, B> DynForward<T, B> for PReLU<2, T, B>
where
    T: DataType,
    B: MathOps,
{
    fn dyn_forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        Forward::forward(self, input)
    }
}

impl<T, B> DynBackward<T, B> for PReLU<2, T, B>
where
    T: DataType,
    B: MathOps,
{
    fn dyn_backward(&self, next_grad: &Tensor<2, T, B>) -> DynGrad<T, B> {
        DynGrad::PReLU(Backward::backward(self, next_grad))
    }
}

impl<T, B> DynInputGrad<T, B> for PReLUGrad<2, T, B>
where
    T: DataType,
    B: Backend,
{
    fn dyn_input(&self) -> Tensor<2, T, B> {
        self.input.clone()
    }
}
