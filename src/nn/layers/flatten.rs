use crate::{
    backend::{tensor::reshape::Reshape, Backend},
    nn::{
        dynamic_layer::{DynBackward, DynForward, DynGrad, DynInputGrad},
        Backward, Forward, InputGrad,
    },
    tensor::{datatype::DataType, Tensor},
};

pub struct Flatten<const IN_D: usize> {
    input_shape: Option<[usize; IN_D]>,
    start: Option<usize>,
    stop: Option<usize>,
}

impl<const IN_D: usize> Flatten<IN_D> {
    pub fn new(start: Option<usize>, stop: Option<usize>) -> Self {
        Self {
            input_shape: None,
            start,
            stop,
        }
    }
}

impl<const IN_D: usize, const OUT_D: usize, T, B> Forward<IN_D, OUT_D, T, B> for Flatten<IN_D>
where
    T: DataType,
    B: Reshape,
{
    fn forward(&mut self, input: &Tensor<IN_D, T, B>) -> Tensor<OUT_D, T, B> {
        self.input_shape = Some(*input.shape());
        input.flatten(self.start, self.stop)
    }
}

pub struct FlattenGrad<const IN_D: usize, T, B>
where
    T: DataType,
    B: Backend,
{
    input: Tensor<IN_D, T, B>,
}

impl<const IN_D: usize, T, B> InputGrad<IN_D, T, B> for FlattenGrad<IN_D, T, B>
where
    T: DataType,
    B: Backend,
{
    fn input(&self) -> Tensor<IN_D, T, B> {
        self.input.clone()
    }
}

impl<const IN_D: usize, const OUT_D: usize, T, B> Backward<IN_D, OUT_D, T, B> for Flatten<IN_D>
where
    T: DataType,
    B: Reshape,
{
    type Grad = FlattenGrad<IN_D, T, B>;
    fn backward(&self, next_grad: &Tensor<OUT_D, T, B>) -> Self::Grad {
        Self::Grad {
            input: next_grad.reshape(self.input_shape.as_ref().expect("havent forward")),
        }
    }
}

impl<const D: usize, T, B> DynForward<T, B> for Flatten<D>
where
    T: DataType,
    B: Reshape,
{
    fn dyn_forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        input.clone()
    }
}

impl<const D: usize, T, B> DynBackward<T, B> for Flatten<D>
where
    T: DataType,
    B: Reshape,
{
    fn dyn_backward(&self, next_grad: &Tensor<2, T, B>) -> DynGrad<T, B> {
        DynGrad::Flatten2D(FlattenGrad {
            input: next_grad.clone(),
        })
    }
}

impl<const IN_D: usize, T, B> DynInputGrad<T, B> for FlattenGrad<IN_D, T, B>
where
    T: DataType,
    B: Reshape,
{
    fn dyn_input(&self) -> Tensor<2, T, B> {
        self.input.flatten(Some(1), None)
    }
}
