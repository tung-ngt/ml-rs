use crate::backend::tensor::math_ops::MathOps;
use crate::backend::Backend;
use crate::nn::dynamic_layer::{DynBackward, DynForward, DynGrad, DynInputGrad};
use crate::nn::{Backward, Forward, InputGrad, Optimizer, Update};
use crate::tensor::datatype::{DataType, LossyFromDataType};
use crate::tensor::Tensor;

pub struct Linear<T, B>
where
    T: DataType,
    B: Backend,
{
    input: Option<Tensor<2, T, B>>,
    weights: Tensor<2, T, B>,
    biases: Tensor<1, T, B>,
}

impl<T, B> Linear<T, B>
where
    T: DataType,
    B: Backend,
{
    pub fn new(in_features: usize, out_features: usize) -> Self {
        Self {
            input: None,
            weights: Tensor::filled(&[out_features, in_features], T::ONE),
            biases: Tensor::vector_filled(out_features, T::ONE),
        }
    }

    pub fn random_init<G>(in_features: usize, out_features: usize, random_generator: &mut G) -> Self
    where
        G: FnMut() -> T,
    {
        Self {
            input: None,
            weights: Tensor::matrix_random(out_features, in_features, random_generator),
            biases: Tensor::vector_random(out_features, random_generator),
        }
    }

    pub fn weights(&self) -> &Tensor<2, T, B> {
        &self.weights
    }

    pub fn biases(&self) -> &Tensor<1, T, B> {
        &self.biases
    }
}

impl<T, B> Forward<2, 2, T, B> for Linear<T, B>
where
    T: DataType,
    B: MathOps,
{
    fn forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        let &[out_features, in_features] = self.weights.shape();
        let &[no_inputs, input_features] = input.shape();

        assert!(
            in_features == input_features,
            "Linear cannot dot input {}x{} with weight T {}x{}",
            no_inputs,
            input_features,
            in_features,
            out_features,
        );

        self.input = Some(input.clone());

        (input * &self.weights.t()).row_add(&self.biases)
    }
}

pub struct LinearGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    input: Tensor<2, T, B>,
    weights: Tensor<2, T, B>,
    biases: Tensor<1, T, B>,
}

impl<T, B> InputGrad<2, T, B> for LinearGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    fn input(&self) -> Tensor<2, T, B> {
        self.input.clone()
    }
}

impl<T, B> Backward<2, 2, T, B> for Linear<T, B>
where
    T: DataType,
    B: MathOps,
{
    type Grad = LinearGrad<T, B>;
    fn backward(&self, next_grad: &Tensor<2, T, B>) -> Self::Grad {
        Self::Grad {
            input: next_grad * &self.weights,
            weights: &next_grad.t() * self.input.as_ref().expect("havent forward"),
            biases: next_grad.sum_row(),
        }
    }
}

impl<T, B> Update<B> for Linear<T, B>
where
    T: DataType + LossyFromDataType<f32>,
    B: Backend,
{
    type Grad = LinearGrad<T, B>;
    fn update<O>(&mut self, optimizer: &mut O, grad: &Self::Grad)
    where
        O: Optimizer<B>,
    {
        optimizer.step(&mut self.weights, &grad.weights);
        optimizer.step(&mut self.biases, &grad.biases);
    }
}

impl<T, B> DynForward<T, B> for Linear<T, B>
where
    T: DataType,
    B: MathOps,
{
    fn dyn_forward(&mut self, input: &Tensor<2, T, B>) -> Tensor<2, T, B> {
        Forward::forward(self, input)
    }
}

impl<T, B> DynBackward<T, B> for Linear<T, B>
where
    T: DataType,
    B: MathOps,
{
    fn dyn_backward(&self, next_grad: &Tensor<2, T, B>) -> DynGrad<T, B> {
        DynGrad::Linear(Backward::backward(self, next_grad))
    }
}

impl<T, B> DynInputGrad<T, B> for LinearGrad<T, B>
where
    T: DataType,
    B: Backend,
{
    fn dyn_input(&self) -> Tensor<2, T, B> {
        self.input.clone()
    }
}
//impl DynLayer for Linear {
//    fn forward(&mut self, input: &Tensor<2>) -> Tensor<2> {
//        Forward::forward(self, input)
//    }
//
//    fn backward(&self, next_grad: &Tensor<2>) -> DynGrad {
//        DynGrad::Linear(Backward::backward(self, next_grad))
//    }
//
//    fn update(&mut self, optimizer: &mut DynOptimizer, grad: &DynGrad) {
//        let DynGrad::Linear(grad) = grad else {
//            return;
//        };
//        optimizer.step(&mut self.weights, &grad.weights);
//        optimizer.step(&mut self.biases, &grad.biases);
//    }
//}
